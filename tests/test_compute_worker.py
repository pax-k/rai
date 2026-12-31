"""End-to-end offline worker lifecycle tests against an in-process coordinator (ADR 0010)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from rai.compute.coordinator import CoordinatorSettings, create_app
from rai.compute.hf_proxy import HfUploadProxy
from rai.compute.lighthouse import LighthouseManager
from rai.compute.schema import GpuDevice
from rai.compute.store import ComputeStore
from rai.compute.worker import WorkerAgent, is_within_active_hours, parse_active_hours

ADMIN_TOKEN = "rai_adm_worker_test_token_99999"


def test_worker_executes_standalone_smoke_and_uploads_artifact(tmp_path: Path):
    store = ComputeStore(tmp_path / "state.db")
    lighthouse = LighthouseManager(advertise_host="100.64.0.1", dry_run=True)
    hf_proxy = HfUploadProxy(dry_run=True)
    app = create_app(
        store=store,
        lighthouse=lighthouse,
        hf_proxy=hf_proxy,
        settings=CoordinatorSettings(
            admin_token=ADMIN_TOKEN,
            artifacts_dir=tmp_path / "coord_artifacts",
            enable_reaper=False,
        ),
    )
    client = TestClient(app)
    try:
        admin_h = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
        vol = client.post("/v1/admin/volunteers", headers=admin_h, json={"display_name": "dev-gpu"}).json()
        job = client.post(
            "/v1/admin/jobs",
            headers=admin_h,
            json={"kind": "smoke", "payload": {"message": "hello-community"}, "min_vram_gb": 0, "min_gpus": 0},
        ).json()

        agent = WorkerAgent(
            coordinator_url="http://testserver",
            worker_token=vol["worker_token"],
            cache_dir=tmp_path / "worker_cache",
            gpus=[GpuDevice(index=0, name="RTX 4090", vram_mb=24576)],
            tailscale_ip="100.64.0.55",
            hostname="dev-box",
            client=client,  # type: ignore[arg-type]
        )
        assert agent.run_once() is True
        assert agent.run_once() is False

        finished = store.get_job(job["id"])
        assert finished is not None
        assert finished.status == "completed"

        artifacts = store.list_artifacts(job_id=job["id"])
        rel_paths = {a.rel_path for a in artifacts}
        assert "smoke_result.json" in rel_paths
        stored_json = json.loads((tmp_path / "coord_artifacts" / job["id"] / "smoke_result.json").read_text())
        assert stored_json["ok"] is True
        assert stored_json["message"] == "hello-community"
    finally:
        store.close()


def test_worker_dry_run_diloco_replica_generates_torchrun_and_uploads_toml(tmp_path: Path):
    store = ComputeStore(tmp_path / "state.db")
    lighthouse = LighthouseManager(advertise_host="100.64.0.10", dry_run=True)
    hf_proxy = HfUploadProxy(dry_run=True)
    app = create_app(
        store=store,
        lighthouse=lighthouse,
        hf_proxy=hf_proxy,
        settings=CoordinatorSettings(
            admin_token=ADMIN_TOKEN,
            artifacts_dir=tmp_path / "coord_artifacts",
            enable_reaper=False,
        ),
    )
    client = TestClient(app)
    try:
        admin_h = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
        vol = client.post("/v1/admin/volunteers", headers=admin_h, json={"display_name": "diloco-node"}).json()
        sw = client.post(
            "/v1/admin/swarms",
            headers=admin_h,
            json={
                "run_id": "rai-150m-smoke",
                "shape": "150m",
                "hf_stream_prefix": "streams/exp2",
                "group_size": 2,
                "min_replica_size": 1,
                "sync_steps": 25,
                "steps": 100,
            },
        )
        assert sw.status_code == 200

        agent = WorkerAgent(
            coordinator_url="http://testserver",
            worker_token=vol["worker_token"],
            cache_dir=tmp_path / "worker_cache",
            gpus=[GpuDevice(index=0, name="RTX 3090", vram_mb=24576)],
            tailscale_ip="100.64.0.77",
            hostname="volunteer-rig",
            dry_run=True,
            client=client,  # type: ignore[arg-type]
        )
        assert agent.run_once() is True

        jobs = store.list_jobs(swarm_id="rai-150m-smoke")
        completed = [j for j in jobs if j.status == "completed"]
        assert len(completed) == 1
        jid = completed[0].id
        plan = json.loads((tmp_path / "coord_artifacts" / jid / "dry_run_plan.json").read_text())
        assert plan["kind"] == "diloco_replica"
        assert "--fault_tolerance.replica_id" in plan["argv"]
        assert plan["env"]["TORCHFT_LIGHTHOUSE"] == "http://100.64.0.10:29510"
        assert plan["env"]["GLOO_SOCKET_IFNAME"] == "tailscale0"
    finally:
        store.close()


@settings(max_examples=80)
@given(
    start_h=st.integers(min_value=0, max_value=23),
    start_m=st.integers(min_value=0, max_value=59),
    end_h=st.integers(min_value=0, max_value=23),
    end_m=st.integers(min_value=0, max_value=59),
    cur_h=st.integers(min_value=0, max_value=23),
    cur_m=st.integers(min_value=0, max_value=59),
)
def test_property_active_hours_window_consistency(
    start_h: int, start_m: int, end_h: int, end_m: int, cur_h: int, cur_m: int
):
    window = f"{start_h:02d}:{start_m:02d}-{end_h:02d}:{end_m:02d}"
    s_min, e_min = parse_active_hours(window)
    now = datetime(2026, 12, 31, cur_h, cur_m, tzinfo=UTC)
    c_min = cur_h * 60 + cur_m
    inside = is_within_active_hours(window, now=now)
    if s_min == e_min:
        assert inside is True
    elif s_min < e_min:
        assert inside is (s_min <= c_min < e_min)
    else:
        assert inside is (c_min >= s_min or c_min < e_min)


def test_active_hours_rejects_invalid_and_skips_claim_outside_window(tmp_path: Path):
    with pytest.raises(ValueError):
        parse_active_hours("25:00-07:00")

    store = ComputeStore(tmp_path / "state.db")
    lighthouse = LighthouseManager(advertise_host="100.64.0.1", dry_run=True)
    hf_proxy = HfUploadProxy(dry_run=True)
    app = create_app(
        store=store,
        lighthouse=lighthouse,
        hf_proxy=hf_proxy,
        settings=CoordinatorSettings(admin_token=ADMIN_TOKEN, artifacts_dir=tmp_path / "arts", enable_reaper=False),
    )
    client = TestClient(app)
    try:
        admin_h = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
        vol = client.post("/v1/admin/volunteers", headers=admin_h, json={"display_name": "night-gpu"}).json()
        job = client.post(
            "/v1/admin/jobs",
            headers=admin_h,
            json={"kind": "smoke", "payload": {"message": "night-only"}, "min_vram_gb": 0, "min_gpus": 0},
        ).json()

        # At 14:00 UTC, outside 23:00-07:00 -> worker does not claim the job.
        agent_day = WorkerAgent(
            coordinator_url="http://testserver",
            worker_token=vol["worker_token"],
            cache_dir=tmp_path / "cache",
            active_hours="23:00-07:00",
            now_fn=lambda: datetime(2026, 12, 31, 14, 0, tzinfo=UTC),
            gpus=[GpuDevice(index=0, name="RX 7900 XTX", vram_mb=24576, backend="rocm")],
            client=client,  # type: ignore[arg-type]
        )
        assert agent_day.run_once() is False
        assert store.get_job(job["id"]).status == "queued"  # type: ignore[union-attr]

        # At 02:30 UTC, inside 23:00-07:00 -> worker claims and completes the job.
        agent_day._now_fn = lambda: datetime(2026, 12, 31, 2, 30, tzinfo=UTC)
        assert agent_day.run_once() is True
        assert store.get_job(job["id"]).status == "completed"  # type: ignore[union-attr]
    finally:
        store.close()
