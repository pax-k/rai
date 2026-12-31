"""End-to-end offline worker lifecycle tests against an in-process coordinator (ADR 0010)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from compute.worker import main as worker_cli_main
from rai.compute.coordinator import CoordinatorSettings, create_app
from rai.compute.hf_proxy import HfUploadProxy
from rai.compute.lighthouse import LighthouseManager
from rai.compute.schema import GpuDevice, JobInfo
from rai.compute.store import ComputeStore
from rai.compute.worker import (
    STRIPPED_CHILD_ENV_VARS,
    WorkerAgent,
    build_job_execution_plan,
    is_within_active_hours,
    parse_active_hours,
)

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


def test_child_job_env_strips_secrets_and_cli_pops_worker_token(tmp_path: Path, monkeypatch):
    for var in STRIPPED_CHILD_ENV_VARS:
        monkeypatch.setenv(var, f"super-secret-{var}")

    probe_out = tmp_path / "env_probe.json"
    probe_script = (
        "import json, os, pathlib; "
        f"pathlib.Path({str(probe_out)!r}).write_text(json.dumps(sorted(os.environ.keys())), encoding='utf-8')"
    )
    job = JobInfo(
        id="job_envtest",
        kind="smoke",
        payload={"message": "env-check"},
        min_vram_gb=0,
        min_gpus=0,
        priority=10,
        status="running",
        attempts=1,
        max_attempts=1,
        git_commit="",
        hf_upload_prefix="",
        created_at="2026-12-31T00:00:00+00:00",
        updated_at="2026-12-31T00:00:00+00:00",
    )

    import sys

    import rai.compute.worker as worker_mod

    monkeypatch.setattr(
        worker_mod,
        "build_job_execution_plan",
        lambda *_args, **_kwargs: ([sys.executable, "-c", probe_script], {}, [probe_out]),
    )
    agent = WorkerAgent(
        coordinator_url="http://testserver",
        worker_token="rai_w_secret",
        cache_dir=tmp_path / "cache",
        gpus=[],
    )
    try:
        res = agent._default_execute(job, tmp_path / "work", {})
        assert res.ok is True
        child_env_keys = set(json.loads(probe_out.read_text(encoding="utf-8")))
        assert child_env_keys.isdisjoint(STRIPPED_CHILD_ENV_VARS)
    finally:
        agent._client.close()

    # Verify compute/worker.py pops RAI_WORKER_TOKEN & TS_AUTHKEY from os.environ on startup
    monkeypatch.setenv("RAI_WORKER_TOKEN", "rai_w_pop_me")
    monkeypatch.setenv("TS_AUTHKEY", "tskey-pop-me")
    rc = worker_cli_main(["--coordinator", ""])
    assert rc == 2
    assert "RAI_WORKER_TOKEN" not in worker_mod.os.environ
    assert "TS_AUTHKEY" not in worker_mod.os.environ


def test_standalone_job_cli_plans_and_output_subdir_collection(tmp_path: Path, monkeypatch):
    work_dir = tmp_path / "work"
    cache_dir = tmp_path / "cache"

    def _job(kind: str, payload: dict) -> JobInfo:
        return JobInfo(
            id=f"job_{kind}",
            kind=kind,  # type: ignore[arg-type]
            payload=payload,
            min_vram_gb=0,
            min_gpus=1,
            priority=10,
            status="running",
            attempts=1,
            max_attempts=3,
            git_commit="",
            hf_upload_prefix="",
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:00+00:00",
        )

    # 1. posttrain uses positional config_path (never --config) for all stages
    for stage in ("generate", "judge", "prepare", "train"):
        argv, env, expected = build_job_execution_plan(
            _job(
                "posttrain",
                {"stage": stage, "config_path": "configs/posttrain/smoke.yaml", "shard_index": 2, "num_shards": 4},
            ),
            work_dir=work_dir,
            cache_dir=cache_dir,
            n_gpus=1,
        )
        assert "--config" not in argv
        assert argv[1] == f"posttrain/{stage}.py"
        assert argv[2] == "configs/posttrain/smoke.yaml"
        if stage in ("generate", "judge"):
            assert "--out" in argv
        else:
            assert "--out" not in argv
        assert env["RAI_POSTTRAIN_SHARD_INDEX"] == "2"
        assert env["RAI_POSTTRAIN_NUM_SHARDS"] == "4"
        assert expected == [work_dir / f"posttrain_{stage}"]

    # 2. eval passes revision in env and collects eval_out
    argv, env, expected = build_job_execution_plan(
        _job("eval", {"model": "rai-llm/rai-150m", "suite": "english_base", "revision": "rev123", "limit": 50}),
        work_dir=work_dir,
        cache_dir=cache_dir,
        n_gpus=1,
    )
    assert "--limit" in argv and "50" in argv
    assert env["RAI_MODEL_REVISION"] == "rev123"
    assert expected == [work_dir / "eval_out"]

    # 3. train_nanotron passes all ablation flags and collects nanotron_run
    argv, _env, expected = build_job_execution_plan(
        _job(
            "train_nanotron",
            {
                "shape": "150m",
                "hf_stream_prefix": "streams/exp2",
                "lr_decay_style": "1-sqrt",
                "min_decay_lr_ratio": 0.0,
                "exclude_embed_weight_decay": True,
                "z_loss_enabled": True,
                "max_steps": 100,
            },
        ),
        work_dir=work_dir,
        cache_dir=cache_dir,
        n_gpus=2,
    )
    assert "--lr-decay-style" in argv and "1-sqrt" in argv
    assert "--min-decay-lr-ratio" in argv and "0.0" in argv
    assert "--exclude-embed-wd" in argv
    assert "--z-loss" in argv
    assert expected == [work_dir / "nanotron_run"]

    # 4. train_torchtitan passes dropped fields and collects torchtitan_run
    argv, _env, expected = build_job_execution_plan(
        _job(
            "train_torchtitan",
            {
                "shape": "150m",
                "hf_stream_prefix": "streams/exp2",
                "local_batch_size": 8,
                "grad_accum": 4,
                "seq_len": 2048,
                "activation_checkpointing": False,
                "toml_overrides": {"metrics": {"log_freq": 5}},
            },
        ),
        work_dir=work_dir,
        cache_dir=cache_dir,
        n_gpus=1,
    )
    assert "--local-batch-size" in argv and "8" in argv
    assert "--grad-accum" in argv and "4" in argv
    assert "--seq-len" in argv and "2048" in argv
    assert "--no-activation-checkpointing" in argv
    assert "--toml-overrides" in argv
    assert expected == [work_dir / "torchtitan_run"]

    # 5. diloco_replica templates {CACHE_DIR} with self.cache_dir & includes anchor checkpoint dir
    argv, env, expected = build_job_execution_plan(
        _job(
            "diloco_replica",
            {
                "swarm_id": "sw1",
                "replica_id": 0,
                "lighthouse_url": "http://100.64.0.1:29510",
                "vocab_size": 65536,
                "is_anchor": True,
                "config_toml": 'dump_folder = "{CACHE_DIR}/runs/sw1/r0"\ndataset_path = "{CACHE_DIR}/streams/exp2"\n',
            },
        ),
        work_dir=work_dir,
        cache_dir=cache_dir,
        n_gpus=1,
    )
    cfg_text = (work_dir / "diloco_r0.toml").read_text(encoding="utf-8")
    assert str(cache_dir) in cfg_text
    assert "{CACHE_DIR}" not in cfg_text
    assert env["RAI_VOCAB_SIZE"] == "65536"
    assert cache_dir / "runs" / "sw1" / "r0" / "checkpoint" in expected

    # 6. _default_execute collects files written inside a job's output subdir
    import sys

    import rai.compute.worker as worker_mod

    out_sub = work_dir / "eval_out"
    write_script = (
        f"import pathlib; d = pathlib.Path({str(out_sub)!r}) / 'task1'; "
        "d.mkdir(parents=True, exist_ok=True); "
        "(d / 'scores.json').write_text('{\"acc\": 0.9}', encoding='utf-8')"
    )
    monkeypatch.setattr(
        worker_mod,
        "build_job_execution_plan",
        lambda *_args, **_kwargs: ([sys.executable, "-c", write_script], {}, [out_sub]),
    )
    agent = WorkerAgent(
        coordinator_url="http://testserver",
        worker_token="rai_w_test",
        cache_dir=cache_dir,
        gpus=[],
    )
    try:
        res = agent._default_execute(_job("eval", {"model": "m", "suite": "s"}), work_dir, {})
        assert res.ok is True
        names = {p.name for p in res.artifact_paths}
        assert "scores.json" in names
        assert "worker_job.log" in names
    finally:
        agent._client.close()
