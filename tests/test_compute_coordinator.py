"""Offline unit & Hypothesis property tests for the Coordinator API, scheduler, and privacy guards (ADR 0010)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from compute.ctl import OperatorClient
from compute.ctl import main as ctl_main
from rai.compute.coordinator import CoordinatorSettings, create_app
from rai.compute.hf_proxy import (
    ComputePrivacyError,
    HfUploadProxy,
    all_forbidden_patterns,
    validate_safe_relpath,
    validate_stream_prefix_for_workers,
)
from rai.compute.lighthouse import LighthouseManager
from rai.compute.store import ComputeStore

ADMIN_TOKEN = "rai_adm_test_secret_token_12345"


def _make_test_env(tmp_path: Path, *, auto_sync_hf: bool = False):
    store = ComputeStore(tmp_path / "state.db")
    lighthouse = LighthouseManager(advertise_host="100.64.0.10", dry_run=True)
    hf_proxy = HfUploadProxy(write_token="hf_dummy_write", read_token="hf_dummy_read", dry_run=True)
    settings_obj = CoordinatorSettings(
        admin_token=ADMIN_TOKEN,
        public_url="https://coord.test.ro",
        artifacts_dir=tmp_path / "artifacts",
        heartbeat_ttl_seconds=60,
        auto_sync_hf=auto_sync_hf,
        enable_reaper=False,
    )
    app = create_app(store=store, lighthouse=lighthouse, hf_proxy=hf_proxy, settings=settings_obj)
    client = TestClient(app)
    return client, store, lighthouse


def _admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def test_auth_boundaries_and_volunteer_revocation(tmp_path: Path):
    client, store, _ = _make_test_env(tmp_path)
    try:
        assert client.get("/healthz").status_code == 200
        assert client.get("/v1/admin/volunteers").status_code == 401
        assert client.get("/v1/admin/volunteers", headers={"Authorization": "Bearer wrong"}).status_code == 403

        # Mint volunteer token
        resp = client.post(
            "/v1/admin/volunteers",
            headers=_admin_headers(),
            json={"display_name": "cluj-4090", "note": "RTX 4090"},
        )
        assert resp.status_code == 200
        created = resp.json()
        vid = created["volunteer"]["id"]
        w_token = created["worker_token"]
        assert "rai-worker" in created["docker_command"]
        assert w_token in created["join_command"]

        # Worker registers with valid token
        w_headers = {"Authorization": f"Bearer {w_token}"}
        reg = client.post(
            "/v1/worker/register",
            headers=w_headers,
            json={
                "hostname": "cluj-box",
                "tailscale_ip": "100.64.0.21",
                "gpus": [{"index": 0, "name": "RTX 4090", "vram_mb": 24576, "backend": "cuda"}],
            },
        )
        assert reg.status_code == 200
        wid = reg.json()["id"]

        # Worker token cannot access admin endpoints
        assert client.get("/v1/admin/workers", headers=w_headers).status_code == 403

        # Revoking volunteer immediately blocks subsequent worker calls
        rev = client.post(f"/v1/admin/volunteers/{vid}/revoke", headers=_admin_headers())
        assert rev.status_code == 200
        assert rev.json()["status"] == "revoked"
        assert (
            client.post("/v1/worker/heartbeat", headers=w_headers, json={"worker_id": wid}).status_code == 403
        )
    finally:
        store.close()


def test_vram_aware_scheduling_and_anchor_pinning_for_diloco_swarm(tmp_path: Path):
    client, store, lighthouse = _make_test_env(tmp_path)
    try:
        # Create 3 volunteers: 12GB (too small for 3B), 24GB (community), 48GB (anchor)
        tokens: dict[str, str] = {}
        worker_ids: dict[str, str] = {}
        specs = [
            ("small", "small-box", 12288),
            ("mid", "mid-box", 24576),
            ("anchor", "anchor-box", 49152),
        ]
        for name, host, vram_mb in specs:
            r = client.post("/v1/admin/volunteers", headers=_admin_headers(), json={"display_name": name})
            tokens[name] = r.json()["worker_token"]
            w = client.post(
                "/v1/worker/register",
                headers={"Authorization": f"Bearer {tokens[name]}"},
                json={
                    "hostname": host,
                    "tailscale_ip": f"100.64.0.{10 + len(worker_ids)}",
                    "gpus": [{"index": 0, "name": f"GPU-{name}", "vram_mb": vram_mb, "backend": "cuda"}],
                },
            )
            worker_ids[name] = w.json()["id"]

        # Start a 2-replica 3B DiLoCo swarm pinned to anchor for Replica 0 (min_vram auto = 24 GB)
        sw = client.post(
            "/v1/admin/swarms",
            headers=_admin_headers(),
            json={
                "run_id": "rai-3b-test",
                "shape": "3b-balanced",
                "hf_stream_prefix": "streams/exp_3b",
                "group_size": 2,
                "min_replica_size": 1,
                "sync_steps": 50,
                "steps": 500,
                "anchor_worker_id": worker_ids["anchor"],
            },
        )
        assert sw.status_code == 200
        sw_data = sw.json()
        assert sw_data["lighthouse_url"].startswith("http://100.64.0.10:29510")
        assert lighthouse.is_alive("rai-3b-test")

        # 12 GB worker CANNOT claim any 3B replica
        c_small = client.post(
            "/v1/worker/claim",
            headers={"Authorization": f"Bearer {tokens['small']}"},
            json={"worker_id": worker_ids["small"]},
        )
        assert c_small.json()["job"] is None

        # 24 GB community worker claims Replica 1 (NOT Replica 0, which is pinned to anchor!)
        c_mid = client.post(
            "/v1/worker/claim",
            headers={"Authorization": f"Bearer {tokens['mid']}"},
            json={"worker_id": worker_ids["mid"]},
        )
        mid_job = c_mid.json()["job"]
        assert mid_job is not None
        assert mid_job["replica_id"] == 1
        assert mid_job["payload"]["is_anchor"] is False

        # Anchor claims Replica 0 with checkpointing enabled
        c_anchor = client.post(
            "/v1/worker/claim",
            headers={"Authorization": f"Bearer {tokens['anchor']}"},
            json={"worker_id": worker_ids["anchor"]},
        )
        anchor_job = c_anchor.json()["job"]
        assert anchor_job is not None
        assert anchor_job["replica_id"] == 0
        assert anchor_job["payload"]["is_anchor"] is True

        # Simulate mid-worker going stale -> Replica 1 slot is reclaimed back to `queued`!
        store._conn.execute(
            "UPDATE workers SET last_heartbeat = '2020-01-01T00:00:00+00:00' WHERE id = ?",
            (worker_ids["mid"],),
        )
        evicted = store.evict_stale_workers(ttl_seconds=60)
        assert worker_ids["mid"] in evicted
        refreshed = store.get_job(mid_job["id"])
        assert refreshed is not None
        assert refreshed.status == "queued"
        assert refreshed.assigned_worker_id is None

        # Stopping swarm cancels all jobs and stops Lighthouse
        stop_r = client.post("/v1/admin/swarms/rai-3b-test/stop", headers=_admin_headers())
        assert stop_r.status_code == 200
        assert stop_r.json()["status"] == "stopped"
        assert not lighthouse.is_alive("rai-3b-test")
    finally:
        store.close()


def test_artifact_upload_verification_hf_sync_and_metrics(tmp_path: Path):
    client, store, _ = _make_test_env(tmp_path, auto_sync_hf=True)
    try:
        v = client.post("/v1/admin/volunteers", headers=_admin_headers(), json={"display_name": "v1"}).json()
        w_headers = {"Authorization": f"Bearer {v['worker_token']}"}
        wid = client.post(
            "/v1/worker/register",
            headers=w_headers,
            json={"hostname": "h1", "gpus": [{"index": 0, "name": "L4", "vram_mb": 24576}]},
        ).json()["id"]

        job = client.post(
            "/v1/admin/jobs",
            headers=_admin_headers(),
            json={"kind": "smoke", "payload": {"message": "hello"}, "min_vram_gb": 0, "min_gpus": 0},
        ).json()
        claimed = client.post("/v1/worker/claim", headers=w_headers, json={"worker_id": wid}).json()["job"]
        assert claimed["id"] == job["id"]

        blob = b'{"ok": true, "bpb": 0.91}'
        digest = hashlib.sha256(blob).hexdigest()

        # Reject mismatched sha256
        bad_sha = client.post(
            f"/v1/worker/jobs/{job['id']}/artifacts",
            headers=w_headers,
            data={"worker_id": wid, "rel_path": "eval/result.json", "expected_sha256": "0" * 64},
            files={"file": ("result.json", blob, "application/json")},
        )
        assert bad_sha.status_code == 400

        # Reject path traversal & ADR 0007 private path patterns
        for bad_path in ("../escape.json", "/etc/passwd", "eval_fresh/leak.json", "secrets/.env"):
            bad_r = client.post(
                f"/v1/worker/jobs/{job['id']}/artifacts",
                headers=w_headers,
                data={"worker_id": wid, "rel_path": bad_path, "expected_sha256": digest},
                files={"file": ("x.json", blob, "application/json")},
            )
            assert bad_r.status_code == 400, f"expected 400 for {bad_path!r}"

        # Valid upload succeeds and auto-syncs (dry-run) to private HF bucket
        ok_r = client.post(
            f"/v1/worker/jobs/{job['id']}/artifacts",
            headers=w_headers,
            data={"worker_id": wid, "rel_path": "eval/result.json", "expected_sha256": digest},
            files={"file": ("result.json", blob, "application/json")},
        )
        assert ok_r.status_code == 200
        art = ok_r.json()
        assert art["sha256"] == digest
        assert art["hf_synced"] is True
        assert art["hf_target"].startswith("hf://buckets/rai-llm/rai-runs/community/")

        # Metrics endpoint exposes Prometheus gauges
        m = client.get("/metrics")
        assert m.status_code == 200
        assert "rai_compute_workers" in m.text
        assert "rai_compute_gpus" in m.text
    finally:
        store.close()


def test_private_streams_are_rejected_at_job_and_swarm_creation(tmp_path: Path):
    client, store, _ = _make_test_env(tmp_path)
    try:
        for bad_prefix in ("eval_fresh/ro", "heldout/wiki", "../outside", "data/removed/bad"):
            r = client.post(
                "/v1/admin/swarms",
                headers=_admin_headers(),
                json={
                    "run_id": "bad-swarm",
                    "shape": "150m",
                    "hf_stream_prefix": bad_prefix,
                    "group_size": 2,
                    "min_replica_size": 1,
                },
            )
            assert r.status_code == 400, f"expected 400 for stream prefix {bad_prefix!r}"
    finally:
        store.close()


@settings(max_examples=80)
@given(
    bad_segment=st.sampled_from(
        ["..", ".", "eval_fresh", "eval-fresh", "heldout", "team", "removed", ".env", "foo.key", "id_rsa"]
    ),
    prefix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=0, max_size=12),
    suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=0, max_size=12),
)
def test_property_privacy_and_traversal_always_rejected(bad_segment: str, prefix: str, suffix: str):
    patterns = all_forbidden_patterns()
    parts = [p for p in (prefix, bad_segment, suffix) if p]
    candidate = "/".join(parts)
    with pytest.raises(ComputePrivacyError):
        validate_safe_relpath(candidate, patterns)


def test_valid_stream_prefix_passes():
    assert validate_stream_prefix_for_workers("streams/exp2-bpe96k/tokens.ds") == "streams/exp2-bpe96k/tokens.ds"


def test_operator_ctl_cli_roundtrip(tmp_path: Path, capsys):
    client, store, _ = _make_test_env(tmp_path)
    try:
        op = OperatorClient("http://testserver", ADMIN_TOKEN, client=client)  # type: ignore[arg-type]
        assert ctl_main(["volunteer", "add", "bucharest-3090", "--note", "home rig"], client=op) == 0
        out = capsys.readouterr().out
        assert "RAI_WORKER_TOKEN: rai_w_" in out

        assert ctl_main(["submit", "smoke", "--message", "cli-test"], client=op) == 0
        assert "Queued job_" in capsys.readouterr().out

        assert ctl_main(["jobs"], client=op) == 0
        assert "smoke" in capsys.readouterr().out
    finally:
        store.close()
