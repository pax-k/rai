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

        vols = op.get("/v1/admin/volunteers")
        assert ctl_main(["volunteer", "revoke", vols[0]["id"]], client=op) == 0
        rev_out = capsys.readouterr().out
        assert "Tailscale" in rev_out
    finally:
        store.close()


def test_hf_read_config_scoped_to_streams_bucket_and_rejects_outside_prefixes(tmp_path: Path):
    with pytest.raises(ComputePrivacyError):
        HfUploadProxy(streams_bucket_id="rai-llm/rai-runs", dry_run=True)

    client, store, _ = _make_test_env(tmp_path)
    try:
        v = client.post("/v1/admin/volunteers", headers=_admin_headers(), json={"display_name": "stream-v"}).json()
        w_headers = {"Authorization": f"Bearer {v['worker_token']}"}
        cfg = client.get("/v1/worker/hf-read-config", headers=w_headers)
        assert cfg.status_code == 200
        body = cfg.json()
        assert body["bucket_uri"] == "hf://buckets/rai-llm/rai-streams"
        assert "rai-runs" not in body["bucket_uri"]

        # Valid prefixes under streams/ or dedicated streams bucket URI
        assert validate_stream_prefix_for_workers("streams/exp2/shard0") == "streams/exp2/shard0"
        assert (
            validate_stream_prefix_for_workers("hf://buckets/rai-llm/rai-streams/streams/exp2")
            == "streams/exp2"
        )

        # Prefixes outside streams/ or targeting private rai-runs bucket are rejected
        for bad in (
            "checkpoints/run1",
            "community/job_1",
            "streams",
            "hf://buckets/rai-llm/rai-runs/streams/exp2",
            "hf://datasets/rai-llm/rai-eval-fresh/data",
        ):
            with pytest.raises(ComputePrivacyError):
                validate_stream_prefix_for_workers(bad)
    finally:
        store.close()


def test_artifact_upload_rejects_terminal_states_and_oversized_streaming(tmp_path: Path):
    store = ComputeStore(tmp_path / "state.db")
    lighthouse = LighthouseManager(advertise_host="100.64.0.10", dry_run=True)
    hf_proxy = HfUploadProxy(dry_run=True)
    artifacts_dir = tmp_path / "artifacts"
    app = create_app(
        store=store,
        lighthouse=lighthouse,
        hf_proxy=hf_proxy,
        settings=CoordinatorSettings(
            admin_token=ADMIN_TOKEN,
            artifacts_dir=artifacts_dir,
            max_artifact_bytes=64,
            enable_reaper=False,
        ),
    )
    client = TestClient(app)
    try:
        v = client.post("/v1/admin/volunteers", headers=_admin_headers(), json={"display_name": "v-art"}).json()
        w_headers = {"Authorization": f"Bearer {v['worker_token']}"}
        wid = client.post(
            "/v1/worker/register",
            headers=w_headers,
            json={"hostname": "h-art", "gpus": [{"index": 0, "name": "L4", "vram_mb": 24576}]},
        ).json()["id"]
        job = client.post(
            "/v1/admin/jobs",
            headers=_admin_headers(),
            json={"kind": "smoke", "payload": {"message": "art"}, "min_vram_gb": 0, "min_gpus": 0},
        ).json()
        client.post("/v1/worker/claim", headers=w_headers, json={"worker_id": wid})

        # Oversized streaming upload -> 413 and no leftover temp files
        big_blob = b"x" * 128
        big_resp = client.post(
            f"/v1/worker/jobs/{job['id']}/artifacts",
            headers=w_headers,
            data={"worker_id": wid, "rel_path": "big.bin", "expected_sha256": hashlib.sha256(big_blob).hexdigest()},
            files={"file": ("big.bin", big_blob, "application/octet-stream")},
        )
        assert big_resp.status_code == 413
        job_art_dir = artifacts_dir / job["id"]
        assert not list(job_art_dir.glob(".upload_*"))
        assert not (job_art_dir / "big.bin").exists()

        # Complete the job -> subsequent artifact uploads must be rejected with 409
        rep = client.post(
            f"/v1/worker/jobs/{job['id']}/report",
            headers=w_headers,
            json={"worker_id": wid, "status": "completed"},
        )
        assert rep.status_code == 200
        small_blob = b"ok"
        term_resp = client.post(
            f"/v1/worker/jobs/{job['id']}/artifacts",
            headers=w_headers,
            data={"worker_id": wid, "rel_path": "late.txt", "expected_sha256": hashlib.sha256(small_blob).hexdigest()},
            files={"file": ("late.txt", small_blob, "text/plain")},
        )
        assert term_resp.status_code == 409
    finally:
        store.close()


def test_store_authoritative_heartbeat_and_timeout_requeue(tmp_path: Path):
    store = ComputeStore(tmp_path / "state.db")
    try:
        vol, _ = store.create_volunteer(display_name="v-hb")
        worker = store.register_worker(
            volunteer_id=vol.id,
            hostname="hb-host",
            tailscale_ip="100.64.0.9",
            gpus=[],
        )
        job = store.create_job(kind="smoke", payload={"message": "m"}, min_vram_gb=0, min_gpus=0, max_attempts=2)
        claimed = store.claim_next_job(volunteer_id=vol.id, worker_id=worker.id)
        assert claimed is not None and claimed.id == job.id

        # Worker tries to spoof current_job_id=None in heartbeat -> DB remains authoritative
        hb = store.heartbeat_worker(
            volunteer_id=vol.id,
            worker_id=worker.id,
            current_job_id="",
            status="online",
        )
        assert hb is not None
        assert hb.current_job_id == job.id
        assert hb.status == "busy"

        # Timeout cancellation on attempt 1 (< max_attempts=2) -> requeued!
        rep1 = store.report_job(
            volunteer_id=vol.id,
            worker_id=worker.id,
            job_id=job.id,
            status="cancelled",
            result_summary={"timed_out": True},
            error="timed out",
        )
        assert rep1 is not None
        assert rep1.status == "queued"
        assert rep1.assigned_worker_id is None

        # Claim attempt 2 and time out again (attempts == max_attempts == 2) -> stays cancelled
        claimed2 = store.claim_next_job(volunteer_id=vol.id, worker_id=worker.id)
        assert claimed2 is not None and claimed2.attempts == 2
        rep2 = store.report_job(
            volunteer_id=vol.id,
            worker_id=worker.id,
            job_id=job.id,
            status="cancelled",
            result_summary={"timed_out": True},
            error="timed out again",
        )
        assert rep2 is not None
        assert rep2.status == "cancelled"
    finally:
        store.close()


def test_lifespan_reconciles_running_swarms_and_lighthouse_bind_and_env(tmp_path: Path, monkeypatch):
    # Verify LighthouseManager.build_command passes --bind in both branches
    monkeypatch.setattr("shutil.which", lambda _name: None)
    cmd_py = LighthouseManager.build_command(29515, min_replicas=2, bind_host="100.64.0.10")
    assert "--bind" in cmd_py
    assert "100.64.0.10:29515" in cmd_py

    # Verify lifespan startup reconciles persisted `running` swarms
    db_path = tmp_path / "reconcile.db"
    store = ComputeStore(db_path)
    try:
        store.create_swarm(
            swarm_id="sw-reconcile",
            shape="150m",
            group_size=2,
            min_replica_size=1,
            sync_steps=50,
            lighthouse_url="http://100.64.0.10:29515",
            lighthouse_port=29515,
            hf_stream_prefix="streams/exp2",
            hf_checkpoint_prefix="checkpoints/sw-reconcile",
            anchor_worker_id=None,
            config_toml="",
            config_sha256="a" * 64,
        )
        lh = LighthouseManager(advertise_host="100.64.0.10", bind_host="100.64.0.10", dry_run=True)
        assert not lh.is_alive("sw-reconcile")
        app = create_app(
            store=store,
            lighthouse=lh,
            hf_proxy=HfUploadProxy(dry_run=True),
            settings=CoordinatorSettings(
                admin_token=ADMIN_TOKEN,
                artifacts_dir=tmp_path / "arts",
                enable_reaper=False,
            ),
        )
        with TestClient(app) as client:
            assert lh.is_alive("sw-reconcile")
            assert client.get("/healthz").status_code == 200
    finally:
        store.close()
