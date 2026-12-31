"""Static validation tests for VPS provisioning scripts, Docker Compose, Caddyfile, and Tailscale ACLs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_COMPUTE = ROOT / "deploy" / "compute"


def test_shell_scripts_pass_bash_syntax_check():
    for name in ("provision-vps.sh", "worker-entrypoint.sh", "join.sh"):
        script = DEPLOY_COMPUTE / name
        assert script.is_file(), f"missing {script}"
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"bash -n failed for {name}: {res.stderr}"


def test_compose_cloud_init_and_workflow_are_valid_yaml():
    compose = yaml.safe_load((DEPLOY_COMPUTE / "docker-compose.coordinator.yml").read_text(encoding="utf-8"))
    assert "coordinator" in compose["services"]
    assert "caddy" in compose["services"]
    assert "prometheus" in compose["services"]
    assert "grafana" in compose["services"]
    assert compose["services"]["coordinator"]["network_mode"] == "host"

    prom = yaml.safe_load((DEPLOY_COMPUTE / "observability" / "prometheus.yml").read_text(encoding="utf-8"))
    assert prom["scrape_configs"][0]["job_name"] == "rai-compute-coordinator"

    dash = json.loads(
        (DEPLOY_COMPUTE / "observability" / "grafana" / "dashboards" / "rai-compute.json").read_text(encoding="utf-8")
    )
    assert dash["uid"] == "rai-compute-overview"
    assert len(dash["panels"]) >= 8
    exprs = " ".join(t["expr"] for p in dash["panels"] for t in p.get("targets", []))
    for metric in ("rai_compute_workers", "rai_compute_gpus", "rai_compute_vram_gb", "rai_compute_jobs", "rai_compute_swarms"):
        assert metric in exprs

    cloud_init = yaml.safe_load((DEPLOY_COMPUTE / "cloud-init.yaml").read_text(encoding="utf-8"))
    assert "runcmd" in cloud_init

    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "build-worker.yml").read_text(encoding="utf-8"))
    assert "build-coordinator" in wf["jobs"]
    assert "build-worker-cuda" in wf["jobs"]
    assert "build-worker-rocm" in wf["jobs"]
    assert wf["permissions"]["id-token"] == "write"
    assert wf["permissions"]["attestations"] == "write"
    for job_name in ("build-coordinator", "build-worker-cuda", "build-worker-rocm"):
        steps = wf["jobs"][job_name]["steps"]
        assert any(s.get("uses", "").startswith("actions/attest-build-provenance@") for s in steps)
    assert (DEPLOY_COMPUTE / "worker.rocm.Dockerfile").is_file()


def test_tailscale_acl_blocks_worker_ssh_and_8788_and_allows_lighthouse():
    acl = json.loads((DEPLOY_COMPUTE / "tailscale-acl.json").read_text(encoding="utf-8"))
    assert "tag:rai-worker" in acl["tagOwners"]
    assert "tag:rai-coord" in acl["tagOwners"]
    worker_acls = [a for a in acl["acls"] if "tag:rai-worker" in a.get("src", [])]
    worker_dsts = [d for a in worker_acls for d in a.get("dst", [])]
    assert "tag:rai-coord:8788" not in worker_dsts
    tests = acl["tests"]
    assert any("tag:rai-coord:22" in t.get("deny", []) for t in tests)
    assert any("tag:rai-coord:8788" in t.get("deny", []) for t in tests)
    assert any("tag:rai-coord:29510" in t.get("accept", []) for t in tests)


def test_caddyfile_blocks_public_metrics_and_allows_540mb_uploads():
    caddy = (DEPLOY_COMPUTE / "Caddyfile").read_text(encoding="utf-8")
    assert "@metrics path /metrics /metrics/*" in caddy
    assert "respond @metrics 403" in caddy
    assert "max_size 540MB" in caddy


def test_deploy_hardening_scripts_dockerfiles_and_grafana_dual_axis():
    provision = (DEPLOY_COMPUTE / "provision-vps.sh").read_text(encoding="utf-8")
    assert "port 8788" not in provision
    assert "port 3000" in provision
    assert "GRAFANA_ADMIN_PASSWORD" in provision

    join_sh = (DEPLOY_COMPUTE / "join.sh").read_text(encoding="utf-8")
    assert "--group-add render" in join_sh
    assert "--ipc=host" not in join_sh
    assert "UTC-only" in join_sh

    entrypoint = (DEPLOY_COMPUTE / "worker-entrypoint.sh").read_text(encoding="utf-8")
    assert "unset TS_AUTHKEY" in entrypoint
    assert "--token" not in entrypoint
    assert "userspace-networking" in entrypoint and "DiLoCo" in entrypoint

    rocm_df = (DEPLOY_COMPUTE / "worker.rocm.Dockerfile").read_text(encoding="utf-8")
    assert "rocm-constraints.txt" in rocm_df
    assert "torch.version.hip" in rocm_df
    assert "torchft==" in rocm_df

    dash = json.loads(
        (DEPLOY_COMPUTE / "observability" / "grafana" / "dashboards" / "rai-compute.json").read_text(encoding="utf-8")
    )
    panel6 = next(p for p in dash["panels"] if p["id"] == 6)
    overrides = panel6["fieldConfig"]["overrides"]
    assert any(
        any(prop.get("id") == "custom.axisPlacement" and prop.get("value") == "right" for prop in ov.get("properties", []))
        for ov in overrides
    )


def test_no_real_tokens_committed_in_deploy_compute():
    forbidden_prefixes = ("hf_", "tskey-auth-", "rai_adm_", "rai_w_")
    for path in DEPLOY_COMPUTE.rglob("*"):
        if not path.is_file() or path.name == ".env":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for prefix in forbidden_prefixes:
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or "example" in stripped.lower() or "openssl rand" in stripped:
                    continue
                if f"{prefix}" in stripped and "..." not in stripped and "<" not in stripped:
                    # Allow only placeholder examples in comments/docs, never real 20+ char tokens
                    idx = stripped.find(prefix)
                    tail = stripped[idx + len(prefix) :].split()[0].strip('"\'')
                    assert len(tail) < 20, f"possible real secret in {path}: {line}"
