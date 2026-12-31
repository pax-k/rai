"""Spec 002 invariants INV-001 to INV-004 (rai.manifest)."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from rai import manifest as mf

json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner, max_size=4),
    max_leaves=12,
)


@given(st.binary(max_size=3 << 20))
@settings(max_examples=25, deadline=None)
def test_inv001_file_sha256_matches_hashlib(data):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "f"
        p.write_bytes(data)
        assert mf.file_sha256(p) == hashlib.sha256(data).hexdigest()


@given(st.dictionaries(st.text(max_size=10).filter(lambda k: k != "previous"), json_values, max_size=6),
       st.booleans())
@settings(max_examples=60, deadline=None)
def test_inv002_write_then_read_round_trips(m, replace):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.json"
        if replace:
            p.write_text("{}")
        written = mf.write_manifest(p, m)
        back = json.loads(p.read_text(encoding="utf-8"))
        assert back == written
        assert {k: v for k, v in back.items() if k != "previous"} == m
        assert ("previous" in back) == replace


@given(st.dictionaries(st.text(alphabet="abcxyz", min_size=1, max_size=5), st.integers(), min_size=1, max_size=5),
       st.integers(min_value=0, max_value=1000))
@settings(max_examples=40, deadline=None)
def test_inv003_config_record_is_stable_and_byte_sensitive(cfg, extra):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.json"
        p.write_text(json.dumps(cfg))
        a, b = mf.config_record(p), mf.config_record(p)
        assert a == b and a["resolved"] == cfg
        p.write_text(json.dumps(cfg) + " " * (extra + 1))
        assert mf.config_record(p)["sha256"] != a["sha256"]


@given(st.lists(st.sampled_from(["mod", "new", "del", "none"]), min_size=1, max_size=4))
@settings(max_examples=6, deadline=None)  # each example builds a git repository
def test_inv004_dirty_iff_porcelain_nonempty(actions):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        run = lambda *a: subprocess.run(["git", *a], cwd=d, check=True, capture_output=True, text=True)
        run("init", "-q")
        run("config", "user.email", "t@example.invalid")
        run("config", "user.name", "t")
        (d / "a").write_text("a")
        run("add", "a")
        run("-c", "commit.gpgsign=false", "commit", "-qm", "i")
        for i, act in enumerate(actions):
            if act == "mod":
                (d / "a").write_text(f"a{i}")
            elif act == "new":
                (d / f"n{i}").write_text("n")
            elif act == "del" and (d / "a").exists():
                (d / "a").unlink()
        assert mf.git_state(d)["dirty"] == bool(run("status", "--porcelain").stdout.strip())
