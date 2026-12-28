"""tools/convert_neurograf_model.py: safe loading, key mapping, and agreement with nanochat v1."""

import importlib.util
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

spec = importlib.util.spec_from_file_location("convert_neurograf_model", Path("tools/convert_neurograf_model.py"))
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)

MC = {"sequence_len": 64, "vocab_size": 97, "n_layer": 2, "n_head": 4, "n_kv_head": 4, "n_embd": 64}


def nanochat_state(mc=MC, seed=0):
    g = torch.Generator().manual_seed(seed)
    d, v = mc["n_embd"], mc["vocab_size"]
    kv = mc["n_kv_head"] * d // mc["n_head"]

    def r(*s):
        return torch.randn(*s, generator=g) * 0.2

    s = {"transformer.wte.weight": r(v, d).bfloat16(), "lm_head.weight": r(v, d)}
    for i in range(mc["n_layer"]):
        p = f"transformer.h.{i}."
        s |= {p + "attn.c_q.weight": r(d, d), p + "attn.c_k.weight": r(kv, d), p + "attn.c_v.weight": r(kv, d),
              p + "attn.c_proj.weight": r(d, d), p + "mlp.c_fc.weight": r(4 * d, d),
              p + "mlp.c_proj.weight": r(d, 4 * d)}
    return s


def hf_model(state, softcap=15.0):
    from transformers import NanoChatForCausalLM

    model = NanoChatForCausalLM(conv.make_config(MC, 0, softcap))
    model.load_state_dict(conv.map_keys(state, MC["n_layer"]), strict=True)
    return model.eval()


@pytest.mark.parametrize("softcap", [15.0, None])
def test_converted_logits_match_nanochat_reference(softcap):
    state = nanochat_state()
    ids = torch.randint(0, MC["vocab_size"], (1, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ours = hf_model(state, softcap)(ids).logits.float()
    ref = conv.reference_logits(state, MC, ids, softcap)
    assert (ours - ref).abs().max().item() < 1e-4


def test_reference_detects_a_wrong_mapping():
    """Swapping q and k in one layer must change the logits, or the comparison proves nothing."""
    state = nanochat_state()
    bad = dict(state)
    bad["transformer.h.0.attn.c_q.weight"], bad["transformer.h.0.attn.c_k.weight"] = (
        state["transformer.h.0.attn.c_k.weight"], state["transformer.h.0.attn.c_q.weight"])
    ids = torch.arange(30)[None] % MC["vocab_size"]
    with torch.no_grad():
        ours = hf_model(bad)(ids).logits.float()
    assert (ours - conv.reference_logits(state, MC, ids, 15.0)).abs().max().item() > 1e-2


def test_orig_mod_prefix_is_stripped():
    state = {"_orig_mod." + k: v for k, v in nanochat_state().items()}
    assert "model.embed_tokens.weight" in conv.map_keys(state, MC["n_layer"])


@pytest.mark.parametrize("extra", ["value_embeds.0.weight", "resid_lambdas", "transformer.h.0.attn.ve_gate.weight",
                                   "transformer.h.2.attn.c_q.weight"])
def test_unknown_keys_are_refused(extra):
    state = nanochat_state() | {extra: torch.zeros(1)}
    with pytest.raises(conv.Refused, match="no place for"):
        conv.map_keys(state, MC["n_layer"])


def test_missing_keys_are_refused():
    state = nanochat_state()
    del state["transformer.h.1.mlp.c_fc.weight"]
    with pytest.raises(conv.Refused, match="lacks"):
        conv.map_keys(state, MC["n_layer"])


def test_shapes_are_checked_against_meta():
    weights = conv.map_keys(nanochat_state(), MC["n_layer"])
    conv.check_shapes(weights, MC)
    with pytest.raises(conv.Refused, match="shapes"):
        conv.check_shapes(weights, MC | {"n_embd": 128})


def test_plain_checkpoint_passes_the_globals_check(tmp_path):
    pt = tmp_path / "model.pt"
    torch.save(nanochat_state(), pt)
    seen = conv.check_globals(pt)
    assert "torch._utils._rebuild_tensor_v2" in seen and "torch.BFloat16Storage" in seen
    assert all(tuple(g.rsplit(".", 1)) in conv.ALLOWED_GLOBALS for g in seen)


def test_checkpoint_naming_another_global_is_refused(tmp_path):
    """A pickle that would call os.system on load is refused before torch.load sees it (never loaded here)."""

    class Payload:
        def __reduce__(self):
            return (os.system, ("true",))

    pt = tmp_path / "evil.pt"
    torch.save({"w": torch.zeros(1), "x": Payload()}, pt)
    with pytest.raises(conv.Refused, match="outside the allowlist"):
        conv.check_globals(pt)


def test_tokenizer_prepends_bos(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"a": 0, "b": 1, "[unk]": 2}, unk_token="[unk]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([conv.BOS])
    f = tmp_path / "tokenizer.json"
    tok.save(str(f))
    out, bos_id = conv.tokenizer_with_bos(f)
    assert out.encode("a b").ids == [bos_id, 0, 1]
    assert out.encode("a b", add_special_tokens=False).ids == [0, 1]
