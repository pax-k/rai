import pytest

from rai.model_shapes import SCALE_CANDIDATES, SHAPES, non_embedding_params, total_params

LADDER = [SHAPES[k] for k in ("150m", "500m", "1b")]
ALL_SHAPES = [*SHAPES.values(), *SCALE_CANDIDATES.values()]


@pytest.mark.parametrize("name,millions", [("150m", 141.6), ("500m", 503.4), ("1b", 1003.6)])
def test_non_embedding_params(name, millions):
    assert round(non_embedding_params(SHAPES[name]) / 1e6, 1) == millions


@pytest.mark.parametrize(
    "name,body_m,total_96k_m,tied",
    [
        ("3b-deep", 2812.4, 3009.0, True),
        ("3b-balanced", 2818.8, 3113.7, True),
        ("8b", 6979.6, 7766.0, False),
        ("8b-deep", 6946.1, 7732.5, False),
    ],
)
def test_scale_candidate_params_and_tying(name, body_m, total_96k_m, tied):
    s = SCALE_CANDIDATES[name]
    assert s.tie_word_embeddings is tied
    assert round(non_embedding_params(s) / 1e6, 1) == body_m
    assert round(total_params(s, vocab_size=96_000) / 1e6, 1) == total_96k_m


@pytest.mark.parametrize("shape", [*LADDER, *SCALE_CANDIDATES.values()], ids=lambda s: s.name)
def test_ladder_invariants(shape):
    assert shape.head_dim == 128
    assert shape.width % 512 == 0
    assert shape.intermediate % 256 == 0
    assert shape.n_kv_heads & (shape.n_kv_heads - 1) == 0  # power of 2 for TP=2/4/8
    assert shape.n_kv_heads >= 4
    assert shape.rope_theta == 500_000.0


@pytest.mark.parametrize("shape", SCALE_CANDIDATES.values(), ids=lambda s: s.name)
def test_scale_candidates_gqa_ratio_and_tying_policy(shape):
    # ADR 0005 / docs/architecture-benchmark.md: 3:1 or 4:1 GQA at 3B/8B; tied at 3B, untied at 8B.
    assert shape.n_heads // shape.n_kv_heads >= 3
    if shape.name.startswith("3b"):
        assert shape.tie_word_embeddings is True
    elif shape.name.startswith("8b"):
        assert shape.tie_word_embeddings is False
        assert shape.n_heads // shape.n_kv_heads == 4


def test_1b_has_8_kv_heads():
    assert SHAPES["1b"].n_kv_heads == 8


@pytest.mark.parametrize("shape", ALL_SHAPES, ids=lambda s: s.name)
def test_heads_fit(shape):
    assert shape.n_heads % shape.n_kv_heads == 0
    assert shape.n_heads * shape.head_dim == shape.width
