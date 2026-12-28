import pytest

from rai.model_shapes import SHAPES, non_embedding_params

LADDER = [SHAPES[k] for k in ("150m", "500m", "1b")]


@pytest.mark.parametrize("name,millions", [("150m", 141.6), ("500m", 503.4), ("1b", 1003.6)])
def test_non_embedding_params(name, millions):
    assert round(non_embedding_params(SHAPES[name]) / 1e6, 1) == millions


@pytest.mark.parametrize("shape", LADDER, ids=lambda s: s.name)
def test_ladder_invariants(shape):
    assert shape.head_dim == 128
    assert shape.width % 512 == 0
    assert shape.intermediate % 256 == 0
    assert shape.n_kv_heads & (shape.n_kv_heads - 1) == 0  # power of 2 for TP=2/4/8
    assert shape.n_kv_heads >= 4
    assert shape.rope_theta == 500_000.0


def test_1b_has_8_kv_heads():
    assert SHAPES["1b"].n_kv_heads == 8


@pytest.mark.parametrize("shape", SHAPES.values(), ids=lambda s: s.name)
def test_heads_fit(shape):
    assert shape.n_heads % shape.n_kv_heads == 0
    assert shape.n_heads * shape.head_dim == shape.width
