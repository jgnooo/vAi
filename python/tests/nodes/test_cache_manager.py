"""CacheManagerNode: K / V written from the start position, K turned by RoPE, end_pos written.

A cache is state across forwards, so these run a net by hand instead of check_node().
The whole cache leaves through a PermuteNode copy, as the cache buffer itself is a
parameter the host does not read back.
"""

import numpy as np
import pytest
from node_check import FP16, TRANS

import pyvai
from pyvai import nodes

HKV, DH, ROWS = 2, 8, 16


class _Net(pyvai.NeuralNet):
    def __init__(self, **cache_args):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.cache = nodes.CacheManagerNode(
            head_dim=DH,
            num_kv_heads=HKV,
            kv_cache_size=ROWS,
            kv_cache_dtype=pyvai.Dtype.F32,
            **cache_args,
        )
        (
            self.input("k")
            - "K" / self.cache / "outK"
            - nodes.PermuteNode(perms=[1, 0, 2])
            - self.output("kc")
        )
        (
            self.input("v")
            - "V" / self.cache / "outV"
            - nodes.PermuteNode(perms=[1, 0, 2])
            - self.output("vc")
        )


class _RopeAttentionNet(pyvai.NeuralNet):
    """No cache: the cache manager turns K, the attention Q."""

    def __init__(self, rope, dh):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.cache = nodes.CacheManagerNode(
            head_dim=dh, num_kv_heads=HKV, kv_cache_size=0, rope=rope
        )
        self.attn = nodes.AttentionNode(
            num_q_heads=2 * HKV, head_dim=dh, num_kv_heads=HKV, causal=False, rope=rope
        )
        self.input("q") - "Q" / self.attn - self.output("out")
        self.input("k") - "K" / self.cache / "outK" - "K" / self.attn
        self.input("v") - "V" / self.cache / "outV" - "V" / self.attn


def _tensor(array):
    return pyvai.Tensor.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def _forward(net, **arrays):
    out = net(**{name: _tensor(a) for name, a in arrays.items()})
    return {name: t.to_numpy() for name, t in out.items()}


def _rope(k, start, base=10000.0):
    """Half-split RoPE of k [H, T, Dh] at positions start, start + 1, ..."""
    half = k.shape[-1] // 2
    freq = base ** (-np.arange(half) / half)
    angle = (start + np.arange(k.shape[1]))[:, None] * freq[None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = k[..., :half], k[..., half:]
    return np.concatenate([cos * x1 - sin * x2, sin * x1 + cos * x2], axis=-1)


def _grid_positions(prefix, width, height, grids, shared):
    """Row and column of each token: `grids` grids `width` x `height`, each behind `prefix`
    tokens at (0, 0); the grid from (1, 1) behind a prefix, else from (0, 0), and every grid
    token at (1, 1) when shared."""
    first = 1 if prefix else 0
    rows, cols = [], []
    for _ in range(grids):
        rows += [0] * prefix
        cols += [0] * prefix
        for r in range(height):
            for c in range(width):
                rows.append(1 if shared else first + r)
                cols.append(1 if shared else first + c)
    return np.array(rows, dtype=np.float64), np.array(cols, dtype=np.float64)


def _grid_rope(x, rows, cols, base):
    """Grid2D RoPE of x [H, T, Dh]: pairs d and d + Dh / 2, the first half turning by the row."""
    half = x.shape[-1] // 2
    freq = base ** (-np.arange(half // 2) / (half // 2))
    angle = np.concatenate([rows[:, None] * freq, cols[:, None] * freq], axis=-1)
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([cos * x1 - sin * x2, sin * x1 + cos * x2], axis=-1)


def _attend(q, k, v):
    """Softmax attention of q [2 HKV, T, Dh] over k, v [HKV, T, Dh], two query heads a KV
    head; [T, 2 HKV, Dh] as the attention lays it out."""
    k, v = np.repeat(k, 2, axis=0), np.repeat(v, 2, axis=0)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    return ((p / p.sum(axis=-1, keepdims=True)) @ v).transpose(1, 0, 2)


def test_cache_manager_appends_and_advances():
    rng = np.random.default_rng(0)
    net = _Net()
    k1, v1 = rng.standard_normal((HKV, 3, DH)), rng.standard_normal((HKV, 3, DH))
    k2, v2 = rng.standard_normal((HKV, 2, DH)), rng.standard_normal((HKV, 2, DH))

    _forward(net, k=k1, v=v1)
    assert net.cache.end_pos == 3

    out = _forward(net, k=k2, v=v2)
    assert net.cache.end_pos == 5
    kc, vc = out["kc"].transpose(1, 0, 2), out["vc"].transpose(1, 0, 2)
    np.testing.assert_array_equal(kc[:, :3], k1.astype(np.float32))
    np.testing.assert_array_equal(kc[:, 3:5], k2.astype(np.float32))
    np.testing.assert_array_equal(vc[:, :3], v1.astype(np.float32))
    np.testing.assert_array_equal(vc[:, 3:5], v2.astype(np.float32))
    # V past the keys is zeroed up to the next 64 rows.
    np.testing.assert_array_equal(vc[:, 5:], 0.0)


def test_cache_manager_rope():
    rng = np.random.default_rng(1)
    net = _Net(rope=pyvai.RopeConfig(base=10000.0))
    k1, v1 = rng.standard_normal((HKV, 3, DH)), rng.standard_normal((HKV, 3, DH))
    k2, v2 = rng.standard_normal((HKV, 2, DH)), rng.standard_normal((HKV, 2, DH))

    _forward(net, k=k1, v=v1)
    out = _forward(net, k=k2, v=v2)
    kc = out["kc"].transpose(1, 0, 2)
    # sin / cos in fp32: the TRANS tier.
    np.testing.assert_allclose(kc[:, :3], _rope(k1, 0), rtol=TRANS[0], atol=TRANS[1])
    np.testing.assert_allclose(kc[:, 3:5], _rope(k2, 3), rtol=TRANS[0], atol=TRANS[1])


def test_cache_manager_start_pos():
    """A borrowed start: written from the other cache's end_pos, which stays."""
    rng = np.random.default_rng(2)
    prefix = _Net()
    _forward(prefix, k=rng.standard_normal((HKV, 3, DH)), v=rng.standard_normal((HKV, 3, DH)))
    assert prefix.cache.end_pos == 3

    expert = _Net()
    expert.cache.set_start_pos(prefix.cache)
    k, v = rng.standard_normal((HKV, 2, DH)), rng.standard_normal((HKV, 2, DH))
    for _ in range(2):  # every step at the same rows
        out = _forward(expert, k=k, v=v)
        assert expert.cache.end_pos == 5 and prefix.cache.end_pos == 3
    np.testing.assert_array_equal(out["kc"].transpose(1, 0, 2)[:, 3:5], k.astype(np.float32))


# Dh 8 runs the naive kernel, Q turned in a pass of its own; Dh 64 an FA kernel, Q turned as it is staged in fp16.
@pytest.mark.parametrize("dh, T, tol", [(8, 5, TRANS), (64, 16, FP16)])
def test_cache_manager_no_cache_rope_attention(dh, T, tol):
    """No cache: K turned by the cache manager and Q by the attention, both from position 0."""
    rng = np.random.default_rng(3)
    net = _RopeAttentionNet(pyvai.RopeConfig(base=10000.0), dh)
    q = rng.standard_normal((2 * HKV, T, dh))
    k, v = rng.standard_normal((HKV, T, dh)), rng.standard_normal((HKV, T, dh))

    out = net(q=_tensor(q), k=_tensor(k), v=_tensor(v)).to_numpy()  # one output: a Tensor
    want = _attend(_rope(q, 0), _rope(k, 0), v)
    np.testing.assert_allclose(out, want, rtol=tol[0], atol=tol[1])


# A token ahead of one grid; grids one after another (set_grid_height), with and without a
# token ahead of each; and every grid token at one position, as Depth Anything 3's views.
@pytest.mark.parametrize(
    "prefix, grids, shared", [(1, 1, False), (0, 3, False), (1, 3, False), (1, 3, True)]
)
@pytest.mark.parametrize("dh, tol", [(8, TRANS), (64, FP16)])
def test_cache_manager_no_cache_grid_rope_attention(prefix, grids, shared, dh, tol):
    """Grid2D: K turned by the cache manager and Q by the attention at the same rows and
    columns."""
    width, height = 3, 2
    rope = pyvai.RopeConfig(
        pos_type=pyvai.RopePosType.GRID2D,
        base=100.0,
        prefix_tokens=prefix,
        shared_grid_pos=shared,
    )
    net = _RopeAttentionNet(rope, dh)
    for node in (net.cache, net.attn):
        node.set_grid_width(width)
        if grids > 1:
            node.set_grid_height(height)

    T = grids * (prefix + width * height)
    rng = np.random.default_rng(4)
    q = rng.standard_normal((2 * HKV, T, dh))
    k, v = rng.standard_normal((HKV, T, dh)), rng.standard_normal((HKV, T, dh))

    out = net(q=_tensor(q), k=_tensor(k), v=_tensor(v)).to_numpy()
    rows, cols = _grid_positions(prefix, width, height, grids, shared)
    want = _attend(_grid_rope(q, rows, cols, 100.0), _grid_rope(k, rows, cols, 100.0), v)
    np.testing.assert_allclose(out, want, rtol=tol[0], atol=tol[1])
