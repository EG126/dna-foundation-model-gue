"""
`extract_embeddings.pool_all` 的池化不变量
==========================================

为什么单独测这个：池化是整条流水线里**错了也不会报错**的一环。给 pad 位置塞脏值、
或者分母用了序列全长而不是有效长度，指标只会悄悄下降几个千分点，而论文里那点 ΔAUC
本来就是千分点量级——这种 bug 足以把结论方向改掉却不留任何痕迹。

这里的做法是把 pad 位置填成极端值（±1e6），任何"忘了 mask"的实现都会立刻暴露。
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.extract_embeddings import pool_all


def make_batch():
    """B=2, L=4, H=2；第二条序列只有前 2 个 token 有效。pad 位置填极端值。"""
    h = torch.tensor([
        [[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]],
        [[1.0, 1.0], [3.0, 3.0], [1e6, -1e6], [1e6, -1e6]],
    ])
    mask = torch.tensor([[1, 1, 1, 1],
                         [1, 1, 0, 0]])
    return h, mask


def test_mean_ignores_padding():
    """mean 必须只在有效 token 上求平均：第二条应为 (1+3)/2=2，不是含 1e6 的任何结果。"""
    h, mask = make_batch()
    out = pool_all(h, mask)["mean"]
    np.testing.assert_allclose(out[1], [2.0, 2.0], rtol=0, atol=1e-6)


def test_mean_divides_by_valid_length_not_full_length():
    """分母是有效长度：若误用全长 4，第二条会得到 (1+3+1e6+1e6)/4 ≈ 5e5。"""
    h, mask = make_batch()
    out = pool_all(h, mask)["mean"]
    assert np.abs(out[1]).max() < 10.0, "mean 里混入了 pad 位置的脏值"


def test_mean_full_length_sequence_unchanged():
    """整条序列无 pad 时，mean 就是普通平均 (1+3+5+7)/4 = 4。"""
    h, mask = make_batch()
    out = pool_all(h, mask)["mean"]
    np.testing.assert_allclose(out[0], [4.0, 4.0], rtol=0, atol=1e-6)


def test_max_ignores_padding():
    """max 必须跳过 pad：第二条 pad 位置是 1e6 / -1e6，结果应为 3，不是 1e6。"""
    h, mask = make_batch()
    out = pool_all(h, mask)["max"]
    np.testing.assert_allclose(out[1], [3.0, 3.0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out[0], [7.0, 7.0], rtol=0, atol=1e-6)


def test_cls_is_position_zero():
    """[CLS] 池化取位置 0，与 mask 无关（DNABERT-2 的 [CLS] 恒在首 token）。"""
    h, mask = make_batch()
    out = pool_all(h, mask)["cls"]
    np.testing.assert_allclose(out, [[1.0, 1.0], [1.0, 1.0]], rtol=0, atol=1e-6)


def test_output_dtypes_and_shapes():
    """三种池化都返回 float32 的 (B, H)，避免后续 scaler 因 dtype 悄悄升位。"""
    h, mask = make_batch()
    out = pool_all(h, mask)
    assert set(out) == {"mean", "max", "cls"}
    for k, v in out.items():
        assert isinstance(v, np.ndarray), k
        assert v.dtype == np.float32, f"{k}: {v.dtype}"
        assert v.shape == (2, 2), f"{k}: {v.shape}"


def test_all_masked_row_does_not_divide_by_zero():
    """极端情况：某行全被 mask（clamp(min=1) 兜底），不能产生 NaN/Inf。"""
    h = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    mask = torch.tensor([[0, 0]])
    out = pool_all(h, mask)["mean"]
    assert np.isfinite(out).all(), out
    np.testing.assert_allclose(out, [[0.0, 0.0]], atol=1e-6)


def test_mask_dtype_long_or_bool():
    """mask 传 long 或 bool 都应得到相同结果（tokenizer 两种都可能给）。"""
    h, mask = make_batch()
    a = pool_all(h, mask)
    b = pool_all(h, mask.bool())
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-6)
