"""
指标口径与显著性检验的正确性
============================

这些函数决定论文里每一个数字。它们出错不会抛异常，只会让结论悄悄偏移，
所以用**独立重算**（显式公式 / sklearn 的其他调用方式）来交叉验证，而不是复用被测实现。
"""

import numpy as np
import pytest
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from src.probe_eval import compute_metrics, mcnemar_exact, paired_bootstrap


# --------------------------------------------------------------------------- #
# compute_metrics：二分类
# --------------------------------------------------------------------------- #
def test_promoter_perfect_prediction():
    y = np.array([0, 0, 1, 1])
    classes = np.array([0, 1])
    proba = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    m = compute_metrics(y, proba, classes, "promoter")
    assert m["auc"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["mcc"] == pytest.approx(1.0)
    assert m["acc"] == pytest.approx(1.0)


def test_promoter_inverted_proba_gives_auc_zero():
    """概率完全反向 → AUC=0（不是 1，也不是 0.5）。能抓到"取错列/取反"的实现。"""
    y = np.array([0, 0, 1, 1])
    classes = np.array([0, 1])
    proba = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    m = compute_metrics(y, proba, classes, "promoter")
    assert m["auc"] == pytest.approx(0.0)


def test_promoter_uses_class_value_not_column_index():
    """正类列必须按**类别值 1** 定位，而不是硬编码第 1 列。

    这里把 classes 顺序反过来（[1, 0]），概率矩阵随之交换。若实现写死 proba[:, 1]，
    AUC 会被算成正类的反向量，结果不再是 1.0。
    """
    y = np.array([0, 0, 1, 1])
    classes = np.array([1, 0])                 # 注意顺序
    proba = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])  # 第 0 列是 P(正类)
    m = compute_metrics(y, proba, classes, "promoter")
    assert m["auc"] == pytest.approx(1.0), "正类列按值定位失败"


def test_promoter_metrics_match_hand_computed():
    """手工算一个非平凡混淆矩阵，核对 f1 / mcc 与公式一致。"""
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    # 让 argmax 直接等于 pred
    proba = np.where(pred[:, None] == 1, [[0.4, 0.6]], [[0.6, 0.4]])
    classes = np.array([0, 1])

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0

    m = compute_metrics(y, proba, classes, "promoter")
    assert m["f1"] == pytest.approx(f1)
    assert m["mcc"] == pytest.approx(mcc)
    assert m["acc"] == pytest.approx((tp + tn) / len(y))


# --------------------------------------------------------------------------- #
# compute_metrics：三分类
# --------------------------------------------------------------------------- #
def _manual_ovr_macro_auc(y, proba, classes):
    return float(np.mean([roc_auc_score((y == c).astype(int), proba[:, i])
                          for i, c in enumerate(classes)]))


def test_splice_macro_auc_is_ovr_macro_not_micro():
    """多分类 AUC 必须是 OvR 逐类再宏平均；micro/weighted 会给出不同数值。"""
    rng = np.random.default_rng(0)
    y = np.array([0] * 20 + [1] * 20 + [2] * 20)
    proba = rng.dirichlet([1.0, 1.0, 1.0], size=len(y))
    classes = np.array([0, 1, 2])

    m = compute_metrics(y, proba, classes, "splice_site")
    assert m["auc"] == pytest.approx(_manual_ovr_macro_auc(y, proba, classes))
    # 反向验证：micro 平均与宏平均在本例中不应巧合相等
    assert m["auc"] != pytest.approx(roc_auc_score(y, proba, multi_class="ovr",
                                                    average="micro"), rel=1e-9)


def test_splice_imperfect_predictions():
    """非完美预测的 macro-F1 / MCC / ACC 与 sklearn 独立调用一致。"""
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 2, 2, 2])
    proba = np.eye(3)[pred]
    classes = np.array([0, 1, 2])

    m = compute_metrics(y, proba, classes, "splice_site")
    assert m["f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, pred))
    assert m["acc"] == pytest.approx(float((pred == y).mean()))


# --------------------------------------------------------------------------- #
# McNemar 精确检验
# --------------------------------------------------------------------------- #
def test_mcnemar_identical_predictions():
    """两次预测完全相同 → 无翻转，返回 (0, 1.0)。"""
    y = np.array([0, 1, 0, 1, 1])
    stat, p = mcnemar_exact(y, y, y)
    assert stat == 0
    assert p == pytest.approx(1.0)


def test_mcnemar_known_asymmetric_case():
    """A 对 9 次而 B 错 9 次、反向只有 1 次 → stat=(9-1)^2/10=6.4，p=binomtest(9,10)。"""
    from scipy import stats

    y = np.zeros(10, dtype=int)
    pred_a = np.zeros(10, dtype=int)
    pred_a[0] = 1                      # A：index 0 错，1..9 对
    pred_b = np.zeros(10, dtype=int)
    pred_b[1:] = 1                     # B：index 0 对，1..9 错
    # → n01 = 9（A 对 B 错），n10 = 1（A 错 B 对）

    stat, p = mcnemar_exact(y, pred_a, pred_b)
    assert stat == pytest.approx((9 - 1) ** 2 / 10)
    assert p == pytest.approx(stats.binomtest(9, 10, 0.5).pvalue)


def test_mcnemar_symmetric_under_swap():
    """交换两个模型的顺序，p 值必须相同（检验是对称的）。"""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 40)
    a = rng.integers(0, 2, 40)
    b = rng.integers(0, 2, 40)
    _, p_ab = mcnemar_exact(y, a, b)
    _, p_ba = mcnemar_exact(y, b, a)
    assert p_ab == pytest.approx(p_ba)


# --------------------------------------------------------------------------- #
# 配对 bootstrap
# --------------------------------------------------------------------------- #
def _toy_proba(quality: float, n: int = 200, seed: int = 0):
    """quality 越大，两类打分分布分得越开（AUC 越高），但**始终有重叠**。

    不能直接用"按类平移一个已归一化的概率"（如 p_pos = q + (1-q)*U）：
    只要 q>0.5，正负类就完全分离、两个模型都 AUC=1.0，ΔAUC 恒为 0，
    测出来的"相等"是生成器的产物而不是模型的性质。
    """
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    z = rng.normal(0.0, 1.0, n) + quality * y   # 类条件均值差 = quality，方差相同 → 必然重叠
    p_pos = 1.0 / (1.0 + np.exp(-z))
    return y, np.column_stack([1 - p_pos, p_pos])


def test_bootstrap_identical_models_gives_p_one():
    """两个模型完全相同 → ΔAUC 恒为 0，双侧 p 被夹到 1.0，不是 0。"""
    y, proba = _toy_proba(1.0)
    res = paired_bootstrap(y, proba, proba, np.array([0, 1]), "promoter", n_boot=50)
    assert res["delta_auc_mean"] == pytest.approx(0.0)
    assert res["p_two_sided"] == pytest.approx(1.0)


def test_bootstrap_clear_winner_flags_floor():
    """一个模型明显更好 → ΔAUC>0 全部重采样不跨 0，p 触发加一校正下限 2/(n+1)。

    两个模型必须用**独立噪声**（不同 seed）：若共用同一组噪声，质量参数只是单调变换，
    排序完全一致、ΔAUC 恒为 0 —— 那是测试自己在造假。
    """
    y, good = _toy_proba(1.6, seed=1)
    _, bad = _toy_proba(0.3, seed=2)
    res = paired_bootstrap(y, good, bad, np.array([0, 1]), "promoter", n_boot=200)
    assert res["delta_auc_mean"] > 0
    assert res["p_floor_reached"] is True
    assert res["p_two_sided"] == pytest.approx(2 / (res["n_boot_effective"] + 1))
    assert res["ci95_low"] > 0


def test_bootstrap_direction_flips_sign():
    """交换 A/B 后 ΔAUC 应反号，CI 端点镜像——防止实现里方向写反。"""
    y, good = _toy_proba(1.6, seed=1)
    _, bad = _toy_proba(0.3, seed=2)
    fwd = paired_bootstrap(y, good, bad, np.array([0, 1]), "promoter", n_boot=200)
    rev = paired_bootstrap(y, bad, good, np.array([0, 1]), "promoter", n_boot=200)
    assert fwd["delta_auc_mean"] == pytest.approx(-rev["delta_auc_mean"], abs=1e-12)


def test_bootstrap_is_deterministic_for_same_seed():
    """同 seed 必须复现完全相同的区间，否则论文数字无法重现。"""
    y, good = _toy_proba(1.3, seed=1)
    _, bad = _toy_proba(0.4, seed=2)
    a = paired_bootstrap(y, good, bad, np.array([0, 1]), "promoter", n_boot=100, seed=7)
    b = paired_bootstrap(y, good, bad, np.array([0, 1]), "promoter", n_boot=100, seed=7)
    assert a == b
