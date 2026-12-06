"""
生成 `data/sample/` 下的示例数据（分层随机抽样，可复现）
=========================================================

为什么需要这个脚本
------------------
示例数据曾经是"从 test.csv 取前若干行"的一次性交互产物，导致取样全部落在文件头部。
test.csv 头部恰好是一段偏难的样本块（该块内负类平均 P=0.667，全表负类平均 P=0.196），
于是同一个 k-mer 探针在示例数据上只有 AUC 0.6516、预测阳性率 82.5%，而完整 test 集是
AUC 0.9449、阳性率 50.4% —— 任何验收者一跑就会怀疑主结果是编的。

本脚本把抽样过程固化为分层随机抽样（固定 seed），并自带自检：
若示例数据上的表现偏离官方 test 集口径（阳性率失衡 / AUC 坍塌），直接非零退出。

用法
----
  python data/make_sample.py                 # 重新生成示例数据 + 自检
  python data/make_sample.py --verify-only   # 只跑自检，不改文件
  python data/make_sample.py --seed 7        # 换种子（自检阈值不变）

前置条件：先运行 `data/prepare_data.py` 生成 `data/processed/<task>/{train,dev,test}.csv`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "sample"
PROBES = ROOT / "models" / "probes"

# task -> (每类抽多少条, 期望的完整 test 集指标, 自检下限)
SPEC = {
    "promoter": {
        "per_class": 100,
        "full_test": {"auc": 0.9449, "f1": 0.8788},
        # 200 条子集的 AUC 标准误约 0.02–0.03，故下限放在 0.90：
        # 正常随机抽样应落在 0.93–0.97，而"取文件头部"式的偏差会掉到 0.65。
        "assert_auc_min": 0.90,
    },
    "splice_site": {
        "per_class": 100,
        "full_test": {"macro_f1": 0.5036},
        # 三分类 macro-F1 的抽样波动更大，且该任务本身偏难（负类占 56%）。
        "assert_macro_f1_min": 0.44,
    },
}


def stratified_sample(task: str, seed: int, split: str = "test") -> pd.DataFrame:
    """按 label 分层，每类各抽 per_class 条；用 seed 保证可复现。"""
    src = PROC / task / f"{split}.csv"
    if not src.exists():
        sys.exit(f"缺少 {src}；请先运行 `python data/prepare_data.py`。")
    df = pd.read_csv(src)
    per = SPEC[task]["per_class"]
    rng = np.random.default_rng(seed)

    parts = []
    for label, grp in df.groupby("label", sort=True):
        # 同一序列可能在 test 内重复，先去重再抽，避免示例数据里出现完全相同的两条
        grp = grp.drop_duplicates(subset=["sequence"])
        if len(grp) < per:
            sys.exit(f"{task} 的 label={label} 只有 {len(grp)} 条，不足 {per} 条。")
        pick = rng.choice(grp.index.to_numpy(), size=per, replace=False)
        parts.append(df.loc[pick])

    out = pd.concat(parts, ignore_index=True)
    # 打乱行序，避免按类别成块排列（否则读者容易误以为是有序的）
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out[["sequence", "label"]]


def check(task: str, df: pd.DataFrame) -> tuple[bool, list[str]]:
    """用随仓库提交的 k-mer 探针跑一遍示例数据，检查是否与官方 test 集口径一致。"""
    import joblib
    from sklearn.metrics import f1_score, roc_auc_score

    probe = PROBES / f"kmer_{task}_k6.joblib"
    if not probe.exists():
        return True, [f"[跳过] 未找到 {probe.name}，无法自检"]
    pack = joblib.load(probe)
    X = pack["tfidf"].transform(pack["vectorizer"].transform(df["sequence"].tolist()))
    proba = pack["clf"].predict_proba(X)
    classes = [int(c) for c in pack["classes"]]
    y = df["label"].to_numpy()
    pred = np.asarray(classes)[proba.argmax(1)]

    msgs, ok = [], True
    if len(classes) == 2:
        auc = roc_auc_score(y, proba[:, classes.index(1)])
        pos_pred = float((pred == 1).mean())
        pos_true = float((y == 1).mean())
        msgs.append(f"AUC={auc:.4f}（完整 test 集 {SPEC[task]['full_test']['auc']:.4f}）")
        msgs.append(f"预测阳性率={pos_pred:.3f} vs 真值阳性率={pos_true:.3f}")
        if auc < SPEC[task]["assert_auc_min"]:
            ok = False
            msgs.append(f"[失败] AUC {auc:.4f} < 下限 {SPEC[task]['assert_auc_min']}，疑似抽样偏差")
        # 原始 bug 的指纹：预测阳性率远高于真值阳性率
        if abs(pos_pred - pos_true) > 0.15:
            ok = False
            msgs.append("[失败] 预测阳性率与真值阳性率相差 >0.15，探针几乎全判阳性")
    else:
        mf1 = f1_score(y, pred, average="macro")
        msgs.append(f"macro-F1={mf1:.4f}（完整 test 集 {SPEC[task]['full_test']['macro_f1']:.4f}）")
        if mf1 < SPEC[task]["assert_macro_f1_min"]:
            ok = False
            msgs.append(
                f"[失败] macro-F1 {mf1:.4f} < 下限 {SPEC[task]['assert_macro_f1_min']}"
            )
        # 三分类还要检查预测是否退化成"只猜某一类"
        for c in classes:
            frac = float((pred == c).mean())
            if frac < 0.05:
                ok = False
                msgs.append(f"[失败] 类别 {c} 几乎不被预测（{frac:.1%}），模型退化")
    return ok, msgs


def main() -> int:
    ap = argparse.ArgumentParser(description="生成并自检 data/sample/ 示例数据")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-only", action="store_true", help="只自检，不重写文件")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for task in SPEC:
        if args.verify_only:
            path = OUT / f"{task}_sample.csv"
            if not path.exists():
                print(f"[跳过] {path.name} 不存在")
                continue
            df = pd.read_csv(path)
        else:
            df = stratified_sample(task, args.seed)
            df.to_csv(OUT / f"{task}_sample.csv", index=False)

        ok, msgs = check(task, df)
        all_ok &= ok
        print(f"\n[{task}] n={len(df)}  类别分布={dict(df['label'].value_counts().sort_index())}")
        for m in msgs:
            print("   " + m)

    print("\n自检" + ("通过 ✅" if all_ok else "未通过 ❌"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
