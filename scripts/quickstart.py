"""
三分钟自检：新克隆的仓库能不能真的跑起来
========================================

`README` 里的主流程需要先下载 GUE（数 GB）并提取表征（数小时），所以一个全新 clone
实际上"什么都跑不了、也看不到任何数字"。本脚本填补这个缺口：只用随仓库提交的资产
（`data/sample/` + `models/probes/`）在几秒内产出可核对的结果。

它会做四件事
------------
1. 盘点仓库自带资产（示例数据 / 探针 / 表征 / 模型权重）在不在
2. 校验示例数据的结构（列名、字符集、类别平衡、长度）
3. 用自带的 k-mer 探针在示例数据上复算指标，与完整 test 集对照
4. 若本地已有 `embeddings/`（gitignore，需自行生成），顺带复算集成收益

用法
----
  python scripts/quickstart.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

TASKS = {
    "promoter": {"n_classes": 2, "cn": "启动子识别", "full_test_auc": 0.9449, "len": 300},
    "splice_site": {"n_classes": 3, "cn": "剪接位点识别", "full_test_auc": 0.7242, "len": 400},
}
PROBES = ROOT / "models" / "probes"
SAMPLE = ROOT / "data" / "sample"
EMB = ROOT / "embeddings"


def hr(title: str) -> None:
    print(f"\n{'─' * 66}\n{title}\n{'─' * 66}")


def inventory() -> dict:
    """盘点资产：只报告存在与否，不报体积（体积在 .gitignore 里本就没有）。"""
    items = {
        "示例数据 data/sample/": (SAMPLE / "promoter_sample.csv").exists()
        and (SAMPLE / "splice_site_sample.csv").exists(),
        "线性探针 models/probes/（20 个 joblib）": len(list(PROBES.glob("*.joblib"))) >= 20,
        "表征 embeddings/（需自行生成）": EMB.exists() and any(EMB.glob("*.npy")),
        "DNABERT-2 权重 models/dnabert2/（需自行下载）": (
            ROOT / "models" / "dnabert2" / "config.json"
        ).exists(),
        "处理后数据 data/processed/（需自行下载 GUE）": (
            ROOT / "data" / "processed" / "promoter" / "test.csv"
        ).exists(),
    }
    for k, v in items.items():
        mark = "✅" if v else "—"
        print(f"  {mark}  {k}")
    return items


def check_sample(task: str, df: pd.DataFrame) -> None:
    meta = TASKS[task]
    assert list(df.columns) == ["sequence", "label"], f"{task} 列名异常: {list(df.columns)}"
    assert df["sequence"].str.fullmatch("[ACGT]+").all(), f"{task} 含非 ACGT 字符"
    assert df["sequence"].str.len().eq(meta["len"]).all(), f"{task} 序列长度不是 {meta['len']} bp"
    assert df["label"].nunique() == meta["n_classes"], f"{task} 类别数不足"
    counts = df["label"].value_counts().sort_index().to_dict()
    print(f"  {meta['cn']:8s} n={len(df):3d}  长度={meta['len']} bp  类别分布={counts}")


def evaluate_kmer(task: str, df: pd.DataFrame) -> dict:
    from sklearn.metrics import f1_score, roc_auc_score

    pack = joblib.load(PROBES / f"kmer_{task}_k6.joblib")
    X = pack["tfidf"].transform(pack["vectorizer"].transform(df["sequence"].tolist()))
    proba = pack["clf"].predict_proba(X)
    classes = np.asarray([int(c) for c in pack["classes"]])
    y = df["label"].to_numpy()

    if TASKS[task]["n_classes"] == 2:
        auc = roc_auc_score(y, proba[:, list(classes).index(1)])
        pred = classes[proba.argmax(1)]
        f1 = f1_score(y, pred, pos_label=1)
        extra = f"阳性率 {float((pred == 1).mean()):.3f}（真值 {float((y == 1).mean()):.3f}）"
    else:
        auc = float(np.mean([roc_auc_score((y == c).astype(int), proba[:, i])
                             for i, c in enumerate(classes)]))
        f1 = f1_score(y, classes[proba.argmax(1)], average="macro")
        extra = "macro-F1"
    return {"auc": auc, "f1": f1, "extra": extra}


def ensemble_preview() -> None:
    """本地有 embeddings 时，秒级复算一次集成收益（dev 选权重，test 报数）。"""
    from src.probe_eval import compute_metrics

    for task in TASKS:
        dev = pd.read_csv(ROOT / "data" / "processed" / task / "dev.csv")
        test = pd.read_csv(ROOT / "data" / "processed" / task / "test.csv")
        kp = joblib.load(PROBES / f"kmer_{task}_k6.joblib")
        classes = np.asarray([int(c) for c in kp["classes"]])
        order = np.argsort(classes)
        classes = classes[order]

        def km(df):
            X = kp["tfidf"].transform(kp["vectorizer"].transform(df["sequence"].tolist()))
            return kp["clf"].predict_proba(X)[:, order]

        fp = joblib.load(PROBES / f"{task}_nt500m_mean.joblib")
        prob = {}
        for split, df in (("dev", dev), ("test", test)):
            fet = np.load(EMB / f"nt500m_mean_{task}_{split}.npy")
            prob[split] = fp["clf"].predict_proba(fp["scaler"].transform(fet))[:, order]

        ws = np.round(np.arange(0, 1.001, 0.05), 2)
        dev_auc = [compute_metrics(dev["label"].to_numpy(), w * prob["dev"] + (1 - w) * km(dev),
                                   classes, task)["auc"] for w in ws]
        w = float(ws[int(np.argmax(dev_auc))])
        m_k = compute_metrics(test["label"].to_numpy(), km(test), classes, task)
        m_f = compute_metrics(test["label"].to_numpy(), prob["test"], classes, task)
        m_e = compute_metrics(test["label"].to_numpy(), w * prob["test"] + (1 - w) * km(test),
                              classes, task)
        print(f"  {TASKS[task]['cn']:8s} w*={w:.2f}  test AUC  k-mer {m_k['auc']:.4f} | "
              f"NT-500M {m_f['auc']:.4f} | 集成 {m_e['auc']:.4f}")


def main() -> int:
    t0 = time.time()
    print("DNA 基础模型冻结表征 · 仓库自检")
    print(f"仓库: {ROOT}")

    hr("1/4 资产盘点")
    inv = inventory()

    hr("2/4 示例数据结构校验")
    dfs = {}
    for task in TASKS:
        path = SAMPLE / f"{task}_sample.csv"
        if not path.exists():
            print(f"  ❌ 缺少 {path.relative_to(ROOT)}")
            return 1
        dfs[task] = pd.read_csv(path)
        check_sample(task, dfs[task])

    hr("3/4 用自带 k-mer 探针复算示例数据指标")
    print(f"  （完整 test 集参考值：promoter AUC {TASKS['promoter']['full_test_auc']}、"
          f"splice AUC {TASKS['splice_site']['full_test_auc']}）\n")
    ok = True
    for task, df in dfs.items():
        r = evaluate_kmer(task, df)
        print(f"  {TASKS[task]['cn']:8s} AUC={r['auc']:.4f}  F1={r['f1']:.4f}  {r['extra']}")
        # 阈值只管"有没有严重脱节"，不管抽样波动：200/300 条子集的标准误就有 0.02–0.03
        floor = 0.90 if TASKS[task]["n_classes"] == 2 else 0.65
        if r["auc"] < floor:
            ok = False
            print(f"    ↳ 低于下限 {floor}，可疑")
    print("\n  " + ("✅ 与主结果同量级" if ok else "❌ 示例数据可能与主结果脱节，请跑 data/make_sample.py 重生成"))

    hr("4/4 集成收益预演（需要 embeddings/）")
    if inv["表征 embeddings/（需自行生成）"] and inv["处理后数据 data/processed/（需自行下载 GUE）"]:
        ensemble_preview()
    else:
        print("  跳过：本地没有 embeddings/ 或 data/processed/。")
        print("  补齐后可用：python src/ensemble_eval.py  （约 20 秒，产出 figures/ensemble_curve.png）")

    hr("下一步")
    print("  能直接跑： python app.py          # 演示界面（首次预测载入 DNABERT-2）")
    print("  想跑主流程：")
    print("    1) 下载 GUE 到 data/raw/<task>/{train,dev,test}.parquet")
    print("    2) python data/prepare_data.py")
    print("    3) python src/baseline_kmer.py            # 约 1 分钟")
    print("    4) python src/extract_embeddings.py --model dnabert2 --threads 8")
    print("    5) python src/probe_eval.py               # 约 20 分钟")
    print(f"\n总耗时 {time.time() - t0:.2f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
