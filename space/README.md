---
title: DNA Sequence Triage
emoji: 🧬
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
app_port: 7860
pinned: false
license: mit
short_description: 冻结 DNA 基础模型 vs k-mer 基线，逐位突变看探针盯着哪几个碱基
---

# DNA 序列判读台

同一段序列，**k-mer 词频基线**与 **DNABERT-2（117M，冻结）表征 + 线性探针**各判一次，
再用饱和突变扫描（ISM）看探针的关注位点。参数全部冻结，界面只做前向推理，不训练。

## 三个标签页

1. **序列判读** —— 输入 20–2000 bp 的 ACGT 序列（或点内置示例），并排给出 k-mer 基线与
   DNABERT-2 的逐类概率、判读结论、两者是否同向（MATCH / MISMATCH），以及按 10 bp 分组的
   碱基轨道。
2. **突变扫描** —— 指定区间（默认 180–220），对每个位置做 3 种替换，输出逐位 |Δ| 柱状、
   Top 位点表、热图。
3. **关于** —— 项目背景、GUE 两个子集上的结果摘要、已知限制。

## 运行时依赖

- 权重**不打进仓库**：首次点击「运行判读」时从 `zhihan1996/DNABERT-2-117M` 下载（约 470 MB），
  之后常驻内存。若仓库里存在 `models/dnabert2/`（本地离线用法），会优先走本地。
- 4 个探针（`models/probes/*.joblib`，共约 260 KB）随 Space 一起分发，不重新训练。

## 锚点（可复现的读数）

| 示例 | 判读 | DNABERT-2 | k-mer k=6 |
|---|---|---|---|
| 启动子（阳性，test#501） | 启动子 | **0.7263** | **0.8727** |
| 供体位点（donor，test#3934） | 供体位点 | **0.7263** | 0.5865（非剪接 → MISMATCH） |

ISM 默认窗口 180–220（40 位 × 3 替换 = 120 条突变体），供体样本 max\|Δ\| = 0.1041，
最强扰动 200 G→T。

## 已知限制

- 概率接近 1 时 Δ 会被压缩，ISM 的分辨率依赖概率未饱和。
- DNABERT-2 用 BPE 动态分词，单碱基替换会牵动相邻 token 边界，邻近位点有连带噪声。
- 剪接任务是三分类，负类占 56%，macro-F1 约 0.55，指标不与二分类直接比较。

## 许可

- **代码**（`app.py`、探针的构建脚本）：MIT。
- **示例数据**（`data/sample/examples.json` 里的 5 条序列）来自 GUE 基准，遵循原始数据提供方条款，
  **不适用 MIT**。frontmatter 的 `license: mit` 只覆盖代码与本页文档。

源码、结果表与完整方法见主仓库：<https://github.com/EG126/dna-foundation-model-gue>
