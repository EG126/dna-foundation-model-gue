# DNA 基础模型冻结表征 · GUE 启动子与剪接位点识别

> 在 GUE（Genome Understanding Evaluation）基准上，用**冻结的 DNA 基础模型表征 + 线性探针**做基因组序列分类，并与 k-mer 词频基线对比；附带饱和突变扫描解释与 Gradio 演示界面。

![python](https://img.shields.io/badge/python-3.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![device](https://img.shields.io/badge/device-CPU-lightgrey)
![repo](https://img.shields.io/badge/GitHub-EG126%2Fdna--foundation--model--gue-181717)

仓库地址：<https://github.com/EG126/dna-foundation-model-gue>

---

## 研究背景

DNA 基础模型（DNABERT-2、Nucleotide Transformer、HyenaDNA 等）在预训练阶段见过大量跨物种基因组序列，理论上其隐层表征已经编码了启动子、剪接位点这类调控元件的信息。本项目不改动任何预训练参数，只在冻结表征上训练一个线性分类器（linear probe），检验"不微调能用多好"。同时以 k-mer 词频 + TF-IDF + 逻辑回归作为强基线，避免把"表征有用"与"模型容量大"混为一谈。所有实验在**纯 CPU** 笔记本上完成，可完整复现。

---

## 功能

- **三模型对比**：HyenaDNA-tiny（0.44 M）、DNABERT-2-117M、NT-v2-500M，统一走"末层隐状态 → mean/max/[CLS] 池化 → 标准化 → 逻辑回归"。
- **两种任务**：启动子二分类（promoter，300 bp）与剪接位点三分类（splice_site，400 bp，0=受体 / 1=供体 / 2=非剪接）。
- **严格基线**：k-mer（k=3~6）+ TF-IDF + 逻辑回归，指标口径与探针完全一致；附数据泄漏检查、去重消融、二值化消融。
- **统计检验**：5 种子配对 t 检验 + test 集 2000 次配对 bootstrap + McNemar 精确检验，p 值全部由运行产生。
- **可解释性**：DNABERT-2 探针的逐位饱和突变扫描（ISM），输出 L×4 Δscore 矩阵与热图。
- **交互演示**：`app.py` 提供三个标签页（序列分类 / 突变扫描 / 关于），启动时不训练、不联网（权重已在本地时）。

---

## 环境与安装

- **Python 3.13**（实测 3.13.14，Windows 11，CPU only，无 CUDA）
- 内存建议 ≥ 16 GB（NT-500M 为 4.93 亿参数，是三者中最重的；实验机器为 16 GB / 12 逻辑核）

```bash
git clone https://github.com/EG126/dna-foundation-model-gue.git
cd dna-foundation-model-gue

# CPU 版 torch 走 PyTorch 官方源（requirements.txt 内已配置 extra-index-url）
pip install -r requirements.txt
```

> **为什么固定 `torch==2.7.1+cpu`**：PyPI 上的 `torch` 会连带安装约 2.5 GB 的 CUDA 依赖，纯 CPU 环境下没必要。
> 若你的平台没有 cp313 轮子，可把 `requirements.txt` 里的版本号放宽到与本地 Python 匹配的版本。

演示界面启动：

```bash
python app.py            # 打开 http://127.0.0.1:7860
```

首次预测时才会载入 DNABERT-2（约 440 MB）。若 `models/dnabert2/` 不存在，会自动从 HuggingFace 下载；离线环境请先执行下文的权重下载命令。

---

## 四条一键运行命令

```bash
# 1) 基线：k-mer(k=3..6) + TF-IDF + 逻辑回归，两个任务全跑（约 1 分钟）
python src/baseline_kmer.py

# 2) 冻结表征提取：以 DNABERT-2 为例（全量约 63 分钟；--limit 10 可先冒烟测试）
python src/fetch_models.py --only dnabert2        # 先把权重下到 models/dnabert2/
python src/extract_embeddings.py --model dnabert2 --threads 8

# 3) 评估：18 种配置的线性探针 + 显著性检验 + 对比图（约 20 分钟）
python src/probe_eval.py

# 4) 突变扫描：对测试集第 3934 条供体序列做逐位饱和突变（约 30–60 秒）
python src/ism_scan.py --task splice_site --split test --index 3934 --topk 10
```

辅助命令：

```bash
python data/prepare_data.py            # parquet → 统一 csv，并做泄漏检查
python src/verify_embeddings.py        # 校验 114 个 .npy 的形状/NaN/标签对齐
python src/build_app_artifacts.py      # 固化 k-mer 基线模型（app.py 依赖，已随仓库提供）
```

> 数据需先放到 `data/raw/<task>/{train,dev,test}.parquet`（来源见下文），再运行 `data/prepare_data.py`
> 生成 `data/processed/<task>/{train,dev,test}.csv`。`data/sample/` 已附带可直接使用的小样本。

---

## 结果摘要

**test 集指标**（dev 选优；promoter 报正类 F1，splice_site 报 macro-F1）：

| 任务 | 配置 | AUC | F1 | MCC | 相对 k-mer ΔAUC |
|---|---|---|---|---|---|
| 启动子识别（n=5,920） | HyenaDNA-tiny + mean | 0.9479 | 0.8828 | 0.7664 | +0.0030 |
| | DNABERT-2 + mean | 0.9537 | 0.8928 | 0.7838 | +0.0089 |
| | **NT-500M + mean（dev 选中）** | **0.9536** | **0.8873** | **0.7740** | **+0.0087** |
| | k-mer 基线（k=6） | 0.9449 | 0.8788 | 0.7557 | — |
| 剪接位点识别（n=4,562） | HyenaDNA-tiny + mean | 0.6954 | 0.4803 | 0.2561 | −0.0287 |
| | DNABERT-2 + mean | 0.7282 | 0.5010 | 0.2874 | +0.0040 |
| | **NT-500M + mean（dev 选中）** | **0.7579** | **0.5500** | **0.3440** | **+0.0338** |
| | k-mer 基线（k=6） | 0.7242 | 0.5036 | 0.3005 | — |

显著性（最佳冻结配置 vs k-mer k=6，同一 test 集配对检验）：

| 任务 | ΔAUC | 95% CI（bootstrap） | 配对 t 检验（5 种子） | McNemar p |
|---|---|---|---|---|
| 启动子识别 | +0.0087 | [+0.0046, +0.0123] | p = 1.6e-6（t=44.2, df=4） | 0.027 |
| 剪接位点识别 | +0.0338 | [+0.0199, +0.0473] | p = 2.4e-7（t=70.5, df=4） | 0.045 |

- bootstrap 2000 次重采样中 ΔAUC ≤ 0 一次都没有出现，故报告加一校正后的下限 p = 1.0e-3。
- **池化的影响大于模型规模**：三个模型的 max 池化与 [CLS] 池化普遍比 mean 低 0.01–0.42 AUC（见完整表）。
- 完整 18 行结果：`results/main_comparison.csv`；检验细节：`results/significance.json`。

**图表**

| 图 | 说明 |
|---|---|
| [figures/compare.png](figures/compare.png) | 三模型 × 三池化 vs k-mer 基线（test AUC，误差棒 = 5 种子标准差） |
| [figures/ism_heatmap.png](figures/ism_heatmap.png) | 供体位点序列（400 bp）饱和突变热图 + 180–220 放大面板 |
| [figures/ism_heatmap_promoter.png](figures/ism_heatmap_promoter.png) | 启动子序列（含 TATAAA）的 ISM 对照 |
| [figures/ism_heatmap_donor2_control.png](figures/ism_heatmap_donor2_control.png) | 另一条供体序列的稳健性对照 |
| [figures/eda/](figures/eda/) | 序列长度、标签平衡、泄漏检查、GC 含量 |

![模型对比](figures/compare.png)

**突变扫描要点**：主实验序列（test 第 3934 行，接头 `GTAAGT`）最强的 10 个位点有 9 个落在 195–204，
最强为 200G→T（Δ = −0.104）；核心窗 195–204 的平均 max|Δ| 为 0.080，其余 390 位为 0.022。
但换一条接头为 `GTAGGA` 的供体序列后强位点散布全序列——结论只能表述为"强共有序列上成立"，
不能外推为"模型普遍学到 GT-AG"。启动子侧的强位点同样**不落在 TATA 盒**上，与"组成特征（GC）即可达到 AUC 0.945"一致。

---

## 数据集来源与许可

| 项目 | 内容 |
|---|---|
| 基准 | GUE: Genome Understanding Evaluation（DNABERT-2 论文，ICLR 2024） |
| 子集 | `prom_300_all`（人类，300 bp，二分类）与 `splice_reconstructed`（人类，400 bp，三分类） |
| 规模 | promoter 59,195 条（47,356 / 5,919 / 5,920）；splice_site 45,620 条（36,496 / 4,562 / 4,562） |
| 官方归档 | GUE_v2（DNABERT-2 仓库 README 第 6 节给出的 Google Drive 链接） |
| 实际获取 | ModelScope 镜像 `User040218/GUE`（官方归档的第三方再托管，非合成数据） |
| 许可 | 镜像声明 `other`，使用须遵循原始数据提供方条款；代码仓库为 Apache-2.0。本项目**代码**用 MIT，**数据**不适用 MIT |
| 引用 | 使用数据请引用 DNABERT-2（见下方 BibTeX） |

真实性核验：样本总数、序列长度（promoter 全为 300 bp、splice 全为 400 bp）、字符集（仅 ACGT）与
GUE 公开统计一致；标签语义经基序实测确认（label 1 中心为 GT → donor，label 0 中心为 AG → acceptor）。
详见 [notes/数据来源.md](notes/数据来源.md)。

```bibtex
@misc{zhou2023dnabert2,
  title={DNABERT-2: Efficient Foundation Model and Benchmark For Multi-Species Genome},
  author={Zhihan Zhou and Yanrong Ji and Weijian Li and Pratik Dutta and Ramana Davuluri and Han Liu},
  year={2023},
  eprint={2306.15006},
  archivePrefix={arXiv},
  primaryClass={q-bio.GN}
}
```

---

## 项目结构

```
.
├── app.py                        # Gradio 三标签页演示（分类 / 突变扫描 / 关于）
├── requirements.txt
├── LICENSE                       # MIT
├── README.md
├── data/
│   ├── prepare_data.py           # parquet/csv → 统一 csv + 泄漏检查
│   ├── README.md                 # 示例数据说明
│   ├── sample/                   # 随仓库提供的小样本（promoter 200 / splice 300 条 + 5 条示例序列）
│   ├── raw/                      # 原始 parquet（.gitignore 排除，需自行下载）
│   └── processed/                # 统一格式 csv（由 prepare_data.py 生成）
├── src/
│   ├── baseline_kmer.py          # A 组：k-mer + TF-IDF + 逻辑回归
│   ├── extract_embeddings.py     # B 组：三模型冻结表征提取（分块 + 断点续跑）
│   ├── probe_eval.py             # B 组：线性探针 + 显著性检验 + 对比图
│   ├── ism_scan.py               # C 组：饱和突变扫描 + 热图
│   ├── build_app_artifacts.py    # 固化 k-mer 基线，供 app.py 加载
│   ├── fetch_models.py           # 分块下载 HF 权重（断点续传）
│   ├── download_models.py        # 权重下载的早期版本
│   ├── rebuild_meta.py           # 重建 embedding_meta.csv 的计时字段
│   └── verify_embeddings.py      # 114 个 .npy 的正确性自检
├── models/
│   └── probes/                   # 18 个线性探针 + 2 个 k-mer 基线（joblib，随仓库提供）
├── results/
│   ├── main_comparison.csv       # 18 种配置 × dev/test 指标
│   ├── baseline_metrics.csv      # k-mer k=3..6
│   ├── significance.json         # bootstrap / t 检验 / McNemar
│   ├── kmer_reports/             # 每个 (task,k) 的分类报告与 Top-20 k-mer
│   ├── ablation/                 # 去重与二值化消融
│   ├── ism_top_sites*.csv        # ISM 关键位点
│   ├── ism_delta_matrix*.npz     # ISM Δscore 矩阵
│   ├── embedding_meta.csv        # 参数量 / 维度 / 耗时 / 吞吐
│   ├── 阶段4_报告.md
│   └── ERRORS.md                 # 复现时踩过的坑
├── figures/
│   ├── compare.png
│   ├── ism_heatmap*.png
│   └── eda/                      # 01–04 探索性分析图
├── notebooks/01_eda.ipynb
└── notes/                        # 数据来源、模型选择、生物学解读等过程笔记
```

> `models/dnabert2/`、`models/nt500m/`、`models/hyena/` 与 `embeddings/*.npy` 体积达数 GB，
> 已被 `.gitignore` 排除；请用 `src/fetch_models.py` 与 `src/extract_embeddings.py` 重新生成。

---

## 已知限制

1. **CPU 推理慢**：提取 104,815 条序列耗时 HyenaDNA 约 2.7 分钟、DNABERT-2 约 62.6 分钟、NT-500M 约 4 小时 24 分；演示界面的单条 ISM（400 bp）约 40–60 秒。
2. **不支持微调**：所有预训练参数冻结，只训练线性读出。因此结论仅适用于"冻结表征 + 线性探针"，不能说明微调后的上限。
3. **单次划分**：主表基于官方 train/dev/test；稳健性只做了 5 个种子的 90% 训练子集重复，未做交叉验证。
4. **剪接任务偏难**：三分类 macro-F1 仅 0.55，负类占 56%；AUC 与二分类任务不可直接比较。
5. **ISM 的固有噪声**：DNABERT-2 使用 BPE 动态分词，单碱基替换可能改变相邻 token 边界，邻近位置存在连带效应；概率接近 1 时 Δ 会被压缩（可改用 `--score-space logit`）。
6. **数据规模有限**：只覆盖人类两个子集，跨物种泛化未验证。

---

## 许可

- 代码：MIT，见 [LICENSE](LICENSE)。
- 数据：遵循 GUE 原始提供方条款，**不适用** MIT；详见 [data/README.md](data/README.md)。
- 模型权重：DNABERT-2（Apache-2.0）、NT-v2-500M（CC BY-NC-SA 4.0，仅限非商业研究）、HyenaDNA（BSD-3-Clause），请遵循各自模型卡。
