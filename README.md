# DNA 基础模型冻结表征 · GUE 启动子与剪接位点识别

> 在 GUE（Genome Understanding Evaluation）基准上，用**冻结的 DNA 基础模型表征 + 线性探针**做基因组序列分类，并与 k-mer 词频基线对比；附带饱和突变扫描解释与 Gradio 演示界面。

![python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![tests](https://github.com/EG126/dna-foundation-model-gue/actions/workflows/tests.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-green)
![device](https://img.shields.io/badge/device-CPU-lightgrey)
![repo](https://img.shields.io/badge/GitHub-EG126%2Fdna--foundation--model--gue-181717)

在线演示：<https://modelscope.cn/studios/egxixi/dna-foundation-model-gue> （魔搭创空间，免费 CPU 实例；首次点击要载入 DNABERT-2，约 15 s）

---

## 研究背景

DNA 基础模型（DNABERT-2、Nucleotide Transformer、HyenaDNA 等）在预训练阶段见过大量跨物种基因组序列，理论上其隐层表征已经编码了启动子、剪接位点这类调控元件的信息。本项目不改动任何预训练参数，只在冻结表征上训练一个线性分类器（linear probe），检验"不微调能用多好"。同时以 k-mer 词频 + TF-IDF + 逻辑回归作为强基线，避免把"表征有用"与"模型容量大"混为一谈。所有实验在**纯 CPU** 笔记本上完成，可完整复现。

---

## 功能

- **三模型对比**：HyenaDNA-tiny（0.44 M）、DNABERT-2-117M、NT-v2-500M，统一走"末层隐状态 → mean/max/[CLS] 池化 → 标准化 → 逻辑回归"。
- **两种任务**：启动子二分类（promoter，300 bp）与剪接位点三分类（splice_site，400 bp，0=受体 / 1=供体 / 2=非剪接）。
- **严格基线**：k-mer（k=3~6）+ TF-IDF + 逻辑回归，指标口径与探针完全一致（同一个 `compute_metrics`，
  多类归约也统一为 OvR）；附数据泄漏检查、去重消融、
  二值化消融，以及跨集重复序列对指标的影响量化（`src/leakage_ablation.py`）。
- **统计检验**：5 种子配对 t 检验 + test 集 2000 次配对 bootstrap + McNemar 精确检验，p 值全部由运行产生。
- **可解释性**：DNABERT-2 探针的逐位饱和突变扫描（ISM），输出 L×4 Δscore 矩阵与热图。
- **集成对照**：探针 + k-mer 的概率平均，权重在 dev 上选；量化"表征互补性"与"模型选择"孰轻孰重。
- **可自检**：34 个单元测试覆盖池化/指标/统计/输入校验/界面文案中最容易静默出错的环节，GitHub Actions 在 3.11 与 3.13 上跑；
  `scripts/quickstart.py` 让全新 clone 在几秒内产出可核对数字。
- **交互演示**：`app.py` 提供三个标签页（序列分类 / 突变扫描 / 关于），启动时不训练、不联网（权重已在本地时）。

---

## 环境与安装

- **Python ≥ 3.11**（CI 在 3.11 与 3.13 上都跑过测试；实测环境为 3.13.14，Windows 11，CPU only，无 CUDA）
- 内存建议 ≥ 16 GB（NT-500M 为 4.93 亿参数，是三者中最重的；实验机器为 16 GB / 12 逻辑核）

```bash
git clone https://github.com/EG126/dna-foundation-model-gue.git
cd dna-foundation-model-gue

# 日常使用：宽松约束，跟随本机 Python 版本
pip install -r requirements.txt

# 要逐位复现 results/ 下的数字：精确锁版本（实测环境）
pip install -r requirements.lock.txt
```

> **两份依赖文件的分工**：`requirements.txt` 只写区间（如 `torch>=2.4,<3`），在任何 Python ≥ 3.11
> 上都能装；`requirements.lock.txt` 是跑出全部结果的精确版本（`torch==2.7.1+cpu` 等），
> 用于复现对齐。CPU 版 torch 已通过 `--extra-index-url` 指向 PyTorch 官方源，
> 避免从 PyPI 拉取约 2.5 GB 的 CUDA 依赖。

**不需要下载任何数据就能自检**（全新 clone 约 2 秒；若本地已有 `embeddings/`，末尾会顺带跑一次集成预演，
约 25 秒，只用随仓库提交的示例数据与探针）：

```bash
python scripts/quickstart.py
```

它会盘点资产、校验示例数据、用自带 k-mer 探针复算指标，并在本地已有 `embeddings/` 时
顺带复算一次集成收益 —— 全新 clone 也能立刻看到数字，而不是只能读 README。

演示界面启动：

```bash
python app.py            # 打开 http://127.0.0.1:7860
```

首次预测时才会载入 DNABERT-2（约 468 MB）。若 `models/dnabert2/` 不存在，会自动下载——
默认走 `HF_ENDPOINT=https://hf-mirror.com` 镜像（国内直连 huggingface.co 会超时）；
想用官方源就在启动前 `export HF_ENDPOINT=https://huggingface.co`。完全离线请先执行下文的权重下载命令。

> **不要为了绕开「缺 triton」而去装 triton。** 从 hub 加载时 transformers 会先静态检查远端建模文件，
> `flash_attn_triton.py` 顶层就 `import triton`，因此会报 `requires ... triton`。但 triton 一旦装上，
> `bert_layers.py:161` 的判据 `if self.p_dropout or flash_attn_qkvpacked_func is None` 两条同时不成立
> （`config.json` 里 `attention_probs_dropout_prob = 0.0`），它会改去调用 Triton kernel——CPU 没有
> CUDA 后端，必失败。正确做法是把权重放到 `models/dnabert2/` 走离线分支：
> 那时 `flash_attn_triton.py` 的导入失败被 `try` 捕获成 `None`，自动走 PyTorch attention，
> 也就是拟合探针时的同一条路径。

---

## 一键运行命令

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

# 5) 集成：探针 + k-mer 概率平均（dev 选权重，约 20 秒）
python src/ensemble_eval.py

# 6) 层深消融：13 个位置 × 2 任务（提取约 70 分钟 + 训练 26 个探针约 3 分钟）
python src/layer_sweep.py --extract && python src/layer_sweep.py

# 7) 上下文长度消融：50/100/200/300(400) bp × 2 任务（提取约 95 分钟 + 评估 1 分钟）
python src/length_sweep.py --extract && python src/length_sweep.py
```

辅助命令：

```bash
python data/prepare_data.py            # parquet → 统一 csv，并做泄漏检查
python data/make_sample.py             # 重新生成 data/sample/ 并自检（AUC / 阳性率是否偏离）
python src/leakage_ablation.py         # 量化 train/test 重复序列对指标的影响
python scripts/quickstart.py           # 不下载数据的秒级自检
pytest tests/ -q                        # 34 个单元测试（约 20 秒）
python src/verify_embeddings.py        # 校验 114 个 .npy 的形状/NaN/标签对齐
python src/build_app_artifacts.py      # 固化 k-mer 基线模型（app.py 依赖，已随仓库提供）
```

> 数据需先放到 `data/raw/<task>/{train,dev,test}.parquet`（来源见下文），再运行 `data/prepare_data.py`
> 生成 `data/processed/<task>/{train,dev,test}.csv`。
>
> `data/sample/` 是随仓库提交的**分层随机抽样**子集（固定 `seed=42`，可由 `python data/make_sample.py` 重新生成），
> 用途是开箱自检：在它上面跑 k-mer 基线应得到 promoter AUC ≈ 0.96、splice macro-F1 ≈ 0.52，
> 与完整 test 集（0.9449 / 0.4986）同量级。`make_sample.py --verify-only` 会自动核对这两个量并在偏离时非零退出
> —— 防止示例数据再次因为抽样偏差而与主结果脱节。

---

## 结果摘要

**test 集指标**（dev 选优；promoter 报正类 F1，splice_site 报 macro-F1）：

| 任务 | 配置 | AUC | F1 | MCC | 相对 k-mer ΔAUC |
|---|---|---|---|---|---|
| 启动子识别（n=5,920） | HyenaDNA-tiny + mean | 0.9479 | 0.8828 | 0.7664 | +0.0030 |
| | DNABERT-2 + mean | 0.9537 | 0.8928 | 0.7838 | +0.0089 |
| | **NT-500M + mean（dev 选中）** | **0.9536** | **0.8873** | **0.7740** | **+0.0087** |
| | k-mer 基线（k=6） | 0.9449 | 0.8788 | 0.7557 | — |
| 剪接位点识别（n=4,562） | HyenaDNA-tiny + mean | 0.6954 | 0.4803 | 0.2561 | −0.0354 |
| | DNABERT-2 + mean | 0.7282 | 0.5010 | 0.2874 | −0.0027 |
| | **NT-500M + mean（dev 选中）** | **0.7579** | **0.5500** | **0.3440** | **+0.0271** |
| | k-mer 基线（k=6） | 0.7308 | 0.4986 | 0.2944 | — |

> 上表只列 mean 池化。3 模型 × 3 池化的完整 9 格在 `results/main_comparison.csv`：**promoter 有 6/9、
> splice 有 7/9 个冻结配置低于同任务 k-mer 基线**（最低是 hyena/[CLS]，promoter 0.5266）。表中 −0.0354、
> −0.0027 就是 splice 的那两格——优势依赖 mean 池化 + dev 选优，不是"冻结表征普遍更好"。

**怎么读这些数字**：增益在统计上稳定，在实用上有限。500M 参数的 NT-500M 只比 4096 维的 k-mer 逻辑回归高
0.87 个千分点 AUC（promoter）、2.7 个千分点（splice），而 splice 的 macro-F1 仅 0.55、MCC 0.34 ——
这部分任务本身就没被解好。更准确的说法是：**dev 选中的配置优于此基线，但优势依赖 mean 池化 + 选优**——
9 个冻结配置里 promoter 有 6 个、splice 有 7 个低于基线（splice 上 DNABERT-2/mean 就是 −0.0027）。
本项目的结论应读作"不微调能用多好"，而不是"冻结表征赢了"。

显著性（最佳冻结配置 vs k-mer k=6，同一 test 集配对检验）：

| 任务 | ΔAUC | 95% CI（bootstrap） | 配对 t 检验（5 种子） | McNemar p |
|---|---|---|---|---|
| 启动子识别 | +0.0087 | [+0.0046, +0.0123] | p = 1.6e-6（t=44.2, df=4） | 0.027 |
| 剪接位点识别 | +0.0271 | [+0.0140, +0.0404] | p = 8.2e-7（t=52.0, df=4） | 0.092 |

- bootstrap 2000 次重采样中 ΔAUC ≤ 0 一次都没有出现，故报告加一校正后的下限 p = 1.0e-3。
- **两个 p 值差一个量级以上，因为它们问的不是同一件事**：bootstrap 检验 ΔAUC 的排序优势（AUC 只看相对次序），
  McNemar 检验固定阈值下的判定差异（对阈值敏感、功效低），所以后者更大。并列展示时不应读成"同一结论的两种强度"。
- **McNemar 这一列现在两个任务都不显著**：promoter p=0.027（按 2 次检验 Bonferroni 校正的阈值 0.025 也不过），
  splice p=0.092（未校正即不显著）。主结论由 ΔAUC 的 bootstrap CI 支撑，不依赖 McNemar；
  "固定阈值下两模型的判定差异显著"这句话在本数据上不成立。
- **5 种子配对 t 检验只衡量训练子集敏感性**：5 个种子共用同一个 test 集，跨种子方差里不含评估集抽样方差，
  dz ≈ 19.8 / 23.3 属伪重复，p 值**不可外推**为"换一批新样本仍会重现"。可信区间请以 bootstrap CI 为准
  （promoter [+0.0046, +0.0123]、splice [+0.0140, +0.0404]）。
- **跨集重复序列的影响已单独量化**：官方划分里 splice_site 有 4.34% 的 test 序列原样出现在 train
  （promoter 0.32%；198 条覆盖 195 个独立序列）。剔除这些行后重算，k-mer 的 AUC 掉 0.0055、NT-500M 掉 0.0041，
  **ΔAUC 由 +0.0271 变为 +0.0285**——重复序列对基线的加成更大，因此不影响"冻结表征略优"的结论。
  见 `results/leakage_ablation.csv` 与「已知限制」第 1 条。
  但**用来选优的 dev 集本身也不干净**：splice 的 dev 有 191 条（4.19%）与 train 完全相同、promoter 39 条（0.66%），
  与 test 侧同量级。9 个「模型 × 池化」配置、集成权重、层深与 k 全部在 dev 上选，所以"只在 dev 上选、
  因此没有泄漏"这条防线不成立；test 侧的绝对数字不受影响，受影响的是选优步骤本身（见「已知限制」第 1 条）。
- **池化的影响大于模型规模**：12 个「模型 × 池化」组合里有 11 个低于同模型的 mean，最低 −0.421 AUC
  （hyena / promoter / [CLS]）；唯一例外是 dnabert2 / splice / [CLS]，比 mean 高 0.009（见完整表）。
- 完整结果：`results/main_comparison.csv`（18 行冻结配置 + 8 行 k-mer 基线，共 26 行）；检验细节：`results/significance.json`。

**集成：把两个模型平均起来**（`src/ensemble_eval.py`）

`pred_agreement_pct` 显示剪接任务上两个模型的预测只有 **52.0% 一致**（这是**标签一致率**，不是错误
重叠率；三分类下它比"两边都猜负类"的 56% 还低，说明两个模型都在偏离多数类，只凭这个数不能推出
"错得不重叠"）。把概率按 `w·探针 + (1−w)·k-mer` 平均，**w 只在 dev 上选，test 只用来报数**：

| 任务 | 冻结模型 | w* | test AUC（k-mer / 单模型 / 集成） | 相对最佳单模型 |
|---|---|---|---|---|
| 启动子识别 | NT-500M | 0.55 | 0.9449 / 0.9536 / **0.9574** | +0.0038 |
| 启动子识别 | DNABERT-2 | 0.60 | 0.9449 / 0.9537 / **0.9572** | +0.0035 |
| 剪接位点识别 | NT-500M | 0.50 | 0.7308 / 0.7579 / **0.7916** | **+0.0337** |
| 剪接位点识别 | DNABERT-2 | 0.50 | 0.7308 / 0.7282 / **0.7632** | +0.0324 |

- dev 与 test 的增益**同向、同量级**（splice：dev 0.7482 → 0.7766，test 0.7579 → 0.7916），
  说明这不是在 test 上挑权重挑出来的。
- 值得注意的比例：剪接任务上"换模型"（k-mer → NT-500M）换来 +0.0271 AUC，
  而"把两者平均"换来 +0.0337 —— **两个表征的互补性比换模型本身更有价值**。
- 边界：集成需要两份前向/特征，演示界面并未实现（只用 DNABERT-2），此处仅作离线分析。

**层深消融：取哪一层比换哪个模型更重要**（`src/layer_sweep.py`）

主表只用了末层，这是个没被检验过的默认假设。这里用 forward hook 取出全部 12 层（+ 输入嵌入层），
池化方式、正则强度、训练集与主表**逐位相同**，唯一变量是"读第几层"：

| 任务 | 输入嵌入（L0） | 末层（L12，主表口径） | 最佳层 | 最佳层 AUC | 增益 |
|---|---|---|---|---|---|
| 启动子识别 | 0.9186 | 0.9537 | **L6** | **0.9681** | +0.0144 |
| 剪接位点识别 | 0.6536 | 0.7282 | **L5** | **0.8190** | **+0.0908** |

剪接任务上 macro-F1 从 0.5010 → **0.6340**、MCC 0.2874 → **0.4663**。

- **自检**：L12 必须复现主表锚点，实测差 4.6e-08（promoter）/ 1.3e-07（splice），
  说明层提取与还原（unpad → 按 mask 重排）这条链路没有引入偏差。
- **dev 选层与 test 最优层一致**（promoter 都是 L6，splice 都是 L5），所以这不是在 test 上挑层挑出来的。
- **量级对比很说明问题**：剪接上"换模型"（k-mer → NT-500M）值 +0.0271 AUC，
  "改读第 5 层"值 **+0.0908**——是前者的 3.4 倍。也就是说，冻结表征怎么用（层、池化）
  **比用哪个模型影响大一个量级**，这与主表"同一模型内换池化会差 0.01–0.42 AUC"的结论同向。
- 另两个诚实的细节：启动子任务从 L0 的 0.9186 到最佳 0.9681 只涨 0.05，**12 层 Transformer 对这个任务贡献有限**；
  剪接任务则从 0.6536 涨到 0.8190，信号主要在中层被构造出来，随后在 L6 之后开始回落。
- 最佳层（L5）的 0.8190 也高于前述集成最好的 0.7916——**"选层"这一步的收益，比"把两个模型平均"更大**。
- 边界：只做了 DNABERT-2（换模型需各重提 13 层表征，NT-500M 单次全量就是 4 小时 24 分）。
  因此"中层优于末层"目前只在这一个模型、这两个任务上成立，**不外推为所有 DNA 基础模型的通则**；
  不过它与 NLP 探针文献里"中间层更可用"的常见观察方向一致。

**上下文长度消融：长上下文对"弥散信号"有用，对"定位信号"反而稀释**（`src/length_sweep.py`）

长上下文是 DNA 基础模型最大的卖点，但主表只用了固定 300 / 400 bp，这一点从未被检验。
做法：把每条序列从中心裁到不同窗口，**各窗口共用同一批 12,000 条训练行号**，
探针与 k-mer 基线都在同一子集、同一窗口上重训，唯一变量就是窗口长度。

| 任务 | 读出 | 50 bp | 100 bp | 200 bp | 300 / 400 bp（全长） | 变化 |
|---|---|---|---|---|---|---|
| 启动子识别 | DNABERT-2 探针 | 0.7790 | 0.8622 | 0.9328 | **0.9443** | **+0.1653** |
| | k-mer 基线 | 0.8006 | 0.8647 | 0.9246 | 0.9387 | +0.1381 |
| 剪接位点识别 | DNABERT-2 探针 | 0.7595 | **0.7650** | 0.7303 | 0.7021 | **−0.0574** |
| | k-mer 基线 | 0.7126 | 0.7064 | 0.7006 | 0.7040 | −0.0086 |

- **启动子单调上升**：50 → 300 bp 涨 0.165 AUC。这与 ISM 的结论咬合——启动子的强位点不落在 TATA 盒上，
  判别靠的是弥散的 GC / GC 盒组成，信息本来就摊在几百 bp 里，窗口越长看到得越多。
- **剪接反而下降**：峰值在 100 bp（0.7650），到 400 bp 掉到 0.7021。原因不是"长上下文没用"，
  而是**均值池化把中心局部信号稀释了**：剪接位点在窗口正中，50 bp 时几乎所有 token 都在描述这个位点，
  400 bp 时它只占约 1/8 的权重。k-mer 同向、但幅度更小地下降（0.713 → 0.704），
  说明这是"窗口变长 → 背景占比升高"的共性效应，不是探针独有的缺陷。
- 所以只能写成：**在"均值池化 + 线性探针"这套读出下，长上下文对定位型信号没有收益**。
  要真正吃到长上下文红利，需要能保留局部性的读出（attention 池化、可学习加权，或直接微调）。
  这是个否定结论，但它是本项目里唯一直接检验"长上下文"的实验——不检验就只能默认它成立。
- 另一条正面信号：探针相对 k-mer 的优势随窗口变短而变大（剪接 100 bp：+0.0586；400 bp：−0.0018，
  此时探针已略低于基线），与「表征互补性」的方向一致：窗口短、信息局部时，预训练表征更占优。
- **口径警告**：本节训练集固定为 12,000 条（主表用全量），因此绝对值**不可与主表直接比较**——
  启动子全长 0.9443（主表 0.9537）、剪接全长 0.7021（主表 0.7282），差额来自训练样本量而非管道差异。
  锚点已核对：本节 promoter w300 的 test 表征与主表 `dnabert2_mean_promoter_test.npy` **逐位相等（差 0.0）**，
  splice w400 差 2.4e-07（float32 舍入），证明两条提取路径完全同源。

**图表**

| 图 | 说明 |
|---|---|
| [figures/compare.png](figures/compare.png) | 三模型 × 三池化 vs k-mer 基线（test AUC，误差棒 = 5 种子标准差） |
| [figures/ensemble_curve.png](figures/ensemble_curve.png) | 集成权重扫描：AUC 随 w 变化（实线 dev / 虚线 test） |
| [figures/layer_sweep.png](figures/layer_sweep.png) | 层深消融：读第几层对 AUC 的影响（实线 dev / 虚线 test，红圈为最佳层） |
| [figures/length_sweep.png](figures/length_sweep.png) | 上下文长度消融：窗口 50→全长，探针 vs k-mer（双 x 轴：bp 与 BPE token 中位） |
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
| 许可 | 镜像声明 `other`，使用须遵循原始数据提供方条款。上游 DNABERT-2 仓库为 Apache-2.0；本项目**代码**用 MIT（见 `LICENSE`），**数据**不适用 MIT |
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
├── ms_deploy.json                # 魔搭创空间运行配置（sdk_type / sdk_version / base_image / 资源档）
├── requirements.txt              # 宽松区间，跟随本机 Python；同时是创空间的依赖清单
├── requirements.lock.txt         # 精确锁版本（复现论文数字用）
├── LICENSE                       # MIT
├── README.md
├── .github/workflows/tests.yml   # CI：3.11 / 3.13 × pytest + 示例数据自检
├── tests/                        # 34 个单元测试（池化 / 指标 / 统计 / 输入校验 / 界面文案）
│   ├── conftest.py
│   ├── test_pool_all.py
│   ├── test_metrics.py
│   ├── test_app_input.py
│   └── test_app_hint.py
├── scripts/
│   ├── quickstart.py             # 不下载数据的秒级自检
│   └── make_studio_package.py    # 抽出可上传到创空间的最小目录 → dist/studio/
├── data/
│   ├── prepare_data.py           # parquet/csv → 统一 csv + 泄漏检查
│   ├── make_sample.py            # 生成 data/sample/ 的分层随机抽样 + 自检（AUC/阳性率）
│   ├── README.md                 # 示例数据说明
│   ├── sample/                   # 随仓库提供的自检子集（promoter 200 / splice 300 条 + 5 条示例序列）
│   ├── raw/                      # 原始 parquet（.gitignore 排除，需自行下载）
│   └── processed/                # 统一格式 csv（由 prepare_data.py 生成）
├── src/
│   ├── baseline_kmer.py          # k-mer + TF-IDF + 逻辑回归基线
│   ├── extract_embeddings.py     # 三模型冻结表征提取（分块 + 断点续跑）
│   ├── probe_eval.py             # 线性探针 + 显著性检验 + 对比图
│   ├── ensemble_eval.py          # 探针 + k-mer 概率平均集成（dev 选权重）
│   ├── layer_sweep.py            # 层深消融：13 个位置 × 2 任务的探针（含锚点自检）
│   ├── length_sweep.py           # 上下文长度消融：多窗口 × 探针 / k-mer 对照
│   ├── ism_scan.py               # 饱和突变扫描 + 热图
│   ├── leakage_ablation.py       # 跨集重复序列对指标的影响量化
│   ├── build_app_artifacts.py    # 固化 k-mer 基线，供 app.py 加载
│   ├── fetch_models.py           # 分块下载 HF 权重（断点续传）
│   ├── rebuild_meta.py           # 重建 embedding_meta.csv 的计时字段
│   └── verify_embeddings.py      # 114 个 .npy 的正确性自检
├── models/
│   └── probes/                   # 18 个线性探针 + 2 个 k-mer 基线（joblib，随仓库提供）
├── results/
│   ├── main_comparison.csv       # 18 种配置 × dev/test 指标
│   ├── baseline_metrics.csv      # k-mer k=3..6
│   ├── significance.json         # bootstrap / t 检验 / McNemar
│   ├── ensemble_metrics.csv      # 集成：dev 选权重 + test 指标
│   ├── layer_sweep.csv           # 层深消融：13 个位置 × 2 任务
│   ├── length_sweep.csv          # 上下文长度消融：窗口长度 × 探针 / k-mer
│   ├── kmer_reports/             # 每个 (task,k) 的分类报告与 Top-20 k-mer
│   ├── ablation/                 # 去重与二值化消融
│   ├── leakage_ablation.csv      # 剔除 train/test 重复后的指标对比
│   ├── ism_top_sites*.csv        # ISM 关键位点
│   ├── ism_delta_matrix*.npz     # ISM Δscore 矩阵
│   ├── embedding_meta.csv        # 参数量 / 维度 / 耗时 / 吞吐
│   ├── 表征提取报告.md            # 提表征的产出清单与耗时记录
│   └── ERRORS.md                 # 复现时踩过的坑
├── figures/
│   ├── compare.png
│   ├── ensemble_curve.png        # 集成权重扫描曲线
│   ├── layer_sweep.png           # 层深消融曲线
│   ├── length_sweep.png          # 上下文长度消融曲线（双 x 轴：bp 与 BPE token 中位）
│   ├── ism_heatmap*.png
│   └── eda/                      # 01–04 探索性分析图
├── notebooks/01_eda.ipynb
└── notes/                        # 数据来源、模型选择、生物学解读等过程笔记
```

> `models/dnabert2/`、`models/nt500m/`、`models/hyena/` 与 `embeddings/*.npy` 体积达数 GB，
> 已被 `.gitignore` 排除；请用 `src/fetch_models.py` 与 `src/extract_embeddings.py` 重新生成。

---

## 部署（魔搭创空间 / ModelScope Studio）

已部署实例：<https://modelscope.cn/studios/egxixi/dna-foundation-model-gue>
（`egxixi` 名下，免费档 `platform/2v-cpu-16g-mem`；权重打进空间，首次点击不联网下载）

**仓库根目录就是创空间仓库**，不另做部署副本：`app.py` 是入口、`requirements.txt` 由平台安装、
`ms_deploy.json` 声明运行配置。魔搭的 Gradio 类型硬性要求入口在根目录，子目录不会被识别，
所以这里不再保留第二份 `space/`（两份 `app.py` 只会漂）。

```json
{
  "$schema": "https://modelscope.cn/api/v1/studios/deploy_schema.json",
  "sdk_type": "gradio",
  "sdk_version": "5.49.1",
  "base_image": "ubuntu22.04-py311-torch2.9.1-modelscope1.35.0",
  "resource_configuration": "platform/2v-cpu-16g-mem"
}
```

三个数都不是随手写的：

- `sdk_version` 与 `requirements.txt` 里的 `gradio==5.49.1` 同一个值（界面的 CSS 按 5.49 的 DOM 写，
  两者漂了会掉样式）；CI 里有断言守着，改一处忘了另一处会红。
- `base_image` 里带 `py311` 和 `torch2.9.1`：`torch>=2.4` 因此直接满足，构建时不会从 PyPI 拉 CUDA 版
  （那一步约 2.5 GB，占满免费实例的构建窗口）。
- `platform/2v-cpu-16g-mem` 是**对所有用户免费**的那档（2 vCPU / 16 GB）。本模型 117M 参数，
  单条 400 bp 前向约 0.1 s，CPU 够用；不需要 xGPU。

创空间的两种创建方式，本仓库都能用：

**A. 上传文件夹**（页面上的「创建创空间 → 空间文件」拖拽框）

魔搭会把整个目录传上去，而仓库根目录里躺着 `.git/`、`embeddings/`（数 GB）
——这些都被 `.gitignore` 排除、线上本来也读不到，直接拖根目录纯属浪费上传时间。
所以先抽一个最小目录：

```bash
python scripts/make_studio_package.py --with-weights   # → dist/studio/，19 个文件，约 447 MB
```

**建议带 `--with-weights`**：把 `models/dnabert2/` 一起放进包里，`app.py` 见到
`models/dnabert2/config.json` 就设 `HF_HUB_OFFLINE=1` 并直接读本地路径，首次点击**不再下载**
468 MB，也不再依赖 hf-mirror 在容器内是否可达。代价是上传体积从 370 KB 涨到 447 MB（一次性）。

不加这个开关则只打 10 个文件、370 KB，线上首次点击会下载权重，且**容器重启会重下**。

脚本其余部分只取 `app.py` 运行时会打开的东西（`requirements.txt` / `ms_deploy.json` / `README.md` /
`LICENSE` / `data/sample/examples.json` / `models/probes/` 里被 `TASK_META` 引用的 4 个探针），
清单里的探针名是从 `app.py` 源码扫出来的，将来加任务不会漏；权重那份会校验
`config.json` / `bert_layers.py` / tokenizer / `pytorch_model.bin`（或 `model.safetensors`）是否齐备。
然后把 `dist/studio` 整个文件夹拖进虚线框，**部署设置照 `ms_deploy.json` 填**。

> 上传完先在文件页看一眼：根目录应当直接是 `app.py`，而不是 `studio/app.py`。
> 如果是后者，把内层文件拖出来重传——魔搭只在根目录找入口。

**B. Git 同步**（创空间创建时选 GitHub）

同步 `EG126/dna-foundation-model-gue` 的 `main` 即可，之后推送就会触发重建，不用再上传。
代价是整个仓库（4.3 MB，不含被忽略的权重与嵌入）都会被拉过去。

启动后首次点「运行判读」的耗时取决于有没有带权重：包内带 `models/dnabert2/` 时命中上表第 1 档，
只花载入时间（本机实测 15.9 s 首次、之后常驻内存，单条前向 0.8 s）；不带则要下 468 MB，
**容器重启会重下**。

权重来源按优先级三档，都在 `app.py` 的 `resolve_backbone_src()` 里：

| 优先级 | 条件 | 行为 |
|---|---|---|
| 1 | `models/dnabert2/config.json` 存在 | 直接读本地，全程离线（`HF_HUB_OFFLINE=1`） |
| 2 | 环境变量 `DNABERT2_MODELSCOPE_ID=<owner>/<model>` | `modelscope.snapshot_download` 拉到 `.app_cache/`（基础镜像自带 modelscope SDK，不加依赖） |
| 3 | 以上都不满足 | 走 `HF_ENDPOINT`，默认 `https://hf-mirror.com` |

第 2 档是兜底：如果 hf-mirror 哪天不通，把权重传成一个自己的魔搭模型库，在创空间的环境变量里填上 id 即可，
不用改代码、不用重新打包。这个变量也可以直接写进 `ms_deploy.json` 的 `environment_variables` 字段。

构建期的排查口子：若 build 日志卡在 `download.pytorch.org`（该索引在国内偶发慢），
而基础镜像本来就带 torch，把 `requirements.txt` 顶部那行 `--extra-index-url` 拿掉不影响结果；
卡在 `pypi.org` 同理，给创空间配 `PIP_INDEX_URL` 指向国内镜像即可。

> 已知未验证：`hf-mirror` 首次下载那条路（本地验证是把权重放好后跑的，包结构本身确认可用：
> 示例序列 promoter#501 上 k-mer 给出 0.8727、DNABERT-2 给出 0.7263）。这是**单条序列的预测概率**，
> 不是任务指标，两个数不能横向比大小（同一条序列上模型意见不一致，正是下面 ISM 分析的对象）。
> 第 1 档（离线）已实测：`HF_HUB_OFFLINE=1`、来源为本地路径、`p_dropout` 被强制为非零 →
> 走 PyTorch attention（日志里那句 `Unable to import Triton; defaulting ... to pytorch` 就是这个状态）。
> 这也是依赖里**故意不装 triton** 的原因：装上会切到 Triton kernel，CPU 上无后端。

---

## 测试与持续集成

```bash
pytest tests/ -q        # 34 passed，约 20 秒（首跑含编译约 50 秒），纯 CPU，不需要任何模型权重
```

测试只覆盖"错了不会抛异常、只会让数字悄悄偏掉"的地方：

| 测试文件 | 盯住的不变量 |
|---|---|
| `tests/test_pool_all.py` | 均值/最大池化必须忽略 pad（pad 位填 ±1e6 也不得进入结果）；分母是**有效长度**而非全长；`[CLS]` 取位置 0；全 pad 行不产生 NaN |
| `tests/test_metrics.py` | 正类列按**类别值**定位而非硬编码列号；多分类 AUC 是 OvR 宏平均而非 micro；McNemar 在交换 A/B 后 p 值不变；bootstrap 的加一校正下限、方向与可复现性 |
| `tests/test_app_input.py` | 输入校验必须**拒绝**而非静默修补：N/R/Y 等歧义码、<20 bp、>2000 bp 一律报错并指出问题 |

覆盖有效性做过**变异检验**：分别把 `mean` 改成忽略 mask、`max` 去掉 pad 屏蔽、`cls` 改取末位，
三次破坏都被对应测试捕获（3 failed），还原后恢复 34 passed。

CI（`.github/workflows/tests.yml`）在 Python 3.11 / 3.13 上跑 `pytest`，并额外执行
`python data/make_sample.py --verify-only`——这一条是结构性的：若有人重新生成示例数据时又引入
抽样偏差，CI 会直接变红。

另有一个 `studio-check` job，用**部署视角**验一遍：根目录的 `app.py` / `requirements.txt` /
`ms_deploy.json` / 4 个探针是否齐备，`ms_deploy.json` 的 `gradio` pin 是否与 `requirements.txt` 一致，
以及在没有权重的情况下 `python app.py` 能否真的起来（轮询首页 HTTP 200）。
它挡的是"本地跑得通、搬上创空间 404"这类问题——比如有人把入口挪进子目录，或者只在一个地方改了 gradio 版本。

---

## 已知限制

1. **官方划分内存在跨集重复序列**：`splice_reconstructed` 的 test 中有 **198 条（4.34%）与原样出现在 train 的序列完全相同**，
   promoter 有 19 条（0.32%）。**dev 侧同样是脏的**：splice 191 条（4.19%）、promoter 39 条（0.66%）与 train 重复
   （`prepare_data.py` 的泄漏检查两侧都打印，但它按**独立序列**计：splice dev 是 188 条（4.14%）。本节与上文
   的 198/4.34%、19/0.32% 都是**行数**口径，两种口径别混读。）由于 9 个配置、集成权重、层深与 k 都在 dev 上选，
   选优这一步处在与 test 同量级的污染下；本仓库没有对 dev 侧做去重重训，这一项的量化留给后续工作。剔除这些行后在干净子集上重算（`src/leakage_ablation.py` → `results/leakage_ablation.csv`）：
   k-mer k=6 的 AUC 掉 0.0055、NT-500M 掉 0.0041，**ΔAUC 由 +0.0271 变为 +0.0285**，主结论不受影响；
   promoter 侧变动 < 0.0005。注意这是**部分校正**——探针仍在含重复序列的 train 上训练，近邻序列的传导未处理。
   本仓库不修改官方划分，以保证数字可与公开基准直接对照。
   注意 `results/ablation/dedup_metrics.csv` 是**另一件事**：它删的是**训练侧**与 test 重复的行
   （test 不动，splice k=6 AUC 0.7308 → 0.7231）；上面这段删的是**测试侧**重复行（0.7308 → 0.7254）。
   两者不是同一张表的两个版本，别混读。
2. **CPU 推理慢**：提取 104,815 条序列耗时 HyenaDNA 约 2.7 分钟、DNABERT-2 约 62.6 分钟、NT-500M 约 4 小时 24 分；演示界面的单条 ISM（400 bp）约 40–60 秒。
3. **不支持微调**：所有预训练参数冻结，只训练线性读出。因此结论仅适用于"冻结表征 + 线性探针"，不能说明微调后的上限。
4. **单次划分 + 伪重复**：主表基于官方 train/dev/test 单次划分；稳健性只做了 5 个种子的 90% 训练子集重复，
   **这 5 次共用同一个 test 集，方差只反映训练子集的敏感性，不含评估集抽样方差**，未做交叉验证。
   因此跨种子 t 检验的 p 值不可外推，区间结论以 bootstrap CI 为准。
5. **剪接任务偏难**：三分类 macro-F1 仅 0.55，负类占 56%；AUC 与二分类任务不可直接比较。
6. **ISM 的固有噪声**：DNABERT-2 使用 BPE 动态分词，单碱基替换可能改变相邻 token 边界，邻近位置存在连带效应；概率接近 1 时 Δ 会被压缩（可改用 `--score-space logit`）。
7. **数据规模有限**：只覆盖人类两个子集，跨物种泛化未验证。

---

## 许可

- 代码：MIT，见 [LICENSE](LICENSE)。
- 数据：遵循 GUE 原始提供方条款，**不适用** MIT；详见 [data/README.md](data/README.md)。
- 模型权重：DNABERT-2（Apache-2.0）、NT-v2-500M（CC BY-NC-SA 4.0，仅限非商业研究）、HyenaDNA（BSD-3-Clause），请遵循各自模型卡。
