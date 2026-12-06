# 数据说明

本目录只保留**可公开再分发的最小示例**；完整数据需按下文方式自行下载后用 `prepare_data.py` 生成。

## 1. 目录

```
data/
├── README.md                  # 本文件
├── prepare_data.py            # parquet/csv → 统一 csv，并输出体检与泄漏报告
├── make_sample.py             # 由 processed/ 分层随机抽取示例数据，并自检
├── sample/                    # 随仓库提交的示例数据（见下）
│   ├── promoter_sample.csv
│   ├── splice_site_sample.csv
│   └── examples.json
├── raw/                       # 原始 parquet（.gitignore 排除）
└── processed/                 # 统一格式 csv（.gitignore 排除）
```

## 2. 示例数据规模

| 文件 | 条数 | 长度 | 类别分布 | 大小 |
|---|---|---|---|---|
| `sample/promoter_sample.csv` | 200 | 300 bp | 非启动子 100 / 启动子 100 | 60 KB |
| `sample/splice_site_sample.csv` | 300 | 400 bp | 受体 100 / 供体 100 / 非剪接 100 | 119 KB |
| `sample/examples.json` | 5 条 | 300 / 400 bp | 启动子正负例、donor、acceptor、非剪接各 1 条 | 2.8 KB |

- `*_sample.csv` 为两列 `sequence,label`，由 `make_sample.py` 从**官方 test 划分按类别分层随机抽取**
  （`seed=42`，每类 100 条），仅用于跑通流程、界面演示与自检，不用于训练或汇报指标。
- **这是一份可自检的自检子集**：在它上面跑随仓库提交的 k-mer 探针，应得到 promoter AUC ≈ 0.96（完整 test 0.9449）、
  splice macro-F1 ≈ 0.51（完整 test 0.5036），且预测阳性率与真值阳性率都接近 0.5。
  `python data/make_sample.py --verify-only` 会自动核对这三个量，偏离则非零退出。
  > 早期版本的示例数据是"取 test.csv 前若干行"的产物，恰好落在文件头部一段偏难的样本上，
  > 导致同一探针在示例数据上只有 AUC 0.65、阳性率 82.5%，与主结果严重脱节。现改为分层随机抽样并加装自检，
  > 这个偏差不会再被静默带入。
- `examples.json` 是从官方 test 集挑出的 5 条真实序列，供 `app.py` 的"示例序列"按钮直接填入；其中
  promoter 阳性样本为 test 第 501 行（218–223 位为 `TATAAA`），供体样本为 test 第 3934 行（200–205 位为 `GTAAGT`）。
- 完整数据规模：promoter 59,195 条（47,356 / 5,919 / 5,920），splice_site 45,620 条（36,496 / 4,562 / 4,562）。

## 3. 来源

| 项目 | 内容 |
|---|---|
| 基准 | GUE（Genome Understanding Evaluation），出自 DNABERT-2（ICLR 2024） |
| 子集 | `prom_300_all`（人类启动子，300 bp，二分类）、`splice_reconstructed`（人类剪接位点，400 bp，三分类） |
| 官方归档 | GUE_v2，下载链接见 DNABERT-2 仓库 README 第 6 节（Google Drive） |
| 实际获取 | ModelScope 镜像 [`User040218/GUE`](https://www.modelscope.cn/datasets/User040218/GUE)，为官方归档的第三方再托管 |
| 文件格式 | 镜像为 `train/dev/test.parquet`（`sequence: string`, `label: int32`）；官方为 `sequence,label` 两列 csv |

获取与转换：

```bash
# 从 ModelScope 下载（示例，需联网）
#   https://www.modelscope.cn/api/v1/datasets/User040218/GUE/repo?Revision=master&FilePath=prom_300_all/train.parquet
# 放到 data/raw/<task>/{train,dev,test}.parquet 后：
python data/prepare_data.py
```

`prepare_data.py` 会清洗空序列与非 ACGT 字符、统计长度/类别分布、检查 train 与 dev/test 的序列重叠，
并把体检结果写到 `data/processed/_report.json`。**它只报告重叠、不删除**——因为改动官方划分会让主表数字
无法与公开基准直接对照。实测重叠（按完整序列字符串比对）：

| 任务 | train ∩ test | 占 test 独立序列 | train ∩ dev | 跨 split 标签冲突 |
|---|---|---|---|---|
| promoter | 19 条 | 0.32% | 39 条（0.66%） | 15 条 |
| splice_site | 195 条 | 4.29% | 188 条（4.14%） | 1 条 |

splice_site 的这个比例不小，因此在 `src/leakage_ablation.py` 里做了专门量化：保持探针不变、只剔除
test 中"原样出现在 train"的行后重算，结果见 `results/leakage_ablation.csv`——k-mer 的 AUC 掉 0.0066、
NT-500M 掉 0.0041，ΔAUC 由 +0.0338 变为 +0.0363，主结论未受影响。README 的「已知限制」里也列了这一条。

## 4. 许可

- 示例数据是 GUE 官方 test 划分的子集，**沿用原始数据提供方的条款**（镜像声明为 `other`，
  并注明"use of the data follows the terms of the original data providers"），**不适用**本仓库的 MIT 许可。
- 仅可用于非商业研究；再分发前请自行确认上游条款，并引用 DNABERT-2。
- 原始序列涉及人类基因组区域，不含任何可识别个人身份的信息；数据中仅有 ACGT 字符串与数值标签。

## 5. 字段

| 列 | 类型 | 说明 |
|---|---|---|
| `sequence` | string | 大写 DNA 序列，仅含 A/C/G/T |
| `label` | int | promoter：0=非启动子，1=启动子；splice_site：0=受体（AG），1=供体（GT），2=非剪接 |

> splice_site 的标签语义经基序实测确认（label 1 中心 200–201 为 GT，label 0 中心 198–199 为 AG），
> 与"0=非剪接、1=供体、2=受体"的常见猜测不同，解读时务必注意。详见 `notes/数据来源.md`。
