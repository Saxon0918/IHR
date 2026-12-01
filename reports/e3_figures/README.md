# E3 实际图表与校准群体

这些图只读取已完成的 `runs/e3/bf3220a90ca518b6/a7ce9c84cdb5`，不运行额外推断、不重选阈值。源运行覆盖 n=50/100、sigma_u=0/1.5、positive/pure-dyad 各 10 个独立网络，共 80 个。代码 hash 为 `a7ce9c84cdb5b00a1f7a47b495b2812c95bc73bdf37fe55b6884431a6b40b746`。

## 主指标图

- `n50__positive__f1_3/ap_3/recall_3` 与 n100 同名前缀：两个规模单独绘图，所有点对应实际运行的 sigma=0 或 1.5。连线只作视觉引导，不代表已测量中间值。
- `n50__pure_dyad__fp_3` 与 n100 同名前缀：纯二元负对照中的三元假阳性数量，不用无定义的 AP 代替。
- 两个全局 Oracle 都使用预先指定的 `marginal_0.5`；local_oracle 使用 `local_threshold_residual`，图例清楚区分其条件评分。Triangles+Residual 是确定集合基线，AP 保持 NA，不在 AP 图中虚构概率。
- 均值与 95% percentile bootstrap CI 以独立网络为单位计算，保留所有已完成运行，包括采样警告。图内 W 记录 sigma=0、1.5 时的警告网络数；每点 10 网络。不同 n、pure/positive、背景密度与高阶度没有混合平均。

`primary_records_with_failures.csv` 保存所画主方法的逐网络记录；`all_run_records_flat.csv` 还保留原始全部方法和失败。Young 2021 的不可用记录不画成性能零值。`network_completion_and_quality.json` 列出各方法/规模/控制组/sigma 的完成数及采样警告数。

## n100、sigma=1.5、positive 的后验诊断

两个 Oracle 方法均使用实际 10 个网络，合计 304 条真实三元边、3480 个原图可行三元候选。full universe 合计 `10*comb(100,3)=1,617,000` 个候选；其中 1,613,520 个是无需显式存储的负例。未评分真实超边仍以 default=0 加入，没有删除这些正例。

| 方法 | 包含网络 | 采样警告网络 | feasible 描述性 ECE | full 描述性 ECE |
|---|---:|---:|---:|---:|
| 均值背景 Oracle | 10 | 8 | 0.108040 | 0.000151777 |
| 异质背景 Oracle | 10 | 1 | 0.001990 | 0.0000005723 |

本次数字来自十个网络的候选描述性汇总，并非候选独立假设下的推断或校准保证。尤其均值背景 Oracle 8/10 网络触发采样警告，不能把图中差异全部归因于背景建模。所有警告均保留，且标在 reliability 图例和 risk–coverage 标题中（N=网络数，W=警告网络数）。

full universe 中大量容易的非 clique 负例会稀释误差，因此必须同时阅读 feasible reliability、正预测 precision–retained true recall，以及源记录中的分阶损失。ECE 依赖这里使用的十个等质量分箱，不能解释成唯一校准标准。相同概率的 ties 按比例分配；每箱计数保留。

没有做候选 bootstrap，也没有为候选分箱画伪独立置信区间。风险覆盖只保留实际置信度边界；相同置信度整体保留。图中的线不增加观测。

每个校准群体保存：显式 score/label CSV、逐网络 universe/positive/implicit-negative/default-positive 计数 CSV、calibration JSON、risk-coverage JSON；原始 graph、truth、posterior score 文件路径与哈希列在图 manifest 中。`calibration_population_summary.json` 汇总群体数量，`figure_index.json` 索引全部 16 张图及源 run manifest。

## 复现与范围

在项目根目录执行：

```bash
PYTHONPATH=src MPLBACKEND=Agg python reports/e3_actual_figures.py
```

该脚本只处理已有结果，使用固定网络 bootstrap 种子 20261202。每张图导出 PNG、PDF、实际绘图 CSV、caption 和 manifest。图表是有限规模 Oracle 诊断，不代表未知背景方法已经成功，也不替代主研究的 Go/No-go 判定。
