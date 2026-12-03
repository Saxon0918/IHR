# IHR — 可辨识性感知的混合阶数超图重建

当前软件版本：0.7.1。新增S2方差坐标总体矩、有限矩几何、EXT3分支剖面、固定权重求解器、公开模拟bank与graph-only两步估计接口。
执行范围见[S2契约](STAGE4_S2_CONTRACT.md)和[S2预注册](reports/stage4/s2/preregistration.md)：先S2a–c，S2d按门槛准入，S2e须另行授权；S3–S6不自动运行。

S2首轮a–c已实际完成：760项完整回归通过；修正后321项数学/数值核查通过；
312个总体点、888次反演、360张历史图的2520次主拟合及90次额外Oracle对照均已归档。
强异质主场景的Oracle EXT5数值输出改善b误差，但加权拟合KKT质量不足，当前版本未准入S2d，未生成DEV或EVAL2。
完整结论、失败状态和范围见[S2实测报告](reports/stage4/s2/development_report.md)及[阶段决定](reports/stage4/s2/gate_decision.json)。

0.6.1新增独立 S1 信息验证、事件数量协方差分解、分层边界研究与冻结对比评价。
本轮范围见[补充契约](STAGE4_S1_CONTRACT.md)、[S1预注册](reports/stage4/s1/preregistration.md)和
[S1阶段报告](reports/stage4/s1/development_report.md)。S1的局部对比与Oracle机制研究不是新的可部署GMM或结构重建算法。

0.5.0按协议第32节仅执行 S0 数学、数值与历史诊断。
新增有界缺边矩、外部邻域加权三角形、局部信息和可逆 parallel 条件检验基础模块；
不包含已获验证的新 GMM 估计器、结构恢复或 S1–S6 实验。
范围见[Stage4契约](STAGE4_CONTRACT.md)、[理论审计](reports/stage4/theory_audit.md)与
[阶段报告](reports/stage4/development_report.md)。

第三阶段0.4.0已完成有界 D0/D1 开发与实际实验：
7个运行、4,445条记录，包含490张新开发/统计图、1000张公式验证图和60张历史复用图。
377项回归测试通过；原始结果19,011文件无损归档。三矩估计在弱异质正例改善，
强异质非劣及null控制仍未获得支持，未进入D2确认或D3结构恢复。
详见[第三阶段实测报告](reports/stage3/development_report.md)和[阶段决策](reports/stage3/decision_log.md)。

0.3.0修订版已完成有界 R0/R1/核心 R2 开发与实际实验，
7 个完整运行保存 2,320 条组合/比较记录（2,300 返回结果、20 不适用）。
均匀强度估计获得开发支持，新的度异质估计器在两个阳性条件中均失败，未进入 R3 确认。
该发布版本通过 294 项测试；生成该批研究数据的冻结版本通过 284 项测试，两者分别留档。
代码、计算质量、统计单位及负结果见[修订阶段报告](reports/revision/stage_report.md)和
[完整分析](reports/revision/analysis/REPORT.md)。首轮与后续探索结果分别保存，原始Oracle筛查结论保持不变。

后续七组实际配置已完成，1,664次计划方法调用全部有记录：1,637次返回结果、18次依赖不可用、
9次资源预检跳过。存在505次未收敛标签和65次采样警告；完整结果与限制见
[后续实验总报告](reports/continuation_report.md)。这不是完整原方案大规模网格的完成声明。

本项目按 `docs/research_protocol.md` v1.0 开发。输入是单张无向静态二值图；
输出潜在真实超边的集合与概率。初期主要研究大小为 2、3 的简单超边，保留嵌套与重叠。

## 运行

使用 Python 3.11+。推荐在 PyCharm 为此项目选择独立解释器。开发验证使用 Python 3.11.7，
实际包版本见 `requirements.lock` 和各次运行的 `environment.json`。

```bash
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
python -m ihr e0
python -m ihr run configs/e1_smoke.yaml
python -m ihr run configs/e3_oracle_smoke.yaml
```

不安装 editable package 时，在 PyCharm 将 `src` 标记为 Sources Root，或执行：

```bash
PYTHONPATH=src python -m ihr e0
```

修订开发入口和配置：

```bash
python -m pytest -q
PYTHONPATH=src python -m ihr revision configs/revision/r0_validation.yaml
PYTHONPATH=src python -m ihr revision configs/revision/r2_smoke.yaml
```

后续配置按 [revision_execution_plan.md](docs/revision_execution_plan.md) 的门槛逐项执行。
研究数据来自冻结源码 `97ad2ad`；发布修复的 source 与验证单独记录，不能在新 source 下续写旧实验。
R3–R7 尚未运行，不要一次启动完整协议矩阵。

第三阶段的共享参数估计与研究入口：

```python
from ihr.pooled_moments import fit_pooled_moments
shared = fit_pooled_moments(graph, {"mode": "MOM-RE3"})
```

`shared` 返回总体 alpha/tau/b 等参数及诊断，不返回逐节点背景或已经确认的真实超边。
复现实验前先阅读 `reports/stage3/preregistration.md`；配置位于 `configs/stage3/`。
`python scripts/verify_stage3_source.py` 保存当前源测试证据，
`python -m ihr stage3 configs/stage3/d0_validation.yaml` 运行数学核查；G0及后续开发门槛须单独审阅。
当前源和既有E/R研究源不同，历史结果在原冻结版本或独立副本中复现，避免覆盖便捷报告路径。

第四阶段先验证完整源码再分别运行两个 S0 配置；修改源码后不能续写旧研究结果。

```bash
python scripts/verify_stage4_source.py
PYTHONPATH=src python -m ihr stage4 configs/stage4/s0_validation.yaml
PYTHONPATH=src python -m ihr stage4 configs/stage4/s0_history.yaml
python results/restore_results.py --manifest results/stage4/archive_manifest.json --verify-only
```

原始结果按源码/配置 hash 独立保存；历史20图协方差为描述性开发诊断。
通过 S0 不自动启动后续研究。普通图统计API不接收潜在真值，标签只在单独评价入口使用。

S1使用新的源码冻结和独立样本命名空间；原S0归档不改写：

```bash
python scripts/verify_stage4_s1_source.py
PYTHONPATH=src python -m ihr stage4-s1 configs/stage4/s1a_validation.yaml
PYTHONPATH=src python -m ihr stage4-s1 configs/stage4/s1b_covariance.yaml
PYTHONPATH=src python -m ihr stage4-s1 configs/stage4/s1c_holdout.yaml
PYTHONPATH=src python -m ihr stage4-s1 configs/stage4/s1d_boundary.yaml
PYTHONPATH=src python -m ihr stage4-s1 configs/stage4/s1e_error_sources.yaml
```

S1e由保存的独立证据门槛控制；S2–S6不会自动运行。首次克隆需先按对应archive_manifest恢复已注册原始结果，再使用缓存续读命令。
本批研究使用0.6.0冻结源码 `50226171b08d`。0.6.1修复并发登记和主对比/场景元数据，数值算法未变；
研究验证保存在`reports/stage4/s1/study_source_*`，发布验证使用该目录的`source_*`。
旧研究在原冻结提交复现；当前发布源码另建run id，不能续写旧源码的研究结果。

S2先恢复S1原始归档（用于明确标注的历史/Oracle诊断），再冻结当前源码；不是独立S2留出验证：

```bash
python results/restore_results.py --manifest results/stage4/s1/archive_manifest.json
python scripts/verify_stage4_s2_source.py
PYTHONPATH=src python -m ihr stage4-s2 configs/stage4/s2a_validation.yaml
PYTHONPATH=src python -m ihr stage4-s2 configs/stage4/s2b_geometry.yaml
PYTHONPATH=src python -m ihr stage4-s2 configs/stage4/s2c_oracle.yaml
```

S2d另需同源A–C结果与具体专家审核，S2e入口明确拒绝自动运行。
新graph-only接口位于`ihr.stage4_s2_estimators`；它们拒绝目标真值/场景对象，仅接受Graph和严格公开配置。

`python scripts/run_initial.py` 按 E0 → E1 smoke → E3 Oracle 顺序运行，仅在预注册式
Oracle smoke 条件得到支持后继续估计背景实验。修改源码、配置或测试后需重新通过 E0；
断点续跑核对输入哈希及源码哈希。不要一开始启动 `e1_full.yaml` 或所有 E2–E6。

本次后续运行依据用户明确要求继续，配置使用 `exploratory_continuation: true`，授权记录见
`reports/continuation_authorization.json`；这不代表原Oracle gate已通过。先通过当前E0后，可逐一复现：

```bash
python -m ihr run configs/e3_continuation.yaml
python -m ihr run configs/e2_estimated_continuation.yaml
python -m ihr run configs/e4_noise_continuation.yaml
python -m ihr run configs/e4_ablation_continuation.yaml
python -m ihr run configs/e5_real_continuation.yaml
python -m ihr run configs/e6_efficiency_continuation.yaml
python -m ihr run reports/e3_community_actual.yaml
```

这些配置复用固定图/随机种子并支持断点续跑，完整记录失败、未收敛与资源跳过。真实数据需要
`scripts/download_real_data.py` 和 `scripts/prepare_real_continuation.py` 生成的缓存；来源和规范见
`docs/real_data_provenance.md`。不要把同来源窗口或算法随机种子当作独立真实数据集。

可选加速环境采用 `requirements-fast.lock`；Numba与Python后端使用同一条件概率和抽样预算，
已验证同随机流下逐项一致。没有Numba时会回退Python，并在诊断中记录。

对已准备的普通图重建：

```bash
python -m ihr reconstruct data/example_graph.json --config configs/reconstruct.yaml --output outputs/example --seed 0
```

普通入口只接受图和公共设置。Oracle 使用独立函数、单独参数文件和明确的信息标签。
图 JSON 包含 n、二元 edges 和 public_config；真实超边另存 `truth.json`。
示例图仅展示输入格式及孤立节点，不假定其潜在真实超边，也不作为研究结果。

## 数学到代码

- `data.py`：验证超图、保留孤立点、OR 投影及共同包含次数、独立/受控生成器。
- `theory.py`：T2/T4/T6/T7/T8 有限公式、理论区域、小图完整分布与 Oracle 界。
- `candidates.py`：所有可行 clique（含非极大）、pair 倒排索引、分量及显式截断。
- `inference.py`：完整概率、局部增量、分量精确后验、Gibbs、MILP、三类结构决策。
- `background.py`：均匀/节点/社区/联合背景，固定估计分区、正则化 MCEM。
- `api.py`：图输入与 Oracle 输入分离；图重建函数从不接受真值。
- `evaluation.py`：严格集合、逐阶风险、full/feasible 宇宙、校准与网络级统计。
- `experiments.py`：E0–E6 配置、版本/输入哈希、失败记录、预算、断点续跑。
- `plotting.py`：真实结果图、解析区域图、经验相图及其 CSV/图注/导出清单。
- `moment_estimation.py`、`composite_likelihood.py`：修订矩估计、八模式三节点概率、快速目标和多初值参数估计。
- `parameter_sensitivity.py`、`posterior_decision.py`：后验扰动等式/界、联合样本 Expected-F1 决策。
- `revision_em.py`、`revision_sampling.py`、`revision_validation.py`、`revision_experiments.py`：精确参考、匹配 EM、隔离实验与独立版本记录。
- `pooled_moments.py`、`random_effects_generator.py`：共享随机效应矩估计、IID/ODDS生成与原CAL适配。
- `stage3_diagnostics.py`、`cavity_inference.py`、`conditional_null.py`：旧目标分解、全图积分精确参考与小图条件null。

理论中的二元边 D 与投影边 G 不同。固定参数目标对首次覆盖节点对奖励
`-log(rho)`，每条高阶超边增加 `logit(pi)`。重叠覆盖不重复增加似然。
边缘概率、边缘化高阶 MAP、联合 MAP 分别输出；投影一致性与恢复正确性分别评价。

## 外部基线

```bash
python scripts/fetch_external.py
python -m ihr external-status
```

KL-MDL 使用作者固定 commit；其依赖可隔离在 `external/klmdl_deps`，具体命令由抓取脚本输出。
原始代码不修改；输出阶数限制及二元 fallback 语义独立记录。作者仓库未声明许可证，
缓存用于本地研究，发布代码时需另外确认授权。Young 2021 依赖 graph-tool 的编译环境；
缺失时保留 unavailable 原因。SHyRe 属监督组、Lizotte 计数模型属于不同输入，未混入主表。

本次本机缓存 `external/klmdl_deps` 的编译依赖适用于 macOS x86_64 / Python 3.11。
更换解释器或操作系统时，请使用新建的该目录重新安装可选依赖；不要沿用不兼容的二进制缓存。

## 数据与结果

`runs/<experiment>/<config_hash>/<source_hash>/instances/<instance_id>/` 保存普通图、
独立真值、Oracle 参数、方法设置、不同决策集合、稀疏概率 JSONL、指标和诊断。
采用 JSONL 替代 Parquet以减少跨环境依赖。未评分默认概率、可评分阶数与候选宇宙显式记录。
空分母为 null，失败不删除。`results_manifest.json` 索引实际运行；
`reports/development_report.md` 记录验收结果及本次实际覆盖范围。

真实数据从 Cornell 原始事件文件构造：

```bash
python -m ihr prepare-cornell --nverts data/raw/example-nverts.txt --simplices data/raw/example-simplices.txt --times data/raw/example-times.txt --max-order 3 --output data/processed/example
```

过滤大事件后再投影，保留完整位于节点子集内的事件，不截断大事件、不做向下闭包。
节点范围在过滤前固定。E5 需要真实准备文件，缺失时明确拒绝运行。

## 范围与限制

正式大规模相图、完整 E2–E6、L4/5 研究和完整全贝叶斯参数采样不属于本次初始运行的结果。
L4 小图数学与推断验证已实现；小噪声图使用完整候选空间，较大L=3噪声图可用至少两条观测边
的wedge候选。后者是显式受限后验，遗漏真边仍计FN，并报告候选召回，不能称完整模型evidence。
E3 支持均匀高阶先验，已完成单设置社区背景与within/cross/mixed分层评价；
按类型控制高阶生成先验及完整社区强度网格仍属后续实验扩展。
MCEM 固定由观测图估计的分区；工程停止不代表全局收敛，plug-in 概率不保证完整贝叶斯校准。
采样质量、超时、候选截断、来源版本和实际信息条件均单独记录。

后续实际完成范围和结论见 `reports/continuation_report.md`（以运行清单为准）；首轮报告仍保留在
`reports/development_report_phase1.md`。后验采样诊断与背景拟合收敛分开判断，最终概率来自选定
参数下独立的长链调用；局部/全局控制可共享同一个图估计背景并校验参数摘要。

## Git中的完整实验结果

S2r 已完成 R0、R1 和固定60张历史主图的R2，详见
[S2r开发报告](reports/stage4/s2r/development_report.md)。862项回归、321项原数学检查通过；
360次主拟合、80次机制对照完整保留。R2数值门槛失败，R3–R5及S2d未执行；
历史统计风险优势保留不等于数值准入，原S2证据与Gate C保持不变。

```bash
python results/restore_results.py --manifest results/stage4/s2r/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/stage4/s2r/archive_manifest.json
```

原始运行记录以每run无损tar.gz保存在[results](results/README.md)，附逐文件SHA256索引，
避免单个JSON超过GitHub限制。克隆后先执行 `python results/restore_results.py --verify-only`
核对归档，再执行 `python results/restore_results.py` 恢复原`runs/`与`data/processed/`路径。
完整代码、配置、报告、CSV和图表直接版本化；原始第三方下载和依赖缓存通过固定下载脚本准备。

修订版原始结果另存 `results/revision/`，以同一工具恢复，不覆盖 E 系列索引：

```bash
python results/restore_results.py --manifest results/revision/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/revision/archive_manifest.json
```

第三阶段原始结果另存 `results/stage3/`：

```bash
python results/restore_results.py --manifest results/stage3/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/stage3/archive_manifest.json
```
