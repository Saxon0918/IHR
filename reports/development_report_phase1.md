# IHR 首轮开发与验证报告

日期：2026-12-02 04:25 CST

本报告区分已开发软件、已执行实验和未开展研究。原始方案见 [research_protocol.md](../docs/research_protocol.md)。

## 已开发代码

独立Bernoulli与受控生成器、严格投影、T1–T8有限验证、所有可行clique、条件分量精确后验、Gibbs与诊断、MILP、均匀/节点/社区/联合背景MCEM、三种决策、严格分阶评价、E0–E6配置与CLI、失败/哈希/断点续跑、真实事件预处理、两个外部基线adapter、图表及可追溯源数据。

源码快照commit：`072dfaa3e73e11240369d701f1c73530f6779eb0`；SHA256：`a7ce9c84cdb5b00a1f7a47b495b2812c95bc73bdf37fe55b6884431a6b40b746`。
该commit标识临时构建时的验证快照；交付目录保留用户原Git历史，跨目录复现以source SHA256为准。`build_source.bundle`保留构建快照。

## 实际验收

- E0：120项测试全部通过；附录均匀/异质两组精确数值已复现。
- 蒙特卡洛：18组参数×500张独立网络，共9000张；54指标行，最大绝对标准化偏差3.8549139849，未触发6-SE调查阈值。
- 包构建、隔离目录安装及CLI帮助入口通过。外部依赖没有改写系统环境。
- 原始代码和测试由固定源码快照执行。安装后还会在用户目录复验并保存 `install_verification.log`。

| 实验 | 生成网络 | 方法决策记录 | 失败决策记录 | 用时秒 | 完整原始记录 |
|---|---:|---:|---:|---:|---|
| e1 | 750/750 | 3750 | 0 | 1451.30 | [runs/e1/6b54cb9cc96fe9d7/a7ce9c84cdb5](../runs/e1/6b54cb9cc96fe9d7/a7ce9c84cdb5/run_manifest.json) |
| e2 | 40/40 | 280 | 0 | 63.83 | [runs/e2/4a142d19c522cf62/a7ce9c84cdb5](../runs/e2/4a142d19c522cf62/a7ce9c84cdb5/run_manifest.json) |
| e3 | 80/80 | 880 | 80 | 914.78 | [runs/e3/bf3220a90ca518b6/a7ce9c84cdb5](../runs/e3/bf3220a90ca518b6/a7ce9c84cdb5/run_manifest.json) |

失败数按不同决策输出计数；完成率与采样/拟合质量另见各次 `summary.json` 的 execution_rates，程序结束不等于后验可靠。
E3 的80条失败记录均为 Young 2021 的 graph-tool 依赖不可用；其余480次方法执行均产出结果。两个全局Oracle共有34次采样质量警告，另外保留于质量统计中。

## 研究发现与决定

- E1细节：[理论验证报告](e1_theory_report.md)。有限n统计不能替代渐近证明；各条件仅10个独立网络。
- 非同源压力：[E2报告](e2_mismatch_report.md)。高重叠出现全局均匀后验召回下降；5/40网络采样警告完整保留。
- 异质背景：[E3 Oracle报告](e3_oracle_report.md)。工作点、背景信息与概率排序分别解释。
- 预先固定的Oracle smoke gate结果：`inconclusive_or_no_go`；详见[oracle_gate.json](oracle_gate.json)。
- 该规则是本次开发在实验前固定的保守工程筛查，不是新的数学恢复定理，也不等同于判断研究假设为假。
- 若gate未通过，不能宣称研究假设被普遍否定，也不能把Oracle成绩冒充估计背景成绩；当前证据不足以按此gate推进正式未知背景网格。模块的数学/小图单元验证已执行，正式实验保持未运行状态。

## MVP验收状态

理论/实现E0、E1相图、非同源压力、纯二元负对照、严格评价与校准、外部基线可核查性已经完成首轮交付。方案要求的“同一批数据上均匀/异质Oracle/估计背景三方正式比较”尚未完成，因此本次不宣称整个研究MVP或论文实验已完成。
后续优先处理采样预算与固定0.5工作点：在独立开发网络上预先选择阈值/先验并复核纯二元误报，再用独立验证数据检验修改后的规则；不能事后改本批测试的门槛来宣布通过。

## 尚未完成的研究范围

本次没有运行完整e1_full、完整E4/E5/E6、真实数据研究或大规模L4/5研究；没有把这些配置写成结果。未知背景正式网格是否运行由上面的gate与manifest明确决定。
当前带噪推断支持n≤8的完整候选验证；高阶先验按大小分组，E3初版高阶生成均匀；未知社区固定为从G估计的分区；全贝叶斯参数积分、迭代社区更新、within/cross/mixed类型网格仍是后续扩展。
当前社区初始化使用NetworkX greedy modularity并记录实际分区，作为建议Leiden/Louvain流程的轻量替代。E6当前记录整体方法/采样组件用时与RSS；独立候选枚举耗时拆分尚需补充后才能形成正式效率结论。
R6–R8原文定向比对见[文献核查](../docs/literature_crosscheck.md)，不是穷尽式原创性证明。KL-MDL默认结构编码倾向抑制三元边，低三元召回不能单独证明本模型全面优越。graph-tool缺失以unavailable保留。

## 启动与继续

在PyCharm选Python3.11+，将src标为Sources Root；安装依赖后执行 `python -m ihr e0`。重跑实际配置可以断点续跑。图重建入口 `python -m ihr reconstruct ...` 只读取普通图和公共参数。
详见[README](../README.md)、[评价契约](../docs/evaluation_contract.md)、[E0覆盖](../docs/e0_coverage.md)。
