# IHR 开发与验证报告

更新日期：2026-12-02。当前版本：0.4.0。

最新结果见[第三阶段报告](stage3/development_report.md)：完成有界D0/D1，7个运行、4,445条记录，
377项回归通过。三矩估计弱异质改善，但强异质非劣和null控制仍不支持进入D2/D3；
数值验证、拟合警告、独立图单位与模型内期望数量分别报告。以下保留0.3/0.2阶段历史。

0.3.0修订开发与实测结果见[修订阶段报告](revision/stage_report.md)：已完成有界 R0/R1/核心 R2，
7 个完整运行、2,320 条组合/比较记录。均匀估计得到开发支持，PE07-D 在两异质阳性条件失败，
未运行 R3–R7。冻结研究源通过 284 项测试；后研究兼容修复通过 294 项测试，使用独立发布验证与 source 记录。
以下保留 0.2.0 后续实验交付记录；原 Oracle 结论不变。

0.2.0实际结果请阅读[后续实验总报告](continuation_report.md)。首轮开发、120项测试与原始Oracle筛查结果保存在[首轮报告](development_report_phase1.md)，未被后续结果覆盖。

0.2.0 后续交付源码SHA256为`592d2c2113d19e59dc484bb7694dd4014aa274ac0c539a556bd388c392eb7615`，当时E0通过153项测试，并重复核查9,000个MC公式验证网络。代码开发快照见[续跑Git bundle](build_source_continuation.bundle)。

用户授权的探索性续跑完成七个实际配置，1,664次计划方法调用均有记录：1,637次返回结果、18次外部依赖不可用、9次资源预检跳过。原`inconclusive_or_no_go`保持原状。方法返回、拟合收敛和采样质量分开报告；调用质量有505次nonconverged、65次sampling_warning，不能把配置结束当成全部可靠。

已补齐同批异质背景的Oracle/均匀/节点/社区/联合估计比较、S1–S4估计压力测试、固定噪声通道、先验/初始化消融、三来源六真实窗口以及到n3000的资源覆盖检查。估计模型实际运行到n1000；n3000三种估计模型按预算跳过，两个集合基线实际运行。完整原方案网格与大规模L4/5研究仍未完成。

当前证据没有呈现联合背景模型的稳健优势，真实数据中的改善不一致。完整正负结果、相关样本单位、质量分层、配对CI及资源限制见总报告与[统计明细](continuation_analysis/REPORT.md)，运行索引见[results_manifest.json](../results_manifest.json)。[交付审计](continuation_delivery_audit.json)核查完整性与图表hash；目标目录测试/CLI复验结果保存在`continuation_installation_manifest.json`及对应日志。
