# Revision Phase A/B 实际结果分析

本报告仅分析完整run；所有数值均来自保存记录，没有启动拟合或推断。development/smoke不是独立确认。原E系列gate保持原样。

纳入5个完整run，计划调用1760、记录1760。R1另有40个稀疏joint参考诊断，非主后验调用；EM保存60组比较、120份fit，不能当作双倍独立网络。

## 完成与质量分母

|run|计划|记录|完成|质量接受|
|---|---:|---:|---:|---:|
|revision_runs/r0_em/b9a5fc2e40b7/2b5ce0fd814d|60|60|60|8|
|revision_runs/r1/b3ecb676cf20/2b5ce0fd814d|520|520|500|479|
|revision_runs/r2/d48e9a0971e0/2b5ce0fd814d|960|960|960|891|
|revision_runs/r2/fd2771a6a4cb/2b5ce0fd814d|220|220|220|182|

PE00/PE10只估计背景；其无π字段不计κ₃成功。每指标分别报告defined/finite/∞/undefined数量，不能用返回状态替代指标适用性。完整输出与双方法均无警告的配对子集同时保留；子集是条件性分析。

## Gate B 开发诊断

这里只列n300/1000阳性平均相对偏差、RMSE与null估计。|平均relative bias|≤0.2是开发诊断建议，不是完整一致性、Gate C或结构恢复成功。known-pi和公共固定π的匹配值不构成未知强度估计证据。

|n|方法|阳性relative bias|κ₃ RMSE|null mean κ₃|建议偏差条件|
|---:|---|---:|---:|---:|---|
|300|PE00-U|NA|NA|NA|None|
|300|PE04|0.01875|0.3736|0.08|True|
|300|PE05|-0.08762|0.1337|0.01496|True|
|300|PE06-U|0|0|0|True|
|300|PE07-U|-0.08762|0.1337|0.01496|True|
|1000|PE00-U|NA|NA|NA|None|
|1000|PE04|-0.06598|0.1832|0.04026|True|
|1000|PE05|-0.01069|0.04692|0.00596|True|
|1000|PE06-U|-1.11e-16|1.11e-16|0|True|
|1000|PE07-U|-0.01069|0.04692|0.00596|True|

## 解释边界

- LogMAE中真实ρ>0且估计ρ=0时为∞，已从对应flag还原，未作为缺失剔除；双方∞的配对差不定义。finite_subset_mean只作明确条件性补充。
- R1每图13干预共享H/G、误差方向与参考joint样本。独立、节点共享、真其余状态及固定参考样本三类条件不能混同；真实状态只用于诊断。
- R1完整边缘差含MC误差；超过数值界不能自动称为理论反例。分量/全局界接近1时应报告其空泛性。
- runtime_seconds包含核心计算以及评价/输出；monitored RSS仅在拟合或主posterior计算范围内采样，包含既有进程驻留内存，不是严格全流程增量内存。
- 观测evidence、复合似然与legacy proxy目标数值不可直接跨目标排名；EM只在相同实际初值和罚项内比较。profile是best-found。
- 未运行R3确认和R4–R7性能研究，未给Gate C/D/E/F结论。未保存指标不补零，也不另跑推断填充。

## 文件与版本

metric_summary.csv含逐指标分母、散布和CI；paired_differences.csv为逐图配对差及派生bootstrap种子。execution_coverage.csv保留计划分母/状态/边界与原矩截断。所有图有PNG/PDF/源CSV/图注及SHA清单。analysis.json记录脚本SHA、软件版本、原始run与表hash；analysis_sources保存每次实际执行的脚本原字节。

图形规范采用Scientific Visualization技能v1.4；均为通用研究图，未选择或核验期刊排版要求。软件参考：Kassis等，Scientific Agent Skills，2026，https://doi.org/10.48550/arXiv.2609.00065（来源为本地技能元数据，本次未重新联网核查出版版本）。
