# Revision Phase A/B 实际结果分析

本报告仅分析完整run；所有数值均来自保存记录，没有启动拟合或推断。development/smoke不是独立确认。原E系列gate保持原样。

研究数据source：`2b5ce0fd814d224f228aba08241c729b7aff6dc9212546187bfb7bbdff05b0a1`。后续兼容性修复发布source另列为`由独立发布审计记录`，不回写研究数据、不事后更换参数或重标状态。

纳入7个完整run，计划调用2320、记录2320。R1另有40个稀疏joint参考诊断，非主后验调用；EM保存60组比较、120份fit，不能当作双倍独立网络。

## 完成与质量分母

|run|计划|记录|完成|质量接受|
|---|---:|---:|---:|---:|
|revision_runs/r0_em/b9a5fc2e40b7/2b5ce0fd814d|60|60|60|8|
|revision_runs/r1/b3ecb676cf20/2b5ce0fd814d|520|520|500|479|
|revision_runs/r1_overlay/d8911945d6c2/2b5ce0fd814d|80|80|80|24|
|revision_runs/r2/29a1b8d3bf88/2b5ce0fd814d|480|480|480|371|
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

均匀PE05与PE07-U在解位于物理/数值参数域内部、约束不活跃时具有同一最优解，其一致不能当作两种独立原则的实证验证；边界解可能不同。证明及适用边界见reports/revision/uniform_mom_cl_equivalence.md，文件SHA记录在analysis.json。

## R1 同图MCEM补充诊断

本次另有80条图×方法组合记录；拟合与matched后验是两个计算阶段，分别保留状态/质量/计时，不是两倍独立网络。该补充是在看到开发诊断后执行，属于探索性机制补充，不是预注册确认。原R1同图、真值hash、参考记录hash及inference seed均逐项核查。

MCEM点与受控干预按实际candidate LogMAE坐标并列；标量误差不能描述完整空间误差模式，因此仍不能由这些点分配完整因果份额。公共高阶度1与本批生成强度匹配，属于条件限制。具体配对变化与CI见r1_overlay_summary.csv，分阶段状态见execution_coverage.csv。

## R1 受控干预：排序、工作点与边际变化

下表以每图为单位平均，警告保留；40个H的13个耦合干预不是520个独立H。乘数非法时NA。

|场景|干预|AP₃|F1₃|FP₃|边际MAE|候选加权分量界|
|---|---|---:|---:|---:|---:|---:|
|sensitivity-n100-sigma0.0|reference|0.5621|0.4343|7.9|0|3.223e-15|
|sensitivity-n100-sigma0.0|bias_-0.5|0.5596|0.5824|24.05|0.1557|0.8108|
|sensitivity-n100-sigma0.0|bias_-0.2|0.5607|0.5445|15.85|0.06924|0.623|
|sensitivity-n100-sigma0.0|bias_0.2|0.5613|0|0|0.07307|0.6207|
|sensitivity-n100-sigma0.0|bias_0.5|0.5626|0|0|0.1783|0.8063|
|sensitivity-n100-sigma0.0|bias_1.0|0.5532|0|0|0.304|0.9116|
|sensitivity-n100-sigma0.0|independent_0.25|0.5471|0.4501|10.1|0.06069|0.5633|
|sensitivity-n100-sigma0.0|independent_0.5|0.5136|0.4337|11.65|0.1145|0.6838|
|sensitivity-n100-sigma0.0|node_shared_0.25|0.5628|0.4431|8.25|0.06951|0.5772|
|sensitivity-n100-sigma0.0|node_shared_0.5|0.5334|0.4245|9.9|0.1297|0.7086|
|sensitivity-n100-sigma0.0|prior_-1.0|0.56|0|0|0.1304|0.7842|
|sensitivity-n100-sigma0.0|prior_1.0|0.5597|0.558|18.5|0.1173|0.7842|
|sensitivity-n100-sigma0.0|multiply_1.4|0.5607|0|0|0.1301|0.7441|
|sensitivity-n100-sigma1.5|reference|0.9449|0.8763|1.9|0|7.388e-16|
|sensitivity-n100-sigma1.5|bias_-0.5|0.9431|0.8738|4.15|0.02143|0.9817|
|sensitivity-n100-sigma1.5|bias_-0.2|0.9448|0.879|2.6|0.007927|0.9747|
|sensitivity-n100-sigma1.5|bias_0.2|0.9446|0.8637|1.55|0.00716|0.9747|
|sensitivity-n100-sigma1.5|bias_0.5|0.9426|0.8411|0.75|0.01669|0.9816|
|sensitivity-n100-sigma1.5|bias_1.0|0.936|0.786|0.5|0.03052|0.9898|
|sensitivity-n100-sigma1.5|independent_0.25|0.9452|0.8784|1.95|0.005899|0.9727|
|sensitivity-n100-sigma1.5|independent_0.5|0.9398|0.8739|2.1|0.01195|0.9756|
|sensitivity-n100-sigma1.5|node_shared_0.25|0.9434|0.8754|2|0.007186|0.9737|
|sensitivity-n100-sigma1.5|node_shared_0.5|0.937|0.8687|2.1|0.0148|0.9774|
|sensitivity-n100-sigma1.5|prior_-1.0|0.9439|0.8555|1.1|0.01368|0.9785|
|sensitivity-n100-sigma1.5|prior_1.0|0.9441|0.873|3.55|0.01823|0.9785|
|sensitivity-n100-sigma1.5|multiply_1.4|NA|NA|NA|NA|NA|
## R2 度异质开发：完整结果

下表保留全部完成输出；优化无警告不等于参数准确，零估计也必须对照阳性损失。LogMAE为真实定义，含∞。

|场景|方法|candidate LogMAE|κ₃均值|κ₃ MAE|κ₃ defined|
|---|---|---:|---:|---:|---:|
|D-pos-sigma0.5-n100|PE00-D|0.6837|NA|NA|0|
|D-pos-sigma0.5-n100|PE01-D|0.5625|1|0|20|
|D-pos-sigma0.5-n100|PE03-D|0.6303|0.3557|0.6443|20|
|D-pos-sigma0.5-n100|PE05|0.6576|1.517|0.5318|20|
|D-pos-sigma0.5-n100|PE06-D|0.5684|1|0|20|
|D-pos-sigma0.5-n100|PE07-D|0.6837|0|1|20|
|D-pos-sigma0.5-n100|PE07-U|0.6576|1.517|0.5318|20|
|D-pos-sigma0.5-n100|PE10-D|0.433|NA|NA|0|
|D-pos-sigma1.5-n100|PE00-D|0.9267|NA|NA|0|
|D-pos-sigma1.5-n100|PE01-D|0.6271|1|0|20|
|D-pos-sigma1.5-n100|PE03-D|0.6452|0.7214|0.2786|20|
|D-pos-sigma1.5-n100|PE05|∞|3.614|2.614|20|
|D-pos-sigma1.5-n100|PE06-D|0.778|1|0|20|
|D-pos-sigma1.5-n100|PE07-D|0.9267|0|1|20|
|D-pos-sigma1.5-n100|PE07-U|18.45|3.595|2.595|20|
|D-pos-sigma1.5-n100|PE10-D|0.5349|NA|NA|0|
|D-null-sigma1.5-n100|PE00-D|0.324|NA|NA|0|
|D-null-sigma1.5-n100|PE01-D|0.339|1|1|20|
|D-null-sigma1.5-n100|PE03-D|0.324|4.851e-05|4.851e-05|20|
|D-null-sigma1.5-n100|PE05|∞|2.513|2.513|20|
|D-null-sigma1.5-n100|PE06-D|0.324|0|0|20|
|D-null-sigma1.5-n100|PE07-D|0.324|0|0|20|
|D-null-sigma1.5-n100|PE07-U|19.15|2.497|2.497|20|
|D-null-sigma1.5-n100|PE10-D|0.324|NA|NA|0|
## R0 EM smoke：相同初值与罚项

60组比较复用15张图，每组2个fit；以下为计算诊断，不是新的独立确认样本。

|fit类型|停止/质量状态计数|
|---|---|
|exact|{'ok': 42, 'fit_warning': 18}|
|mcem|{'ok': 8, 'fit_warning': 40, 'sampling_warning': 12}|

|比较类型|MCEM−exact目标均值|最小|最大|
|---|---:|---:|---:|
|degree_fixed|-0.0002774|-0.0009737|2.077e-05|
|degree_unknown|-0.0131|-0.1385|0.000403|
|uniform_fixed|-0.0001888|-0.0008897|1.566e-07|
|uniform_unknown|0.0001773|-0.001151|0.003856|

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
