# Continuation 实际分析

原Oracle No-go保持原状；本文件只汇总已完成的用户授权探索性运行。

## 运行覆盖

|run|计划网络/观测|已生成|原始manifest状态|
|---|---:|---:|---|
|e2/4913ce2fe0c33f76/592d2c2113d1|40|40|completed|
|e3/855d3170a08f8a12/592d2c2113d1|20|20|completed|
|e3/864f806cf9cffdd0/592d2c2113d1|80|80|completed|
|e4/0956369113ba3680/592d2c2113d1|80|80|completed|
|e4/86c9429ab0599d89/592d2c2113d1|20|20|completed|
|e5/31e441706bfd0867/592d2c2113d1|6|6|completed_with_failures|
|e6/ab6a5e15269506d8/592d2c2113d1|12|12|completed_with_failures|

## 读取结果

`primary_metric_summary.csv`按原始完成/质量接受两种范围保存每条件主决策均值、CI、定义数量；
`metric_summary.csv`保留全部决策。`paired_differences.csv`方向为left−right，
固定的全局/局部对照、背景对照、消融和噪声配对均不按测试F1选优。
`execution_coverage.csv`保留计划分母、资源跳过、超时、失败与未执行数量。

多算法种子在网络内先平均；归一化风险采用ratio-of-sums。CI以独立网络为单位，
噪声跨通道用base_instance_id配对，未把同一H的四张观测当作四个独立超图。
本脚本不跨正/负控制组混合重采样；它们共享D。所有多比较均属exploratory。

质量筛选可能改变网络难度。少于3个可比网络的非binomial结果只作描述，不用零宽CI宣称确定效果。
E5真实数据窗口和E6三重复仅作描述；真实数据相关窗口/算法种子不被自动当作独立网络。

旧E3和复用同图的continuation不是独立验证集。源码、采样预算或后端改变时，
新旧差异不单独归因于某一因素。最终科学解释应结合图hash、共享拟合参数hash、
实际采样/收敛诊断、full与共同候选宇宙，以及原始负结果。
`old_e3_graph_truth_pairing.csv`逐项验证新旧图hash和规范化真实超边集合；
`old_e3_paired_comparisons.csv`只比较两者均相同的网络，并将all/quality范围分开。
