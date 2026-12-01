# E3 未知背景模型：授权继续研究的完成报告

本轮是用户在原 Oracle gate 未通过后明确授权的 exploratory continuation。原 `inconclusive_or_no_go` 结论保留；本报告不会把事后扩展重新包装成独立预注册确认性证据。
完成清单状态 `completed`；生成 80/80 个网络；记录 1600 条决策；源码 `592d2c2113d19e59dc484bb7694dd4014aa274ac0c539a556bd388c392eb7615`、配置 `864f806cf9cffdd0`。

## 核心观察

- n=50、σᵤ=1.5：含三元网络的mean F1₃为估计均匀 0.553、估计节点度 0.579、估计度+社区 0.268、真实背景Oracle 0.734。估计度+社区的mean AP₃=0.470；其纯二元mean FP₃=0.700。这些是完成网络的描述性均值，不能略过拟合质量限制。
- n=100、σᵤ=1.5：含三元网络的mean F1₃为估计均匀 0.587、估计节点度 0.737、估计度+社区 0.365、真实背景Oracle 0.855。估计度+社区的mean AP₃=0.604；其纯二元mean FP₃=1.000。这些是完成网络的描述性均值，不能略过拟合质量限制。

独立拟合 320 份中，110 份达到声明的工程停止条件；最终采样无工程警告 268 份。未收敛拟合的分数仍保留，但作为暂定估计，不能把最终长链完整误称为外层MCEM收敛。以下CI全部属于探索性比较，未作多重比较校正。


## 数据、目标与预算

与旧 80 图 Oracle 实验逐一核对，80/80 张普通图的文件 SHA-256 完全一致。本轮复用同一测试图，扩展方法及采样预算；并未增加独立测试样本。
参数仍为 n∈{50,100}、σᵤ∈{0,1.5}、平均二元背景概率5/n、正对照期望三元节点度1，每条件10图；正/纯二元对照共享底层背景种子。已知参数 Oracle 和 graph-only estimated 模型分别标记，不能混称同信息量公平排名。
旧采样为4链、200 burn-in、400 retained；新最终采样为4链、500 burn-in、1000 retained。MCEM 内层为4链、100 burn-in、200 retained，20 outer iterations、三初始化；最终在选定参数上重新推断。Numba加速与Python后备使用相同数学条件概率，开发测试已验证同预生成随机流得到相同后验估计。本轮预算及随机流/方法种子均有变化，因此旧新数值或警告差异不能归因为Numba改变了目标分布。

## 完整性与共享参数审查

独立拟合 artifact 320 份，local共享 artifact 80 份；重算参数digest、artifact SHA、输入SHA、method_seed与final参数标记。发现不一致 0 项。
M4/M5共享检查 80 对；同种子 80 对、同输入 80 对、同fitted参数SHA 80 对。M4使用M5拟合的完全相同ρ/π，只改变为局部独立候选评分。
local方法的计时显式排除了已共享的背景拟合成本，并在diag中记录共享来源；不能将该局部计时直接与全流程M5计时比较为算法胜负。最终长链完成与MCEM外层达到工程收敛是两件不同的事，分别统计。local行的最终采样诊断来自共享的背景fit，它自己的高阶输出仍为独立候选打分。

|方法|已产出/计划|质量可接受|fit状态|最终采样质量|
|---|---|---|---|---|
|oracle_uniform|80/80|80|{}|{}|
|oracle_heterogeneous|80/80|80|{}|{}|
|estimated_uniform|80/80|43|{'engineering_converged': 56, 'max_iterations': 24}|{'no_engineering_warning': 33, 'engineering_warning': 29, 'not_applicable_exact': 18}|
|estimated_degree|80/80|18|{'max_iterations': 62, 'engineering_converged': 18}|{'no_engineering_warning': 62, 'not_applicable_exact': 18}|
|estimated_block|80/80|18|{'max_iterations': 62, 'engineering_converged': 18}|{'no_engineering_warning': 39, 'not_applicable_exact': 18, 'engineering_warning': 23}|
|estimated_degree_block|80/80|18|{'max_iterations': 62, 'engineering_converged': 18}|{'no_engineering_warning': 62, 'not_applicable_exact': 18}|
|local_estimated_degree_block|80/80|18|{'max_iterations': 62, 'engineering_converged': 18}|{'no_engineering_warning': 62, 'not_applicable_exact': 18}|
|klmdl|80/80|80|{}|{}|

## 各条件的实际结果

主工作点使用marginal_0.5；local使用local_threshold_residual，KL-MDL使用集合输出。N/Q为已产出网络/同时满足拟合与采样工程检查的网络。均值对有定义的网络计算；纯二元AP、recall为NA，空真值且空预测的F1也为NA。全部原始失败/超时/资源跳过保留于运行清单与状态计数，质量筛选不替代完整样本。

|n|σᵤ|真值|方法|N/Q|F1₃|AP₃|recall₃|FP₃|Brier₃|
|---|---|---|---|---|---|---|---|---|---|
|50|0.0|含三元|oracle_uniform|10/10|0.000|0.360|0.000|0.000|0.000633|
|50|0.0|含三元|oracle_heterogeneous|10/10|0.000|0.360|0.000|0.000|0.000633|
|50|0.0|含三元|estimated_uniform|10/9|0.123|0.370|0.085|2.000|0.000651|
|50|0.0|含三元|estimated_degree|10/0|0.215|0.331|0.157|4.800|0.000766|
|50|0.0|含三元|estimated_block|10/0|0.184|0.347|0.122|2.000|0.000713|
|50|0.0|含三元|estimated_degree_block|10/0|0.148|0.341|0.094|2.100|0.000755|
|50|0.0|含三元|local_estimated_degree_block|10/0|0.201|0.326|0.152|4.200|0.000788|
|50|0.0|含三元|klmdl|10/10|0.000|NA|0.000|0.000|NA|
|50|0.0|纯二元|oracle_uniform|10/10|NA|NA|NA|0.000|0.000136|
|50|0.0|纯二元|oracle_heterogeneous|10/10|NA|NA|NA|0.000|0.000136|
|50|0.0|纯二元|estimated_uniform|10/10|0.000|NA|NA|7.900|0.000247|
|50|0.0|纯二元|estimated_degree|10/7|0.000|NA|NA|5.400|0.000226|
|50|0.0|纯二元|estimated_block|10/7|0.000|NA|NA|4.300|0.000153|
|50|0.0|纯二元|estimated_degree_block|10/7|0.000|NA|NA|2.900|0.000125|
|50|0.0|纯二元|local_estimated_degree_block|10/7|0.000|NA|NA|3.700|0.000150|
|50|0.0|纯二元|klmdl|10/10|NA|NA|NA|0.000|NA|
|50|1.5|含三元|oracle_uniform|10/10|0.000|0.666|0.000|0.000|0.000568|
|50|1.5|含三元|oracle_heterogeneous|10/10|0.734|0.811|0.639|1.500|0.000291|
|50|1.5|含三元|estimated_uniform|10/0|0.553|0.630|0.576|7.200|0.000663|
|50|1.5|含三元|estimated_degree|10/0|0.579|0.722|0.434|0.800|0.000388|
|50|1.5|含三元|estimated_block|10/0|0.242|0.258|0.189|5.600|0.000816|
|50|1.5|含三元|estimated_degree_block|10/0|0.268|0.470|0.161|0.100|0.000588|
|50|1.5|含三元|local_estimated_degree_block|10/0|0.254|0.418|0.166|1.300|0.000620|
|50|1.5|含三元|klmdl|10/10|0.000|NA|0.000|0.000|NA|
|50|1.5|纯二元|oracle_uniform|10/10|NA|NA|NA|0.000|0.000148|
|50|1.5|纯二元|oracle_heterogeneous|10/10|0.000|NA|NA|0.900|0.000043|
|50|1.5|纯二元|estimated_uniform|10/2|0.000|NA|NA|12.500|0.000539|
|50|1.5|纯二元|estimated_degree|10/0|0.000|NA|NA|0.800|0.000035|
|50|1.5|纯二元|estimated_block|10/0|0.000|NA|NA|8.200|0.000379|
|50|1.5|纯二元|estimated_degree_block|10/0|0.000|NA|NA|0.700|0.000038|
|50|1.5|纯二元|local_estimated_degree_block|10/0|0.000|NA|NA|1.800|0.000080|
|50|1.5|纯二元|klmdl|10/10|NA|NA|NA|0.000|NA|
|100|0.0|含三元|oracle_uniform|10/10|0.476|0.537|0.417|10.900|0.000120|
|100|0.0|含三元|oracle_heterogeneous|10/10|0.470|0.539|0.412|11.100|0.000120|
|100|0.0|含三元|estimated_uniform|10/10|0.466|0.539|0.404|10.400|0.000120|
|100|0.0|含三元|estimated_degree|10/1|0.382|0.534|0.298|8.200|0.000148|
|100|0.0|含三元|estimated_block|10/1|0.303|0.470|0.226|8.600|0.000159|
|100|0.0|含三元|estimated_degree_block|10/1|0.228|0.459|0.153|6.100|0.000177|
|100|0.0|含三元|local_estimated_degree_block|10/1|0.269|0.447|0.206|10.100|0.000181|
|100|0.0|含三元|klmdl|10/10|0.000|NA|0.000|0.000|NA|
|100|0.0|纯二元|oracle_uniform|10/10|0.000|NA|NA|12.100|0.000035|
|100|0.0|纯二元|oracle_heterogeneous|10/10|0.000|NA|NA|12.100|0.000035|
|100|0.0|纯二元|estimated_uniform|10/10|0.000|NA|NA|12.500|0.000045|
|100|0.0|纯二元|estimated_degree|10/10|0.000|NA|NA|9.600|0.000043|
|100|0.0|纯二元|estimated_block|10/10|0.000|NA|NA|6.400|0.000023|
|100|0.0|纯二元|estimated_degree_block|10/10|0.000|NA|NA|4.100|0.000020|
|100|0.0|纯二元|local_estimated_degree_block|10/10|0.000|NA|NA|5.300|0.000026|
|100|0.0|纯二元|klmdl|10/10|NA|NA|NA|0.000|NA|
|100|1.5|含三元|oracle_uniform|10/10|0.571|0.789|0.418|0.900|0.000112|
|100|1.5|含三元|oracle_heterogeneous|10/10|0.855|0.930|0.805|2.300|0.000039|
|100|1.5|含三元|estimated_uniform|10/1|0.587|0.752|0.808|29.500|0.000165|
|100|1.5|含三元|estimated_degree|10/0|0.737|0.873|0.625|1.800|0.000063|
|100|1.5|含三元|estimated_block|10/0|0.314|0.295|0.293|17.000|0.000206|
|100|1.5|含三元|estimated_degree_block|10/0|0.365|0.604|0.235|1.000|0.000132|
|100|1.5|含三元|local_estimated_degree_block|10/0|0.370|0.544|0.249|2.400|0.000137|
|100|1.5|含三元|klmdl|10/10|0.000|NA|0.000|0.000|NA|
|100|1.5|纯二元|oracle_uniform|10/10|0.000|NA|NA|1.800|0.000050|
|100|1.5|纯二元|oracle_heterogeneous|10/10|0.000|NA|NA|1.500|0.000007|
|100|1.5|纯二元|estimated_uniform|10/1|0.000|NA|NA|33.500|0.000157|
|100|1.5|纯二元|estimated_degree|10/0|0.000|NA|NA|1.400|0.000008|
|100|1.5|纯二元|estimated_block|10/0|0.000|NA|NA|19.300|0.000096|
|100|1.5|纯二元|estimated_degree_block|10/0|0.000|NA|NA|1.000|0.000006|
|100|1.5|纯二元|local_estimated_degree_block|10/0|0.000|NA|NA|1.000|0.000007|
|100|1.5|纯二元|klmdl|10/10|NA|NA|NA|0.000|NA|

这里的Brier为full universe，受大量确定负例影响；不能以接近零的full-universe损失单独证明难候选校准优秀。feasible-universe校准仍保留于逐实例metrics_feasible文件。

## 关键配对差值与置信区间

差值为second−first，方括号为2000次网络级配对bootstrap 95% CI，括号为指标有定义的配对网络数。10图仅是有限样本证据；quality筛选可能偏向容易网络，n=1/2的CI仅作描述，零宽不能表示总体确定。详细的全部比较（含Oracle估计差距、KL-MDL及纯二元）存CSV/JSON。

|n|σ|真值|比较(second−first)|范围|配对数|ΔF1₃ [CI] (n)|ΔAP₃ [CI] (n)|Δrecall₃ [CI] (n)|ΔFP₃ [CI] (n)|
|---|---|---|---|---|---|---|---|---|---|
|50|1.5|含三元|estimated_degree − estimated_uniform|completed|10|0.026 [-0.081, 0.124] (10)|0.092 [0.027, 0.166] (10)|-0.142 [-0.239, -0.022] (10)|-6.400 [-9.500, -3.500] (10)|
|50|1.5|含三元|estimated_degree − estimated_uniform|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|50|1.5|含三元|estimated_degree_block − local_estimated_degree_block|completed|10|0.013 [0.002, 0.025] (10)|0.052 [0.031, 0.076] (10)|-0.005 [-0.016, 0.000] (10)|-1.200 [-1.900, -0.598] (10)|
|50|1.5|含三元|estimated_degree_block − local_estimated_degree_block|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|50|1.5|含三元|estimated_degree_block − oracle_heterogeneous|completed|10|-0.466 [-0.536, -0.403] (10)|-0.340 [-0.414, -0.261] (10)|-0.478 [-0.539, -0.421] (10)|-1.400 [-2.000, -0.800] (10)|
|50|1.5|含三元|estimated_degree_block − oracle_heterogeneous|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|50|1.5|纯二元|estimated_degree − estimated_uniform|completed|10|0.000 [0.000, 0.000] (6)|NA (0)|NA (0)|-11.700 [-13.800, -9.400] (10)|
|50|1.5|纯二元|estimated_degree − estimated_uniform|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|50|1.5|纯二元|estimated_degree_block − local_estimated_degree_block|completed|10|0.000 [0.000, 0.000] (5)|NA (0)|NA (0)|-1.100 [-2.400, -0.200] (10)|
|50|1.5|纯二元|estimated_degree_block − local_estimated_degree_block|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|50|1.5|纯二元|estimated_degree_block − oracle_heterogeneous|completed|10|0.000 [0.000, 0.000] (4)|NA (0)|NA (0)|-0.200 [-0.700, 0.500] (10)|
|50|1.5|纯二元|estimated_degree_block − oracle_heterogeneous|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|100|1.5|含三元|estimated_degree − estimated_uniform|completed|10|0.149 [0.071, 0.230] (10)|0.122 [0.084, 0.160] (10)|-0.183 [-0.259, -0.108] (10)|-27.700 [-34.000, -21.300] (10)|
|100|1.5|含三元|estimated_degree − estimated_uniform|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|100|1.5|含三元|estimated_degree_block − local_estimated_degree_block|completed|10|-0.005 [-0.027, 0.014] (10)|0.060 [0.039, 0.085] (10)|-0.013 [-0.028, 0.000] (10)|-1.400 [-2.200, -0.700] (10)|
|100|1.5|含三元|estimated_degree_block − local_estimated_degree_block|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|100|1.5|含三元|estimated_degree_block − oracle_heterogeneous|completed|10|-0.491 [-0.540, -0.441] (10)|-0.326 [-0.366, -0.283] (10)|-0.570 [-0.617, -0.526] (10)|-1.300 [-1.802, -0.800] (10)|
|100|1.5|含三元|estimated_degree_block − oracle_heterogeneous|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|100|1.5|纯二元|estimated_degree − estimated_uniform|completed|10|0.000 [0.000, 0.000] (6)|NA (0)|NA (0)|-32.100 [-36.900, -27.000] (10)|
|100|1.5|纯二元|estimated_degree − estimated_uniform|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|100|1.5|纯二元|estimated_degree_block − local_estimated_degree_block|completed|10|0.000 [0.000, 0.000] (7)|NA (0)|NA (0)|0.000 [0.000, 0.000] (10)|
|100|1.5|纯二元|estimated_degree_block − local_estimated_degree_block|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|
|100|1.5|纯二元|estimated_degree_block − oracle_heterogeneous|completed|10|0.000 [0.000, 0.000] (6)|NA (0)|NA (0)|-0.500 [-1.100, 0.200] (10)|
|100|1.5|纯二元|estimated_degree_block − oracle_heterogeneous|quality_accepted|0|NA (0)|NA (0)|NA (0)|NA (0)|

## 旧新Oracle警告与工作点

|n|σ|真值|方法|旧质量状态|新质量状态|旧F1₃→新F1₃|旧AP₃→新AP₃|
|---|---|---|---|---|---|---|---|
|50|0.0|含三元|oracle_uniform|{'sampling_warning': 1, 'no_warning': 9}|{'no_warning': 10}|0.000 → 0.000|0.359 → 0.360|
|50|0.0|含三元|oracle_heterogeneous|{'sampling_warning': 1, 'no_warning': 9}|{'no_warning': 10}|0.000 → 0.000|0.365 → 0.360|
|50|0.0|纯二元|oracle_uniform|{'no_warning': 10}|{'no_warning': 10}|NA → NA|NA → NA|
|50|0.0|纯二元|oracle_heterogeneous|{'sampling_warning': 1, 'no_warning': 9}|{'no_warning': 10}|NA → NA|NA → NA|
|50|1.5|含三元|oracle_uniform|{'no_warning': 10}|{'no_warning': 10}|0.000 → 0.000|0.663 → 0.666|
|50|1.5|含三元|oracle_heterogeneous|{'no_warning': 10}|{'no_warning': 10}|0.739 → 0.734|0.811 → 0.811|
|50|1.5|纯二元|oracle_uniform|{'no_warning': 10}|{'no_warning': 10}|NA → NA|NA → NA|
|50|1.5|纯二元|oracle_heterogeneous|{'no_warning': 10}|{'no_warning': 10}|0.000 → 0.000|NA → NA|
|100|0.0|含三元|oracle_uniform|{'sampling_warning': 7, 'no_warning': 3}|{'no_warning': 10}|0.473 → 0.476|0.541 → 0.537|
|100|0.0|含三元|oracle_heterogeneous|{'sampling_warning': 7, 'no_warning': 3}|{'no_warning': 10}|0.472 → 0.470|0.538 → 0.539|
|100|0.0|纯二元|oracle_uniform|{'no_warning': 10}|{'no_warning': 10}|0.000 → 0.000|NA → NA|
|100|0.0|纯二元|oracle_heterogeneous|{'no_warning': 10}|{'no_warning': 10}|0.000 → 0.000|NA → NA|
|100|1.5|含三元|oracle_uniform|{'no_warning': 2, 'sampling_warning': 8}|{'no_warning': 10}|0.573 → 0.571|0.790 → 0.789|
|100|1.5|含三元|oracle_heterogeneous|{'no_warning': 9, 'sampling_warning': 1}|{'no_warning': 10}|0.862 → 0.855|0.930 → 0.930|
|100|1.5|纯二元|oracle_uniform|{'no_warning': 2, 'sampling_warning': 8}|{'no_warning': 10}|0.000 → 0.000|NA → NA|
|100|1.5|纯二元|oracle_heterogeneous|{'no_warning': 10}|{'no_warning': 10}|0.000 → 0.000|NA → NA|

n=50均匀背景ρ=.1、π=1/C(49,2)时，候选最大条件odds≈.851，对应概率≈.460，故固定参数精确边缘在0.5工作点无法预测三元边。零召回伴随的零FP不代表更好的结构识别；异质背景收益与纯二元误报必须同时检查。n=100该最大odds≈1.65，工作点不同，不直接跨n归因。σ=0下两种Oracle数学目标一致，微小差异来自有限链/随机流与数值误差。

Oracle在0.5阈值下对应等代价Hamming风险的Bayes决策，不是F1的理论上限。估计参数改变工作点后，某些条件的F1可以高于固定参数Oracle的0.5输出，同时付出更多FP/Hamming错误；这不构成突破信息论限制。不能把“Oracle”标签跨损失函数解释。

## 多初始化、背景误差与资源边界

|方法|artifact数|完成3初始化|最大初始化ρ RMSE|最大初始化高阶概率MAE|mean背景MSE|mean绝对logρ误差|
|---|---|---|---|---|---|---|
|estimated_uniform|80|80|0.001|0.056|0.011|0.910|
|estimated_degree|80|80|0.002|0.021|0.003|0.735|
|estimated_block|80|80|0.013|0.042|0.014|1.114|
|estimated_degree_block|80|80|0.005|0.013|0.008|0.940|

初始化差异比较的是同一个观测图的不同拟合解和内层概率，不是多个独立网络；大差异提示拟合敏感性，不直接构成统计不可辨识性的证明。背景误差仅由报告阶段读取真实参数计算，未回传模型调参。
独立fit的多初始化选择方式计数：`{'best_state_joint_density_proxy_not_evidence': 248, 'marginal_log_evidence_plus_parameter_prior': 72}`。大分量采用已声明的best-state joint density proxy选择，并非边际evidence最大化；不能据此声称全局最优。M-step非success日志合计 12 条，具体返回消息/梯度范围保留于逐fit CSV；这些诊断不从结果中删除。
逐网络/模型的背景MSE、平均绝对log-rho误差、真实独立D的pairwise logloss另存 `continuation_e3_background_diagnostics.csv`。logloss遍历全部C(n,2)个节点对（包括观测非边），D只取原始truth中size=2超边，不把投影边当D。这里评价的是背景概率rho对D的拟合，不是二元重建后验P(D|G)的NLL；二者不能混淆。数值epsilon固定1e-12，并记录边界反向错误次数。
该logloss是同一张图上的描述性in-sample诊断：G本身含有D的信息，拟合rho又由G估计，因此相对真实rho参考值的logloss差可以因拟合及信息条件而为负，不只是有限样本波动；不裁为零。它不是Oracle Bayes下界，也不是独立泛化误差。rho矩阵的MSE与平均绝对log-rho误差才直接衡量参数估计对真实矩阵的偏离。
资源/执行状态（每网络每方法计一次）：`{'ok': 640}`。失败原因：`{}`。preflight为事先声明的工作集估计，实际RSS是另一个测量量；资源跳过、timeout、unavailable与拟合nonconverged不能相互替代。

## 可支持的范围

本报告陈列未知背景估计后的实测恢复、校准、拟合稳定性及与Oracle的差距。所有结论限于当前独立生成机制、这80个复用测试图和公开固定先验；不能自动推出社区/失配/真实数据上的普适优势，也不宣称完整恢复阈值或创新性已获证。即使三元F1较高，隐藏二元边的风险限制仍成立，不能直接声称完整超图已精确恢复。旧NoGo保留，继续研究来自明确用户授权。
E4 ablation审查快照：`[('runs/e4/86c9429ab0599d89/592d2c2113d1', True, 20, 0)]`；若manifest尚未完成，只是部分完整性审查，不给最终性能结论。

机器可读附件：`continuation_e3_model_analysis.json`、`continuation_e3_model_summary.csv`、`continuation_e3_paired_comparisons.csv`、`continuation_e3_old_new_oracle.csv`。

### 按条件的背景误差和实际先验

|n|σ|真值|模型|rho MSE|mean |log误差||D mean logloss|真实rho logloss|final π₃范围|
|---|---|---|---|---|---|---|---|---|
|50|0.0|含三元|estimated_uniform|0.000200|0.125|0.327632|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|0.0|含三元|estimated_degree|0.004521|0.524|0.314202|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|0.0|含三元|estimated_block|0.008472|0.470|0.301971|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|0.0|含三元|estimated_degree_block|0.013293|0.689|0.289178|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|0.0|纯二元|estimated_uniform|0.000520|0.245|0.330191|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|0.0|纯二元|estimated_degree|0.002546|0.529|0.311254|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|0.0|纯二元|estimated_block|0.006571|0.612|0.285523|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|0.0|纯二元|estimated_degree_block|0.009248|0.766|0.266628|0.327056|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|含三元|estimated_uniform|0.027957|1.616|0.350080|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|含三元|estimated_degree|0.004868|0.979|0.219959|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|含三元|estimated_block|0.030970|1.666|0.323053|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|含三元|estimated_degree_block|0.012714|1.170|0.220688|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|纯二元|estimated_uniform|0.028947|1.577|0.362808|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|纯二元|estimated_degree|0.004300|0.856|0.214723|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|纯二元|estimated_block|0.029367|1.562|0.314445|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|50|1.5|纯二元|estimated_degree_block|0.009908|1.068|0.197523|0.220430|[0.0008503401360544217, 0.0008503401360544217]|
|100|0.0|含三元|estimated_uniform|0.000006|0.038|0.199702|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|0.0|含三元|estimated_degree|0.001181|0.498|0.193618|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|0.0|含三元|estimated_block|0.003326|0.494|0.185192|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|0.0|含三元|estimated_degree_block|0.004882|0.706|0.179679|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|0.0|纯二元|estimated_uniform|0.000046|0.140|0.200223|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|0.0|纯二元|estimated_degree|0.000624|0.483|0.191555|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|0.0|纯二元|estimated_block|0.002328|0.586|0.176629|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|0.0|纯二元|estimated_degree_block|0.003243|0.770|0.167292|0.199764|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|含三元|estimated_uniform|0.013515|1.782|0.214168|0.125130|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|含三元|estimated_degree|0.001778|1.058|0.124090|0.125130|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|含三元|estimated_block|0.014765|1.836|0.192760|0.125130|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|含三元|estimated_degree_block|0.005817|1.271|0.122994|0.125130|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|纯二元|estimated_uniform|0.013613|1.758|0.216595|0.125130|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|纯二元|estimated_degree|0.001517|0.954|0.122242|0.125130|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|纯二元|estimated_block|0.013838|1.687|0.185686|0.125130|[0.00020614306328592042, 0.00020614306328592042]|
|100|1.5|纯二元|estimated_degree_block|0.004089|1.080|0.107243|0.125130|[0.00020614306328592042, 0.00020614306328592042]|

主E3配置固定公开π，当前生成器的正对照高阶度也恰为1；这是声明的匹配设定，不代表对未知阶数分布已稳健。learn_pi强度0.1/1/10只在单列E4消融中比较，其实际final π和完整组合分母审查保留于ablation快照；低π导致空预测时必须检查正对照召回。

## 社区背景扩展：独立于旧80图的附加条件

此扩展是n=100、σᵤ=1.0、真实4社区、社区内log-odds优势γ=2的单个设定，含三元和纯二元各10图；它没有旧80图对应实例，不能并入上述同图复核分母。真实社区只在生成及报告评价中使用，estimated分区仍从普通图初始化并固定。

run `runs/e3/855d3170a08f8a12/592d2c2113d1`；manifest完整=True；已审查fit artifact 100份、共享参数对 20；不一致 0项。

|真值|方法|N/Q|F1₃|AP₃|recall₃|FP₃|
|---|---|---|---|---|---|---|
|含三元|oracle_uniform|10/10|0.551|0.648|0.454|5.400|
|含三元|oracle_heterogeneous|10/10|0.837|0.925|0.797|3.300|
|含三元|estimated_uniform|10/3|0.579|0.635|0.737|26.200|
|含三元|estimated_degree|10/0|0.648|0.735|0.561|5.500|
|含三元|estimated_block|10/0|0.365|0.354|0.336|15.700|
|含三元|estimated_degree_block|10/0|0.400|0.515|0.292|4.700|
|含三元|local_estimated_degree_block|10/0|0.378|0.457|0.308|9.400|
|含三元|klmdl|10/10|0.000|NA|0.000|0.000|
|纯二元|oracle_uniform|10/10|0.000|NA|NA|9.200|
|纯二元|oracle_heterogeneous|10/10|0.000|NA|NA|2.000|
|纯二元|estimated_uniform|10/2|0.000|NA|NA|32.000|
|纯二元|estimated_degree|10/0|0.000|NA|NA|6.100|
|纯二元|estimated_block|10/0|0.000|NA|NA|19.500|
|纯二元|estimated_degree_block|10/0|0.000|NA|NA|4.000|
|纯二元|local_estimated_degree_block|10/0|0.000|NA|NA|5.600|
|纯二元|klmdl|10/10|NA|NA|NA|0.000|

按真实社区评价：within=三个节点同社区，cross=三个不同社区，mixed=恰好两个社区。AP使用各类型完整候选宇宙，未枚举的大量零分负例由精确组合计数纳入；没有通过均衡负例抽样抬高AP。下表先对每个网络计算指标，再对有定义网络平均；组内真实三元边可能很少，类型之间不视为独立重复。

|真值|方法|类型|网络|mean true3|F1₃|AP₃|recall₃|FP₃|
|---|---|---|---|---|---|---|---|---|
|含三元|oracle_uniform|within|10|1.300|0.086|0.319|0.190|3.800|
|含三元|oracle_uniform|cross|10|14.000|0.654|0.899|0.508|0.200|
|含三元|oracle_uniform|mixed|10|16.600|0.546|0.696|0.422|1.400|
|含三元|oracle_heterogeneous|within|10|1.300|0.405|0.673|0.357|0.100|
|含三元|oracle_heterogeneous|cross|10|14.000|0.879|0.952|0.858|1.200|
|含三元|oracle_heterogeneous|mixed|10|16.600|0.809|0.911|0.771|2.000|
|含三元|estimated_uniform|within|10|1.300|0.134|0.268|0.881|13.000|
|含三元|estimated_uniform|cross|10|14.000|0.769|0.888|0.745|2.600|
|含三元|estimated_uniform|mixed|10|16.600|0.608|0.684|0.728|10.600|
|含三元|estimated_degree|within|10|1.300|0.182|0.378|0.476|3.600|
|含三元|estimated_degree|cross|10|14.000|0.716|0.921|0.577|0.300|
|含三元|estimated_degree|mixed|10|16.600|0.654|0.807|0.544|1.600|
|含三元|estimated_block|within|10|1.300|0.064|0.105|0.143|5.900|
|含三元|estimated_block|cross|10|14.000|0.513|0.662|0.431|2.900|
|含三元|estimated_block|mixed|10|16.600|0.311|0.341|0.267|6.900|
|含三元|estimated_degree_block|within|10|1.300|0.135|0.215|0.238|2.800|
|含三元|estimated_degree_block|cross|10|14.000|0.461|0.817|0.326|0.500|
|含三元|estimated_degree_block|mixed|10|16.600|0.369|0.550|0.259|1.400|
|含三元|local_estimated_degree_block|within|10|1.300|0.093|0.221|0.238|4.900|
|含三元|local_estimated_degree_block|cross|10|14.000|0.447|0.760|0.333|1.300|
|含三元|local_estimated_degree_block|mixed|10|16.600|0.366|0.502|0.283|3.200|
|含三元|klmdl|within|10|1.300|0.000|NA|0.000|0.000|
|含三元|klmdl|cross|10|14.000|0.000|NA|0.000|0.000|
|含三元|klmdl|mixed|10|16.600|0.000|NA|0.000|0.000|
|纯二元|oracle_uniform|within|10|0.000|0.000|NA|NA|5.600|
|纯二元|oracle_uniform|cross|10|0.000|0.000|NA|NA|0.800|
|纯二元|oracle_uniform|mixed|10|0.000|0.000|NA|NA|2.800|
|纯二元|oracle_heterogeneous|within|10|0.000|0.000|NA|NA|0.100|
|纯二元|oracle_heterogeneous|cross|10|0.000|0.000|NA|NA|0.300|
|纯二元|oracle_heterogeneous|mixed|10|0.000|0.000|NA|NA|1.600|
|纯二元|estimated_uniform|within|10|0.000|0.000|NA|NA|16.800|
|纯二元|estimated_uniform|cross|10|0.000|0.000|NA|NA|2.600|
|纯二元|estimated_uniform|mixed|10|0.000|0.000|NA|NA|12.600|
|纯二元|estimated_degree|within|10|0.000|0.000|NA|NA|4.500|
|纯二元|estimated_degree|cross|10|0.000|0.000|NA|NA|0.200|
|纯二元|estimated_degree|mixed|10|0.000|0.000|NA|NA|1.400|
|纯二元|estimated_block|within|10|0.000|0.000|NA|NA|7.800|
|纯二元|estimated_block|cross|10|0.000|0.000|NA|NA|2.800|
|纯二元|estimated_block|mixed|10|0.000|0.000|NA|NA|8.900|
|纯二元|estimated_degree_block|within|10|0.000|0.000|NA|NA|2.200|
|纯二元|estimated_degree_block|cross|10|0.000|0.000|NA|NA|0.100|
|纯二元|estimated_degree_block|mixed|10|0.000|0.000|NA|NA|1.700|
|纯二元|local_estimated_degree_block|within|10|0.000|0.000|NA|NA|3.300|
|纯二元|local_estimated_degree_block|cross|10|0.000|0.000|NA|NA|0.100|
|纯二元|local_estimated_degree_block|mixed|10|0.000|0.000|NA|NA|2.200|
|纯二元|klmdl|within|10|0.000|NA|NA|NA|0.000|
|纯二元|klmdl|cross|10|0.000|NA|NA|NA|0.000|
|纯二元|klmdl|mixed|10|0.000|NA|NA|NA|0.000|

社区扩展完整汇总与逐网络类型指标另存 `continuation_e3_community_summary.csv`、`continuation_e3_community_strata.csv`；部分manifest若尚未完成，不对其部分样本下最终结论。

## E4 先验消融的拟合完整性快照

此处仅报告固定/学习π的实际参数与完整性；性能及初始化分布的完整分析由独立E4报告提供，不将同一批数据当作第二份独立证据。

|方法|真值|fit数|learn π|π₃ min/median/max|完成声明初始化数|fit状态|
|---|---|---|---|---|---|---|
|estimated_degree_block_fixed_init_greedy|含三元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_fixed_init_greedy|纯二元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_fixed_init_no_high|含三元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_fixed_init_no_high|纯二元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_fixed_init_prior|含三元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_fixed_init_prior|纯二元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_fixed_multistart|含三元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_fixed_multistart|纯二元|10|False|[0.0008503401360544217, 0.0008503401360544217, 0.0008503401360544217]|10|{'max_iterations': 10}|
|estimated_degree_block_learn_pi_strength0p1|含三元|10|True|[1e-08, 1e-08, 0.00011960235242299386]|10|{'engineering_converged': 8, 'max_iterations': 2}|
|estimated_degree_block_learn_pi_strength0p1|纯二元|10|True|[1e-08, 1e-08, 1e-08]|10|{'engineering_converged': 10}|
|estimated_degree_block_learn_pi_strength1|含三元|10|True|[1e-08, 1e-08, 0.00020333060492770075]|10|{'engineering_converged': 6, 'max_iterations': 4}|
|estimated_degree_block_learn_pi_strength1|纯二元|10|True|[1e-08, 1e-08, 1e-08]|10|{'engineering_converged': 10}|
|estimated_degree_block_learn_pi_strength10|含三元|10|True|[0.00034686138045961, 0.00038953377128643404, 0.0004965516774252367]|10|{'max_iterations': 10}|
|estimated_degree_block_learn_pi_strength10|纯二元|10|True|[0.00030088015817335284, 0.0003275280630142228, 0.0004110195165508005]|10|{'max_iterations': 10}|

低强度Beta先验可使bounded MAP的π降到1e-8，进而在0.5工作点输出空三元集合；这说明先验收缩和背景–高阶解释之间的竞争，不能仅凭纯二元FP下降宣称识别更好。所有learn_pi更新的分母检查以C(n,3)为准。

## 同一原始数据的独立计算核对

eval agent独立计算的社区full-universe 480行，与本报告按(instance_id,method,type)一对一匹配；TP/FP/FN、true_count、universe_size、F1/AP/recall点值最大绝对差0（容差1e-10）。核对记录为 `continuation_analysis_checkpoint_available/community_independent_crosscheck.json`。这只是同一批原始结果的复算检查，不增加独立网络数，也不视为两份独立实验证据。
