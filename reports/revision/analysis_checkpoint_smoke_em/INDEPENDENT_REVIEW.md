# 已完成smoke与EM的独立复核

本复核只读取保存的原始records、comparison与validation，不启动推断/拟合；Udev和R1dev不在本checkpoint中。它是相同原实验的独立计算核对，不是新实验。分析脚本与独立审计脚本SHA分别记录在analysis.json和independent_raw_audit.json。

R0保存9个full-H参数设定（n3四个、n4四个、n5一个），均完成，最大完整枚举为2^20。R0-07完整EM矩阵与R0-13全方法隔离仍标partial，R0-14由单独测试证据提供；不把该小图核查改写为完整Gate A通过。

60组EM全部返回；每组exact/MCEM实际theta0、pi0及罚项匹配。保存120份fit：exact为42 ok、18 fit_warning；MCEM为8 ok、40 fit_warning、12 sampling_warning。比较级双侧均通过质量规则仅8/60。精确observed objective下降违反0，同一E-step的Q下降违反0。

MCEM−exact观测目标均值，uniform-fixed/unknown为−0.000189/+0.000177；degree-fixed/unknown为−0.000277/−0.013096。未知degree的中位差约7.25e−7而最小差−0.1385，故均值下降由较少困难图拉动，不能称所有图统一失败。41/120条轨迹的最佳proxy状态迭代不同于最佳evidence迭代，反映代理排序差；不能由该计数断定新目标普遍更好。

uniform未知参数的profile-best−exact-EM差最大0.6257、均值0.04508，说明个别图仍存在局部解/有限停止预算问题。profile本身无全局最优证书，固定参数组还可出现约−7.72e−6的小负差，不应裁为零。

R2 smoke 220/220返回：182 no_warning、34 fit_warning、4 sampling_warning，每场景5图。PE00/PE10没有pi，不能把调用完成算成kappa3成功。

sigma=1.5、n100异质阳性中，PE07-D的5/5图选择kappa3=0；null也是5/5=0。阳性candidate LogMAE约0.931（与naive PE00-D相同），旧PE03-D约0.652，Oracle-D约0.510。零null强度不能抵消阳性塌缩，不能宣称全面改进。对应uniform PE07-U在阳性/null的mean kappa3为3.569/2.532，candidate LogMAE约18.81/20.49。MOM-triangle PE05在两组各5/5图均有rho=0而true rho>0，原定义LogMAE为∞；该∞已原样纳入均值及defined/finite/∞分母，未剔除为NA。

均匀阳性mean kappa3：n50 PE04/PE05/PE07-U约1.097/0.756/0.756；n100约1.113/1.054/1.054。5图smoke只描述开发现象，尚不能判定Gate B；后者需要独立预声明n300/1000开发批次。known-pi PE06返回真实kappa3是信息设定，不是未知pi估计成功。

代表图：figures/r0_em_matched_objective.png（PDF同名）以及figures/r2_degree_fd2771a6a4cb_2b5ce0fd.png。两图已实际视觉检查：文字可读、误差条与缺失点保留、PE05的∞另标。CSV包含实际分母与bootstrap种子。
