# IHR continuation：实际运行与证据汇总

本报告仅汇总具有完整run_manifest的用户授权探索性continuation。旧Oracle No-go保持原状，
没有把授权继续工作解释为原门槛通过。尚未完成的run不从partial记录生成最终数值。

当前纳入4个完整run：计划方法执行764，已返回有效执行746，工程质量接受494。
方法完成率与质量接受率分开；计划网络/观测实例不等于相互独立的超图数。

## 运行与质量覆盖

|run|方法|计划/记录|完成/质量接受|状态计数|
|---|---|---:|---:|---|
|e3/855d3170a08f8a12/592d2c2113d1|oracle_uniform|20/20|20/20|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|oracle_heterogeneous|20/20|20/20|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_uniform|20/20|20/5|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_degree|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_block|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_degree_block|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|local_estimated_degree_block|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|klmdl|20/20|20/20|{"ok": 20}|
|e4/0956369113ba3680/592d2c2113d1|oracle_heterogeneous_hard|80/80|80/78|{"ok": 80}|
|e4/0956369113ba3680/592d2c2113d1|oracle_heterogeneous|80/80|80/79|{"ok": 80}|
|e4/0956369113ba3680/592d2c2113d1|oracle_uniform|80/80|80/80|{"ok": 80}|
|e4/0956369113ba3680/592d2c2113d1|klmdl|80/80|80/80|{"ok": 80}|
|e4/86c9429ab0599d89/592d2c2113d1|estimated_degree_block_fixed_multistart|20/20|20/0|{"ok": 20}|
|e4/86c9429ab0599d89/592d2c2113d1|estimated_degree_block_learn_pi_strength0p1|20/20|20/5|{"ok": 20}|
|e4/86c9429ab0599d89/592d2c2113d1|estimated_degree_block_learn_pi_strength1|20/20|20/1|{"ok": 20}|
|e4/86c9429ab0599d89/592d2c2113d1|estimated_degree_block_learn_pi_strength10|20/20|20/0|{"ok": 20}|
|e4/86c9429ab0599d89/592d2c2113d1|estimated_degree_block_fixed_init_no_high|20/20|20/0|{"ok": 20}|
|e4/86c9429ab0599d89/592d2c2113d1|estimated_degree_block_fixed_init_greedy|20/20|20/0|{"ok": 20}|
|e4/86c9429ab0599d89/592d2c2113d1|estimated_degree_block_fixed_init_prior|20/20|20/0|{"ok": 20}|
|e5/31e441706bfd0867/592d2c2113d1|pairwise|18/18|18/18|{"ok": 18}|
|e5/31e441706bfd0867/592d2c2113d1|triangles_residual|18/18|18/18|{"ok": 18}|
|e5/31e441706bfd0867/592d2c2113d1|maximal_cliques|18/18|18/18|{"ok": 18}|
|e5/31e441706bfd0867/592d2c2113d1|estimated_uniform|18/18|18/16|{"ok": 18}|
|e5/31e441706bfd0867/592d2c2113d1|estimated_degree|18/18|18/9|{"ok": 18}|
|e5/31e441706bfd0867/592d2c2113d1|estimated_degree_block|18/18|18/9|{"ok": 18}|
|e5/31e441706bfd0867/592d2c2113d1|klmdl|18/18|18/18|{"ok": 18}|
|e5/31e441706bfd0867/592d2c2113d1|young_2021|18/18|0/0|{"unavailable": 18}|

另有900次已声明方法执行所在的run尚未完成/启动：runs/e3/864f806cf9cffdd0/592d2c2113d1, runs/e6/ab6a5e15269506d8/592d2c2113d1, configs/e2_estimated_continuation.yaml。本次是checkpoint，不能描述为全部continuation已结束。

## 预声明的主要配对差值

下表方向为left−right，按同一网络配对；CI为2000次网络级percentile bootstrap。
正对照列F1₃，纯二元列FP₃。所有AP、recall、风险及质量范围见paired_differences.csv。
quality范围使用两方法均符合质量规则的交集，不能与另一方法全体样本混比；筛选后可能更容易。

|run/条件|范围|left − right|指标|差值 [95%CI] (有定义配对n)|
|---|---|---|---|---|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.287 [0.226,0.344] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.287 [0.226,0.344] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.179 [-0.252,-0.136] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|NA|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|0.022 [0.007,0.034] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|NA|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|all_completed|estimated_degree − estimated_uniform|f1_3|0.069 [0.037,0.102] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|quality_no_warning|estimated_degree − estimated_uniform|f1_3|NA|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|all_completed|estimated_block − estimated_uniform|f1_3|-0.215 [-0.255,-0.185] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=False|quality_no_warning|estimated_block − estimated_uniform|f1_3|NA|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|all_completed|oracle_heterogeneous − oracle_uniform|fp_3|-7.200 [-9.100,-5.400] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|quality_no_warning|oracle_heterogeneous − oracle_uniform|fp_3|-7.200 [-9.100,-5.400] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|all_completed|estimated_degree_block − estimated_uniform|fp_3|-28.000 [-31.100,-25.000] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|quality_no_warning|estimated_degree_block − estimated_uniform|fp_3|NA|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|all_completed|estimated_degree_block − local_estimated_degree_block|fp_3|-1.600 [-2.700,-0.600] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|quality_no_warning|estimated_degree_block − local_estimated_degree_block|fp_3|NA|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|all_completed|estimated_degree − estimated_uniform|fp_3|-25.900 [-28.700,-23.400] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|quality_no_warning|estimated_degree − estimated_uniform|fp_3|NA|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|all_completed|estimated_block − estimated_uniform|fp_3|-12.500 [-15.000,-10.000] (n=10)|
|e3/855d3170a08f8a12/592d2c2113d1: n=100,sigma=1.0,pure=True|quality_no_warning|estimated_block − estimated_uniform|fp_3|NA|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.8,ratio=0.0|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.016 [-0.009,0.038] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.8,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.024 [-0.001,0.045] (n=8)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.8,ratio=0.0|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.266 [0.219,0.319] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.8,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.276 [0.226,0.325] (n=9)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.0|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|-0.001 [-0.020,0.018] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|-0.001 [-0.020,0.018] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.0|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.589 [0.484,0.694] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.589 [0.484,0.694] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.0|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.013 [-0.007,0.033] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.009 [-0.012,0.030] (n=9)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.0|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.302 [0.246,0.347] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.302 [0.246,0.347] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.1|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|-0.018 [-0.039,0.002] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.1|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|-0.018 [-0.039,0.002] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.1|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.537 [0.479,0.597] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=0.9,ratio=0.1|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.537 [0.479,0.597] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=1.0,ratio=0.0|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.001 [-0.004,0.007] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=1.0,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.001 [-0.004,0.007] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=1.0,ratio=0.0|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.290 [0.246,0.335] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=100,sigma=1.5,pure=False,s=1.0,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.290 [0.246,0.335] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=1.0,ratio=0.0|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.006 [0.000,0.015] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=1.0,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.006 [0.000,0.015] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=1.0,ratio=0.0|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.734 [0.687,0.776] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=1.0,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.734 [0.687,0.776] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.1|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|-0.006 [-0.042,0.027] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.1|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|-0.006 [-0.042,0.027] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.1|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.528 [0.447,0.610] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.9,ratio=0.1|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.528 [0.447,0.610] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.8,ratio=0.0|all_completed|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.002 [-0.021,0.031] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.8,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_heterogeneous_hard|f1_3|0.002 [-0.021,0.031] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.8,ratio=0.0|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.505 [0.435,0.572] (n=10)|
|e4/0956369113ba3680/592d2c2113d1: n=50,sigma=1.5,pure=False,s=0.8,ratio=0.0|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.505 [0.435,0.572] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block_learn_pi_strength0p1 − estimated_degree_block_fixed_multistart|fp_3|-0.700 [-1.200,-0.298] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block_learn_pi_strength0p1 − estimated_degree_block_fixed_multistart|fp_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block_learn_pi_strength1 − estimated_degree_block_fixed_multistart|fp_3|-0.700 [-1.200,-0.300] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block_learn_pi_strength1 − estimated_degree_block_fixed_multistart|fp_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block_learn_pi_strength10 − estimated_degree_block_fixed_multistart|fp_3|-0.200 [-0.500,0.000] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block_learn_pi_strength10 − estimated_degree_block_fixed_multistart|fp_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block_fixed_init_no_high − estimated_degree_block_fixed_multistart|fp_3|0.000 [0.000,0.000] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block_fixed_init_no_high − estimated_degree_block_fixed_multistart|fp_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block_fixed_init_greedy − estimated_degree_block_fixed_multistart|fp_3|0.000 [0.000,0.000] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block_fixed_init_greedy − estimated_degree_block_fixed_multistart|fp_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block_fixed_init_prior − estimated_degree_block_fixed_multistart|fp_3|0.100 [0.000,0.300] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block_fixed_init_prior − estimated_degree_block_fixed_multistart|fp_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block_learn_pi_strength0p1 − estimated_degree_block_fixed_multistart|f1_3|-0.218 [-0.262,-0.173] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block_learn_pi_strength0p1 − estimated_degree_block_fixed_multistart|f1_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block_learn_pi_strength1 − estimated_degree_block_fixed_multistart|f1_3|-0.208 [-0.254,-0.164] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block_learn_pi_strength1 − estimated_degree_block_fixed_multistart|f1_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block_learn_pi_strength10 − estimated_degree_block_fixed_multistart|f1_3|-0.097 [-0.171,-0.032] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block_learn_pi_strength10 − estimated_degree_block_fixed_multistart|f1_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block_fixed_init_no_high − estimated_degree_block_fixed_multistart|f1_3|0.000 [0.000,0.000] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block_fixed_init_no_high − estimated_degree_block_fixed_multistart|f1_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block_fixed_init_greedy − estimated_degree_block_fixed_multistart|f1_3|0.000 [0.000,0.000] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block_fixed_init_greedy − estimated_degree_block_fixed_multistart|f1_3|NA|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block_fixed_init_prior − estimated_degree_block_fixed_multistart|f1_3|0.000 [0.000,0.000] (n=10)|
|e4/86c9429ab0599d89/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block_fixed_init_prior − estimated_degree_block_fixed_multistart|f1_3|NA|

## 同图继续与共享拟合核查

与旧E3匹配的图/规范化真值检查行0，对应0个新run–网络组合；不一致0行。
社区扩展使用新的背景机制，不列入旧node-only batch复用检查。新旧比较只在G与H均相同的网络上进行，
仍属于代码/预算变化后的探索性计算比较，不是新的独立holdout，也不能把全部变化单独归于链长度。
M4共享拟合成功返回20行，其中参数hash一致20行。
共享fit来源、rho/pi参数hash、借用耗时和增量local耗时见shared_fit_audit.csv。
共享成本加增量是成本记账，不是实测独立重跑延迟；不能把借用拟合当作从头免费估计。

## 噪声、消融与资源解释

噪声四个通道共享基础H与pair-uniform流，跨通道差值按base_instance_id配对。
候选召回仅对提供实际method_candidates的算法显示；外部算法未公开枚举支持时，旧兼容字段另存legacy，不能假称其真实候选召回。
零Monte Carlo频率候选仍属于已枚举支持；遗漏的真实超边在full指标中保留FN与default0概率损失。
软噪声结果包含已知rho/pi/s/f的Oracle额外信息，不能与graph-only方法混写为公平SOTA排名。

七个消融版本按预声明并列报告，没有用测试F1选择先验或初始化。质量范围中的NA
可能来自outer MCEM未达到工程停止规则，不因最终采样无警告就改写为拟合收敛。

E6每规模只有3网络，图中时间/内存为完成运行的中位数及min/max，非推断CI。
resource skip与timeout留在计划分母；没有把跳过规模画成0秒或把时间上限当成功完成时间。
in-process RSS与KL-MDL child RSS的范围不同，不据此宣称严格的分配内存排名或渐近复杂度。

## 社区与真实数据

社区扩展只有n100、sigma1、K4、gamma2一个设置；真实g只在评价端用于within(1社区)、mixed(2社区)、cross(3社区)。
community_network_strata.csv保留实际TP/FP/FN与full/feasible宇宙数量，community_metric_summary.csv及paired表以网络为单位。
不能把稀少的within正例或单一gamma设置外推为完整社区恢复结论。

E5窗口按各数据集逐项给描述性结果，三算法种子先在同一图内汇总。
同来源窗口共享节点/事件形成相关性，未把6窗口或18次算法随机性当独立网络bootstrap。
详细数据语义和窗口审查应结合e5_real_report，真实共同事件不自动代表不可约物理多体作用。

## 可复查文件

- execution_coverage.csv / execution_records.csv：计划分母、失败/跳过、实际计时与质量。
- primary_metric_summary.csv / metric_summary.csv：主决策及全部决策，分all/quality范围。
- paired_differences.csv：预声明配对、定义数量、派生bootstrap种子与CI。
- old_e3_graph_truth_pairing.csv / old_e3_paired_comparisons.csv：旧batch同图同真值核查。
- shared_fit_audit.csv：M4/M5参数与成本审计。
- community_*：社区类别源计数与网络级结果。
- figure_index.json：13张实际图的PNG/PDF、源CSV、caption与manifest。

本轮结论应按恢复、误报、排序/校准、计算质量和覆盖分别解释；有限实验不证明完整阈值、混合保证或原创性。
