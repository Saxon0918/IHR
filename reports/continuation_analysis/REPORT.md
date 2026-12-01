# IHR continuation：实际运行与证据汇总

本报告仅汇总具有完整run_manifest的用户授权探索性continuation。旧Oracle No-go保持原状，
没有把授权继续工作解释为原门槛通过。尚未完成的run不从partial记录生成最终数值。

当前纳入7个完整run：计划方法执行1664，已完成返回指标1637，工程质量接受1067。
方法完成率与质量接受率分开；计划网络/观测实例不等于相互独立的超图数。

本轮默认主模型是预先固定公共pi、0.5主决策的estimated_degree_block及其同参数M4对照；
learn-pi/强度/单初始化属于并列探索配置，不根据这些测试成绩替换默认主结果。
所有结果仍是用户授权后的探索性继续，不能改称原门槛通过后的独立确认实验。

## 运行与质量覆盖

|run|方法|计划/记录|完成/质量接受|状态计数|
|---|---|---:|---:|---|
|e2/4913ce2fe0c33f76/592d2c2113d1|triangles_residual|40/40|40/40|{"ok": 40}|
|e2/4913ce2fe0c33f76/592d2c2113d1|estimated_uniform|40/40|40/36|{"ok": 40}|
|e2/4913ce2fe0c33f76/592d2c2113d1|estimated_degree_block|40/40|40/29|{"ok": 40}|
|e2/4913ce2fe0c33f76/592d2c2113d1|local_estimated_degree_block|40/40|40/29|{"ok": 40}|
|e2/4913ce2fe0c33f76/592d2c2113d1|klmdl|40/40|40/40|{"ok": 40}|
|e3/855d3170a08f8a12/592d2c2113d1|oracle_uniform|20/20|20/20|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|oracle_heterogeneous|20/20|20/20|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_uniform|20/20|20/5|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_degree|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_block|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|estimated_degree_block|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|local_estimated_degree_block|20/20|20/0|{"ok": 20}|
|e3/855d3170a08f8a12/592d2c2113d1|klmdl|20/20|20/20|{"ok": 20}|
|e3/864f806cf9cffdd0/592d2c2113d1|oracle_uniform|80/80|80/80|{"ok": 80}|
|e3/864f806cf9cffdd0/592d2c2113d1|oracle_heterogeneous|80/80|80/80|{"ok": 80}|
|e3/864f806cf9cffdd0/592d2c2113d1|estimated_uniform|80/80|80/43|{"ok": 80}|
|e3/864f806cf9cffdd0/592d2c2113d1|estimated_degree|80/80|80/18|{"ok": 80}|
|e3/864f806cf9cffdd0/592d2c2113d1|estimated_block|80/80|80/18|{"ok": 80}|
|e3/864f806cf9cffdd0/592d2c2113d1|estimated_degree_block|80/80|80/18|{"ok": 80}|
|e3/864f806cf9cffdd0/592d2c2113d1|local_estimated_degree_block|80/80|80/18|{"ok": 80}|
|e3/864f806cf9cffdd0/592d2c2113d1|klmdl|80/80|80/80|{"ok": 80}|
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
|e6/ab6a5e15269506d8/592d2c2113d1|triangles_residual|12/12|12/12|{"ok": 12}|
|e6/ab6a5e15269506d8/592d2c2113d1|klmdl|12/12|12/12|{"ok": 12}|
|e6/ab6a5e15269506d8/592d2c2113d1|estimated_uniform|12/12|9/9|{"ok": 9, "skipped": 3}|
|e6/ab6a5e15269506d8/592d2c2113d1|estimated_degree|12/12|9/7|{"ok": 9, "skipped": 3}|
|e6/ab6a5e15269506d8/592d2c2113d1|estimated_degree_block|12/12|9/4|{"ok": 9, "skipped": 3}|

## 预声明的主要配对差值

下表方向为left−right，按同一网络配对；CI为2000次网络级percentile bootstrap。
正对照列F1₃，纯二元列FP₃。所有AP、recall、风险及质量范围见paired_differences.csv。
quality范围使用两方法均符合质量规则的交集，不能与另一方法全体样本混比；筛选后可能更容易。

|run/条件|范围|left − right|指标|差值 [95%CI] (有定义配对n)|
|---|---|---|---|---|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S3|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.473 [-0.527,-0.421] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S3|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|-0.462 [-0.522,-0.397] (n=8)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S3|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|-0.010 [-0.028,0.008] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S3|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|-0.008 [-0.031,0.012] (n=8)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S3|all_completed|estimated_uniform − triangles_residual|f1_3|0.029 [0.018,0.043] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S3|quality_no_warning|estimated_uniform − triangles_residual|f1_3|0.029 [0.018,0.043] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S2|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.490 [-0.522,-0.456] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S2|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|-0.470 [-0.508,-0.428] (n=7)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S2|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|-0.080 [-0.118,-0.048] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S2|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|-0.056 [-0.086,-0.029] (n=7)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S2|all_completed|estimated_uniform − triangles_residual|f1_3|-0.124 [-0.164,-0.092] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S2|quality_no_warning|estimated_uniform − triangles_residual|f1_3|-0.127 [-0.174,-0.090] (n=8)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S4|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.287 [-0.329,-0.240] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S4|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|-0.325 [-0.384,-0.240] (n=4)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S4|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|0.009 [-0.004,0.020] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S4|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|-0.002 [-0.030,0.024] (n=4)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S4|all_completed|estimated_uniform − triangles_residual|f1_3|0.061 [0.045,0.078] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S4|quality_no_warning|estimated_uniform − triangles_residual|f1_3|0.055 [0.037,0.074] (n=8)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S1|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.414 [-0.467,-0.366] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S1|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|-0.414 [-0.467,-0.366] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S1|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|0.011 [-0.003,0.028] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S1|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|0.011 [-0.003,0.028] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S1|all_completed|estimated_uniform − triangles_residual|f1_3|0.046 [0.025,0.069] (n=10)|
|e2/4913ce2fe0c33f76/592d2c2113d1: n=100,stress=S1|quality_no_warning|estimated_uniform − triangles_residual|f1_3|0.046 [0.025,0.069] (n=10)|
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
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.000 [0.000,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.000 [0.000,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|all_completed|estimated_degree_block − estimated_uniform|f1_3|0.026 [-0.038,0.084] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|-0.052 [-0.089,-0.018] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|all_completed|estimated_degree − estimated_uniform|f1_3|0.093 [0.012,0.176] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|quality_no_warning|estimated_degree − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|all_completed|estimated_block − estimated_uniform|f1_3|0.061 [0.028,0.087] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=False|quality_no_warning|estimated_block − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|all_completed|oracle_heterogeneous − oracle_uniform|fp_3|0.000 [0.000,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|quality_no_warning|oracle_heterogeneous − oracle_uniform|fp_3|0.000 [0.000,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|all_completed|estimated_degree_block − estimated_uniform|fp_3|-5.000 [-6.400,-3.500] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|quality_no_warning|estimated_degree_block − estimated_uniform|fp_3|-4.286 [-5.857,-2.857] (n=7)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|all_completed|estimated_degree_block − local_estimated_degree_block|fp_3|-0.800 [-1.603,-0.200] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|quality_no_warning|estimated_degree_block − local_estimated_degree_block|fp_3|-0.571 [-0.857,-0.143] (n=7)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|all_completed|estimated_degree − estimated_uniform|fp_3|-2.500 [-3.900,-1.400] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|quality_no_warning|estimated_degree − estimated_uniform|fp_3|-1.714 [-2.571,-1.000] (n=7)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|all_completed|estimated_block − estimated_uniform|fp_3|-3.600 [-5.000,-2.200] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=0.0,pure=True|quality_no_warning|estimated_block − estimated_uniform|fp_3|-2.714 [-4.143,-1.286] (n=7)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|oracle_heterogeneous − oracle_uniform|fp_3|0.900 [0.600,1.200] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|oracle_heterogeneous − oracle_uniform|fp_3|0.900 [0.600,1.200] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block − estimated_uniform|fp_3|-11.800 [-14.100,-9.100] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block − estimated_uniform|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree_block − local_estimated_degree_block|fp_3|-1.100 [-2.400,-0.198] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block − local_estimated_degree_block|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_degree − estimated_uniform|fp_3|-11.700 [-13.700,-9.498] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_degree − estimated_uniform|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|all_completed|estimated_block − estimated_uniform|fp_3|-4.300 [-6.900,-1.800] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=True|quality_no_warning|estimated_block − estimated_uniform|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.284 [0.234,0.340] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.284 [0.234,0.340] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.223 [-0.318,-0.142] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|-0.005 [-0.028,0.014] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|all_completed|estimated_degree − estimated_uniform|f1_3|0.149 [0.073,0.225] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|quality_no_warning|estimated_degree − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|all_completed|estimated_block − estimated_uniform|f1_3|-0.274 [-0.337,-0.223] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=False|quality_no_warning|estimated_block − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|all_completed|oracle_heterogeneous − oracle_uniform|fp_3|-0.300 [-1.100,0.400] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|quality_no_warning|oracle_heterogeneous − oracle_uniform|fp_3|-0.300 [-1.100,0.400] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|all_completed|estimated_degree_block − estimated_uniform|fp_3|-32.500 [-37.500,-27.600] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block − estimated_uniform|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|all_completed|estimated_degree_block − local_estimated_degree_block|fp_3|0.000 [0.000,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|quality_no_warning|estimated_degree_block − local_estimated_degree_block|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|all_completed|estimated_degree − estimated_uniform|fp_3|-32.100 [-37.000,-26.900] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|quality_no_warning|estimated_degree − estimated_uniform|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|all_completed|estimated_block − estimated_uniform|fp_3|-14.200 [-17.200,-11.200] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=1.5,pure=True|quality_no_warning|estimated_block − estimated_uniform|fp_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|-0.006 [-0.013,-0.001] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|-0.006 [-0.013,-0.001] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.238 [-0.316,-0.169] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|-0.179 (n=1)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|-0.041 [-0.063,-0.018] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|-0.038 (n=1)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|all_completed|estimated_degree − estimated_uniform|f1_3|-0.083 [-0.172,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|quality_no_warning|estimated_degree − estimated_uniform|f1_3|0.000 (n=1)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|all_completed|estimated_block − estimated_uniform|f1_3|-0.163 [-0.232,-0.094] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=False|quality_no_warning|estimated_block − estimated_uniform|f1_3|0.044 (n=1)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|all_completed|oracle_heterogeneous − oracle_uniform|fp_3|0.000 [0.000,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|quality_no_warning|oracle_heterogeneous − oracle_uniform|fp_3|0.000 [0.000,0.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|all_completed|estimated_degree_block − estimated_uniform|fp_3|-8.400 [-10.600,-6.100] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|quality_no_warning|estimated_degree_block − estimated_uniform|fp_3|-8.400 [-10.600,-6.100] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|all_completed|estimated_degree_block − local_estimated_degree_block|fp_3|-1.200 [-2.000,-0.500] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|quality_no_warning|estimated_degree_block − local_estimated_degree_block|fp_3|-1.200 [-2.000,-0.500] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|all_completed|estimated_degree − estimated_uniform|fp_3|-2.900 [-4.700,-1.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|quality_no_warning|estimated_degree − estimated_uniform|fp_3|-2.900 [-4.700,-1.000] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|all_completed|estimated_block − estimated_uniform|fp_3|-6.100 [-7.900,-4.100] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=100,sigma=0.0,pure=True|quality_no_warning|estimated_block − estimated_uniform|fp_3|-6.100 [-7.900,-4.100] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|oracle_heterogeneous − oracle_uniform|f1_3|0.734 [0.692,0.777] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|oracle_heterogeneous − oracle_uniform|f1_3|0.734 [0.692,0.777] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block − estimated_uniform|f1_3|-0.285 [-0.377,-0.179] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree_block − local_estimated_degree_block|f1_3|0.013 [0.003,0.025] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree_block − local_estimated_degree_block|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_degree − estimated_uniform|f1_3|0.026 [-0.075,0.121] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_degree − estimated_uniform|f1_3|NA|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|all_completed|estimated_block − estimated_uniform|f1_3|-0.311 [-0.382,-0.238] (n=10)|
|e3/864f806cf9cffdd0/592d2c2113d1: n=50,sigma=1.5,pure=False|quality_no_warning|estimated_block − estimated_uniform|f1_3|NA|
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

## 已完成非同源压力：均匀、联合背景与共享local

每类10张n100受控网络，M2=100/M3=30；超边不满足S0独立生成，不套用S0风险界。
下表使用全体完成结果，Q另列，分阶风险是实际ratio-of-sums。

|stress|方法|N/Q|F1₃|recall₃|R₃|R₂|AP₃|
|---|---|---:|---|---|---|---|---|
|S3|triangles_residual|10/10|0.956 [0.944,0.970] (n=10)|1.000 [1.000,1.000] (n=10)|0.093 [0.063,0.120] (n=10)|0.526 [0.515,0.539] (n=10)|NA|
|S3|estimated_uniform|10/10|0.985 [0.975,0.995] (n=10)|0.987 [0.970,1.000] (n=10)|0.030 [0.013,0.050] (n=10)|0.513 [0.501,0.528] (n=10)|0.995 [0.987,0.999] (n=10)|
|S3|estimated_degree_block|10/8|0.512 [0.462,0.558] (n=10)|0.350 [0.307,0.393] (n=10)|0.657 [0.610,0.700] (n=10)|0.442 [0.406,0.476] (n=10)|0.977 [0.963,0.988] (n=10)|
|S3|local_estimated_degree_block|10/8|0.522 [0.477,0.565] (n=10)|0.367 [0.320,0.410] (n=10)|0.660 [0.623,0.697] (n=10)|0.447 [0.409,0.485] (n=10)|0.955 [0.933,0.975] (n=10)|
|S3|klmdl|10/10|0.000 [0.000,0.000] (n=10)|0.000 [0.000,0.000] (n=10)|1.000 [1.000,1.000] (n=10)|0.396 [0.389,0.405] (n=10)|NA|
|S2|triangles_residual|10/10|0.863 [0.845,0.882] (n=10)|1.000 [1.000,1.000] (n=10)|0.320 [0.270,0.367] (n=10)|0.151 [0.137,0.165] (n=10)|NA|
|S2|estimated_uniform|10/8|0.739 [0.692,0.778] (n=10)|0.690 [0.637,0.737] (n=10)|0.483 [0.417,0.567] (n=10)|0.221 [0.187,0.266] (n=10)|0.806 [0.766,0.839] (n=10)|
|S2|estimated_degree_block|10/7|0.249 [0.186,0.313] (n=10)|0.153 [0.110,0.200] (n=10)|0.897 [0.843,0.947] (n=10)|0.629 [0.599,0.658] (n=10)|0.763 [0.729,0.798] (n=10)|
|S2|local_estimated_degree_block|10/7|0.329 [0.255,0.397] (n=10)|0.220 [0.163,0.267] (n=10)|0.867 [0.807,0.923] (n=10)|0.602 [0.567,0.638] (n=10)|0.753 [0.718,0.788] (n=10)|
|S2|klmdl|10/10|0.000 [0.000,0.000] (n=10)|0.000 [0.000,0.000] (n=10)|1.000 [1.000,1.000] (n=10)|0.654 [0.600,0.703] (n=10)|NA|
|S4|triangles_residual|10/10|0.715 [0.698,0.731] (n=10)|1.000 [1.000,1.000] (n=10)|0.800 [0.740,0.870] (n=10)|0.547 [0.528,0.564] (n=10)|NA|
|S4|estimated_uniform|10/8|0.776 [0.770,0.783] (n=10)|0.990 [0.977,1.000] (n=10)|0.570 [0.553,0.587] (n=10)|0.506 [0.495,0.516] (n=10)|0.667 [0.642,0.692] (n=10)|
|S4|estimated_degree_block|10/4|0.490 [0.447,0.534] (n=10)|0.387 [0.353,0.423] (n=10)|0.807 [0.733,0.873] (n=10)|0.703 [0.632,0.770] (n=10)|0.668 [0.629,0.711] (n=10)|
|S4|local_estimated_degree_block|10/4|0.480 [0.442,0.521] (n=10)|0.393 [0.363,0.427] (n=10)|0.857 [0.770,0.943] (n=10)|0.711 [0.637,0.786] (n=10)|0.650 [0.611,0.691] (n=10)|
|S4|klmdl|10/10|0.000 [0.000,0.000] (n=10)|0.000 [0.000,0.000] (n=10)|1.000 [1.000,1.000] (n=10)|0.876 [0.861,0.889] (n=10)|NA|
|S1|triangles_residual|10/10|0.883 [0.855,0.906] (n=10)|1.000 [1.000,1.000] (n=10)|0.270 [0.210,0.343] (n=10)|0.140 [0.110,0.174] (n=10)|NA|
|S1|estimated_uniform|10/10|0.929 [0.909,0.949] (n=10)|0.977 [0.960,0.993] (n=10)|0.150 [0.103,0.197] (n=10)|0.116 [0.086,0.147] (n=10)|0.967 [0.947,0.986] (n=10)|
|S1|estimated_degree_block|10/10|0.516 [0.473,0.561] (n=10)|0.363 [0.317,0.410] (n=10)|0.670 [0.633,0.703] (n=10)|0.595 [0.572,0.619] (n=10)|0.901 [0.874,0.928] (n=10)|
|S1|local_estimated_degree_block|10/10|0.505 [0.463,0.544] (n=10)|0.370 [0.323,0.413] (n=10)|0.713 [0.673,0.753] (n=10)|0.591 [0.562,0.620] (n=10)|0.863 [0.813,0.902] (n=10)|
|S1|klmdl|10/10|0.000 [0.000,0.000] (n=10)|0.000 [0.000,0.000] (n=10)|1.000 [1.000,1.000] (n=10)|0.877 [0.866,0.885] (n=10)|NA|

复杂背景可能将高阶投影吸收到二元解释中；这些负结果不能被旧固定参数Oracle表现替代。
M4/M5参数相同但集合与排序目标不同，AP略好不自动意味着0.5决策的F1/recall更好。

## 已完成噪声：候选可达性与实际风险

枚举更多候选不等于恢复更多真边。下表为所有完成网络，soft与hard比较具有相同额外rho/pi信息，
soft还使用已知s/f；跨通道数据共用H。候选召回基于真实枚举支持，未用非零score键替代。

|n|s/ratio|方法|N/Q|candidate recall₃|R₃归一化|F1₃|
|---:|---|---|---:|---|---|---|
|100|0.8/0.0|oracle_heterogeneous_hard|10/9|0.542 [0.502,0.583] (n=10)|0.625 [0.564,0.679] (n=10)|0.592 [0.549,0.641] (n=10)|
|100|0.8/0.0|oracle_heterogeneous|10/9|0.897 [0.865,0.929] (n=10)|0.615 [0.548,0.670] (n=10)|0.607 [0.564,0.666] (n=10)|
|100|0.8/0.0|oracle_uniform|10/10|0.897 [0.866,0.928] (n=10)|0.799 [0.752,0.838] (n=10)|0.341 [0.281,0.403] (n=10)|
|50|0.9/0.0|oracle_heterogeneous_hard|10/10|0.718 [0.640,0.798] (n=10)|0.634 [0.503,0.766] (n=10)|0.590 [0.493,0.686] (n=10)|
|50|0.9/0.0|oracle_heterogeneous|10/10|0.988 [0.971,1.000] (n=10)|0.627 [0.485,0.779] (n=10)|0.589 [0.473,0.697] (n=10)|
|50|0.9/0.0|oracle_uniform|10/10|0.988 [0.971,1.000] (n=10)|1.000 [1.000,1.000] (n=10)|0.000 [0.000,0.000] (n=10)|
|100|0.9/0.0|oracle_heterogeneous_hard|10/9|0.724 [0.687,0.763] (n=10)|0.480 [0.430,0.526] (n=10)|0.710 [0.675,0.746] (n=10)|
|100|0.9/0.0|oracle_heterogeneous|10/10|0.957 [0.941,0.972] (n=10)|0.464 [0.419,0.509] (n=10)|0.723 [0.685,0.758] (n=10)|
|100|0.9/0.0|oracle_uniform|10/10|0.957 [0.941,0.971] (n=10)|0.740 [0.704,0.774] (n=10)|0.421 [0.373,0.468] (n=10)|
|100|0.9/0.1|oracle_heterogeneous_hard|10/10|0.724 [0.688,0.765] (n=10)|0.572 [0.515,0.626] (n=10)|0.671 [0.636,0.706] (n=10)|
|100|0.9/0.1|oracle_heterogeneous|10/10|0.957 [0.941,0.970] (n=10)|0.559 [0.512,0.604] (n=10)|0.652 [0.621,0.687] (n=10)|
|100|0.9/0.1|oracle_uniform|10/10|0.957 [0.940,0.971] (n=10)|0.941 [0.914,0.967] (n=10)|0.115 [0.066,0.166] (n=10)|
|100|1.0/0.0|oracle_heterogeneous_hard|10/10|1.000 [1.000,1.000] (n=10)|0.273 [0.218,0.334] (n=10)|0.854 [0.819,0.883] (n=10)|
|100|1.0/0.0|oracle_heterogeneous|10/10|1.000 [1.000,1.000] (n=10)|0.273 [0.218,0.332] (n=10)|0.855 [0.822,0.884] (n=10)|
|100|1.0/0.0|oracle_uniform|10/10|1.000 [1.000,1.000] (n=10)|0.628 [0.561,0.678] (n=10)|0.565 [0.518,0.624] (n=10)|
|50|1.0/0.0|oracle_heterogeneous_hard|10/10|1.000 [1.000,1.000] (n=10)|0.464 [0.400,0.531] (n=10)|0.727 [0.684,0.771] (n=10)|
|50|1.0/0.0|oracle_heterogeneous|10/10|1.000 [1.000,1.000] (n=10)|0.451 [0.387,0.517] (n=10)|0.734 [0.690,0.775] (n=10)|
|50|1.0/0.0|oracle_uniform|10/10|1.000 [1.000,1.000] (n=10)|1.000 [1.000,1.000] (n=10)|0.000 [0.000,0.000] (n=10)|
|50|0.9/0.1|oracle_heterogeneous_hard|10/10|0.718 [0.637,0.796] (n=10)|0.791 [0.629,0.951] (n=10)|0.534 [0.435,0.636] (n=10)|
|50|0.9/0.1|oracle_heterogeneous|10/10|0.988 [0.971,1.000] (n=10)|0.712 [0.592,0.838] (n=10)|0.528 [0.439,0.614] (n=10)|
|50|0.9/0.1|oracle_uniform|10/10|0.988 [0.971,1.000] (n=10)|1.000 [1.000,1.000] (n=10)|0.000 [0.000,0.000] (n=10)|
|50|0.8/0.0|oracle_heterogeneous_hard|10/10|0.526 [0.446,0.618] (n=10)|0.719 [0.626,0.804] (n=10)|0.503 [0.423,0.587] (n=10)|
|50|0.8/0.0|oracle_heterogeneous|10/10|0.916 [0.870,0.963] (n=10)|0.712 [0.644,0.774] (n=10)|0.505 [0.438,0.571] (n=10)|
|50|0.8/0.0|oracle_uniform|10/10|0.916 [0.869,0.964] (n=10)|1.000 [1.000,1.000] (n=10)|0.000 [0.000,0.000] (n=10)|

## 已完成消融：恢复、误报与实际pi

下表保留所有完成运行。pi区间是各网络最终拟合值的min/max，不是后验可信区间。
FP减少需要与正对照recall/AP一起解释；学习pi收缩到数值下界后的空预测不单独视为胜利。

|pure|variant|N/Q|F1₃|AP₃|recall₃|mean FP₃|final pi₃均值 [min,max]|
|---|---|---:|---|---|---|---|---|
|True|fixed_multistart|10/0|0.000 [0.000,0.000] (n=5)|NA|NA|0.700 [0.300,1.200] (n=10)|0.00085 [0.00085,0.00085]|
|True|learn_pi_strength0p1|10/1|NA|NA|NA|0.000 [0.000,0.000] (n=10)|1e-08 [1e-08,1e-08]|
|True|learn_pi_strength1|10/1|NA|NA|NA|0.000 [0.000,0.000] (n=10)|1e-08 [1e-08,1e-08]|
|True|learn_pi_strength10|10/0|0.000 [0.000,0.000] (n=4)|NA|NA|0.500 [0.100,1.000] (n=10)|0.000334 [0.000301,0.000411]|
|True|fixed_init_no_high|10/0|0.000 [0.000,0.000] (n=5)|NA|NA|0.700 [0.200,1.200] (n=10)|0.00085 [0.00085,0.00085]|
|True|fixed_init_greedy|10/0|0.000 [0.000,0.000] (n=5)|NA|NA|0.700 [0.200,1.200] (n=10)|0.00085 [0.00085,0.00085]|
|True|fixed_init_prior|10/0|0.000 [0.000,0.000] (n=5)|NA|NA|0.800 [0.298,1.402] (n=10)|0.00085 [0.00085,0.00085]|
|False|fixed_multistart|10/0|0.268 [0.202,0.337] (n=10)|0.471 [0.380,0.556] (n=10)|0.161 [0.113,0.209] (n=10)|0.100 [0.000,0.300] (n=10)|0.00085 [0.00085,0.00085]|
|False|learn_pi_strength0p1|10/4|0.049 [0.000,0.121] (n=10)|0.221 [0.105,0.359] (n=10)|0.028 [0.000,0.069] (n=10)|0.000 [0.000,0.000] (n=10)|1.96e-05 [1e-08,0.00012]|
|False|learn_pi_strength1|10/0|0.059 [0.000,0.126] (n=10)|0.249 [0.113,0.404] (n=10)|0.034 [0.005,0.070] (n=10)|0.000 [0.000,0.000] (n=10)|4.09e-05 [1e-08,0.000203]|
|False|learn_pi_strength10|10/0|0.170 [0.088,0.261] (n=10)|0.473 [0.389,0.556] (n=10)|0.100 [0.050,0.156] (n=10)|0.000 [0.000,0.000] (n=10)|0.000402 [0.000347,0.000497]|
|False|fixed_init_no_high|10/0|0.268 [0.199,0.336] (n=10)|0.473 [0.383,0.556] (n=10)|0.161 [0.114,0.209] (n=10)|0.100 [0.000,0.300] (n=10)|0.00085 [0.00085,0.00085]|
|False|fixed_init_greedy|10/0|0.268 [0.201,0.340] (n=10)|0.478 [0.389,0.561] (n=10)|0.161 [0.116,0.212] (n=10)|0.100 [0.000,0.300] (n=10)|0.00085 [0.00085,0.00085]|
|False|fixed_init_prior|10/0|0.268 [0.200,0.341] (n=10)|0.473 [0.385,0.557] (n=10)|0.161 [0.115,0.211] (n=10)|0.100 [0.000,0.300] (n=10)|0.00085 [0.00085,0.00085]|

本条件固定pi的多初始化与三个单初始化平均F1₃均为0.268，recall₃均为0.161。
AP可有小的采样差异。这说明本次固定pi工作点的集合表现没有因更多初始化改善，
不证明后验唯一、所有初始化均达全局最优或其他数据上初始化无关。

## 已完成规模运行：实际时间与覆盖

下表每规模计划3个网络；完成时间为实际wall秒中位数[min,max]，没有用跳过/超时补0。
预flight是分配前的估计内存保护，不是一次实际OOM；它也不是强制运行期RSS上限。

|n|方法|计划/完成/Q|实际完成wall秒|状态|
|---:|---|---:|---|---|
|100|triangles_residual|3/3/3|0.006 [0.006,0.007]|{'ok': 3}|
|100|klmdl|3/3/3|0.772 [0.736,0.834]|{'ok': 3}|
|100|estimated_uniform|3/3/3|1.147 [0.992,1.149]|{'ok': 3}|
|100|estimated_degree|3/3/3|3.319 [2.900,3.344]|{'ok': 3}|
|100|estimated_degree_block|3/3/1|3.657 [2.499,3.767]|{'ok': 3}|
|300|triangles_residual|3/3/3|0.008 [0.008,0.010]|{'ok': 3}|
|300|klmdl|3/3/3|0.781 [0.765,1.130]|{'ok': 3}|
|300|estimated_uniform|3/3/3|6.875 [6.669,8.288]|{'ok': 3}|
|300|estimated_degree|3/3/3|19.590 [18.758,20.979]|{'ok': 3}|
|300|estimated_degree_block|3/3/3|24.592 [23.960,26.878]|{'ok': 3}|
|1000|triangles_residual|3/3/3|0.030 [0.030,0.050]|{'ok': 3}|
|1000|klmdl|3/3/3|1.116 [0.893,1.263]|{'ok': 3}|
|1000|estimated_uniform|3/3/3|84.102 [82.004,87.227]|{'ok': 3}|
|1000|estimated_degree|3/3/1|134.645 [134.306,135.963]|{'ok': 3}|
|1000|estimated_degree_block|3/3/0|134.573 [134.555,134.959]|{'ok': 3}|
|3000|triangles_residual|3/3/3|0.185 [0.176,0.194]|{'ok': 3}|
|3000|klmdl|3/3/3|1.416 [1.046,2.392]|{'ok': 3}|
|3000|estimated_uniform|3/0/0|NA|{'skipped': 3}|
|3000|estimated_degree|3/0/0|NA|{'skipped': 3}|
|3000|estimated_degree_block|3/0/0|NA|{'skipped': 3}|

## 同图继续与共享拟合核查

与旧E3匹配的图/规范化真值检查行160，对应80个新run–网络组合；不一致0行。
社区扩展使用新的背景机制，不列入旧node-only batch复用检查。新旧比较只在G与H均相同的网络上进行，
仍属于代码/预算变化后的探索性计算比较，不是新的独立holdout，也不能把全部变化单独归于链长度。
M4共享拟合成功返回140行，其中参数hash一致140行。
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
candidate_enumeration/terms_setup/inference字段属于最终posterior，不能堆叠成MCEM全部E-step的wall；
整方法比较使用wall_seconds，background_fit.wall_seconds另列，observed候选预枚举也另有记录。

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
- figure_index.json：25张实际图的PNG/PDF、源CSV、caption与manifest。

本轮结论应按恢复、误报、排序/校准、计算质量和覆盖分别解释；有限实验不证明完整阈值、混合保证或原创性。
