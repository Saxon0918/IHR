# IHR 修订阶段：代码与实际实验报告

日期：2026-12-02。软件版本：0.3.0。此次完成协议要求的首次有界开发：Phase A/B、核心 R2 及经均匀开发诊断后启动的预定度异质开发组。没有执行完整协议矩阵。

实际结果支持均匀模型的共享强度估计，但**不支持当前新度异质估计器优于历史 MCEM**。PE07-D 在两个预定异质阳性条件的全部 40 张图上都选择了零高阶强度，参数误差较历史 PE03-D 更大。因此本阶段停在开发诊断，没有启动 R3 确认或 R4–R7 性能研究。原 E 系列的 `inconclusive_or_no_go` 未改写。

## 实现与理论对应

- `moment_estimation.py`：B2/B3 的 wedge、triangle 矩估计，保存原始矩、越界截断、零强度与退化状态。
- `composite_likelihood.py`：C1 八模式概率、三节点直接/快速目标及梯度；PE00、PE06、PE07、PE08；共享强度、多正初值及独立零模型比较。目标尺度、中心化节点参数、岭罚项与边界均显式保存。
- `parameter_sensitivity.py`：E1 条件 odds 等式、E2 全局界、E3 分量界和 E4 可达上限，含小图精确参考。
- `posterior_decision.py`：从联合状态/样本计算 Bayes Expected-F1，完整扫描预测大小 k，并以穷举集合验证。该实现不等于已经完成 R4 性能实验。
- `revision_em.py`、`revision_sampling.py`：同实际初值/罚项的精确 EM 与 MCEM、完整 evidence、精确分量预算、独立后验采样和稀疏联合诊断样本。
- `revision_validation.py`、`revision_experiments.py`：独立潜变量枚举、图输入与真值隔离、固定种子、版本/产物 hash、逐条状态、断点恢复和阶段门槛。历史 E 系列入口及推断逻辑保持原样。

普通估计器只接收 G 与公共设置；known-pi、Oracle-D 使用显式独立权限。PE00/PE10 不估计 pi，不能将其缺失强度当作成功估计。PE01 的公共固定强度在本批阳性合成图中恰好等于真实生成强度；PE06 使用 known-pi。这些条件与完全未知强度方法分开解释。

另完成均匀 MOM-triangle 与纯 triad 复合似然的等价性证明：在可行内部、无罚项且约束不活跃时，两者共享唯一全局最优；正权重的边/三节点组合目标亦成立。零边界可能相同，上界截断一般不能沿用此结论。它不证明完整图似然的充分性，也不构成原创性声明。见 [证明](uniform_mom_cl_equivalence.md) 和 [理论审计](theory_audit.md)。

## 已运行范围与统计单位

研究源码固定于 commit `97ad2ad5e16256049821db1ac096683b4d1baf25`，source SHA256 为 `2b5ce0fd814d224f228aba08241c729b7aff6dc9212546187bfb7bbdff05b0a1`。研究开始前全套 **284 测试通过**，含 153 项历史测试；原验证证据保存在 [current_source_tests.json](current_source_tests.json)。

| 实际运行 | 图与范围 | 组合/比较记录 | 无质量警告 |
|---|---|---:|---:|
| R0 数学检查 | n3/n4 各 4 参数设置，n5 一设置 | 单独验证报告 | 不适用 |
| R0 EM smoke | n8/10/15 各 5 张图、4 种同初值比较 | 60 对，120 fits | 8 对 |
| R2 smoke | 6 条件各 5 图 | 220 | 182 |
| R1 development | n100，sigma=0/1.5，各 20 图、每图 13 条件 | 520 | 479 |
| R2 uniform development | n50/100/300/1000，阳性/null，各 20 图 | 960 | 891 |
| R2 degree development | n100，阳性 sigma=.5/1.5、null sigma=1.5，各 20 图 | 480 | 371 |
| R1 实际 MCEM overlay | 复用 R1 的 40 图，每图 PE01-U/D | 80 fits + 80 matched posteriors，计 80 组合 | 24 组合 |

共 7 个完整 run，**2,320 条组合/比较记录 = 2,300 条返回结果 + 20 条不适用**；不适用来自异质 R1 乘数 1.4 使 rho>1，未裁剪成合法概率。质量标签为 1,955 no_warning、255 fit_warning、34 sampling_warning、56 fit_or_posterior_warning、20 not_applicable。返回结果不等于收敛或参数准确；完整结果与无警告子集都保留，后者仅是条件性分析。

本阶段共生成 305 张实验 H；overlay 复用其中 R1 的 40 张。R1 的 13 个干预、不同方法、同图重复采样和 EM 的两个 fits 都不是新的独立图。R0 潜变量穷举也不是 Monte Carlo 网络样本。R1 另有 40 次每图 124 状态的稀疏 joint 诊断，不并入主后验记录分母。

R0 的 n5 设置枚举了 2^20 个潜在状态，条件检查受预算限制只覆盖 4 个观测图。关键数学误差上限：C1 2.22e-16、CL 7.11e-15、梯度 1.19e-9、evidence/后验 3.17e-13。完整 EM 20/50 开发/确认设计及全部隔离矩阵未执行，R0 总体标记 partial。60 对 EM 比较无精确目标单调性或 Q 改善违规，但 exact fits 42 无警告/18 拟合警告，MC fits 8 无警告/40 拟合警告/12 采样警告；120 条轨迹中 41 条的最佳 proxy/evidence 迭代不同，均匀 profile 最佳值与 EM 最大差 .6257。profile 只是 best-found，没有全局证书。

## 参数估计结果

均匀阳性组中，PE05 在 n300/n1000 的 kappa3 平均偏差分别为 −.08762/−.01069，RMSE 为 .13370/.04692；PE04 的 RMSE 为 .37358/.18319。PE05 的 null 平均强度为 .01496/.00596，精确选择零的数量为 11/20、9/20。PE07-U 几乎与 PE05 相同，符合上述理论等价性，不能视作两种独立原则的重复验证。[Gate B 开发诊断](gate_b_development.json) 支持启动预定度异质开发组，不代表一致性证明或结构恢复成功。

度异质阳性组的结果相反。下面为每条件 20 张图、保留所有质量警告的平均值，误差越低越好。

| 方法 | candidate LogMAE，sigma=.5 | candidate LogMAE，sigma=1.5 |
|---|---:|---:|
| PE01-D（公共固定 pi） | .5625 | .6271 |
| PE03-D（历史未知 pi） | .6303 | .6452 |
| PE06-D（known-pi） | .5684 | .7780 |
| PE07-D（新 triad CL） | .6837 | .9267 |
| PE10-D（Oracle-D） | .4330 | .5349 |

PE07-D 在 40/40 阳性及 20/20 null 图中选择 kappa3=0。相对 PE03-D 的逐图配对差及图级 bootstrap 95% CI 为：

| 条件 | LogMAE 差（PE07-D−PE03-D） | kappa3 MAE 差 |
|---|---:|---:|
| sigma=.5 | +.05337 [.03061, .07760] | +.35566 [.24553, .47374] |
| sigma=1.5 | +.28158 [.24846, .31305] | +.72141 [.64166, .80264] |

当前方法没有获得 Gate C 所需的开发支持，不能宣称改善未知背景估计。没有据此重新选择罚项或强度上限来掩盖失败。均匀 PE07-U 在异质阳性/null 中也有明显失配；PE05 在 sigma1.5 阳性 20/20、null 18/20 图中出现真实的无限 log-error（真 rho>0 而估计 rho=0）。分析保留 ∞，没有作为缺失删除；双方皆∞的配对差未定义。

零强度下 LT=(n−2)LE，使用同一岭罚项的 degree triad 目标退化为 naive 背景目标，解释了 PE07-D 与 PE00-D 的相同背景误差。这不能推出所有异质估计器都失败。null 的小强度也不能直接等同于结构误报控制：PE05 在 n300/n1000 的平均模型内三元边数约 1.50/1.99，R2 没有进行该组结构 FP 实验。

## 误差传播与真实 MCEM 对照

R1 将排序和固定 0.5 工作点分开。sigma0 的参考 AP/F1 为 .5621/.4343；背景 logit 偏差 +.2 时 AP=.5613，F1=0。负偏差 −.5 时 F1=.5824，但平均 FP 从 7.9 升至 24.05，属于 precision/recall 权衡。sigma1.5 的参考 AP/F1=.9449/.8763；偏差 +1 时为 .9360/.7860。排序较稳定不意味着阈值决策稳定。

均匀参考 rho=5/99、pi=1/4851 时，E4 可达上限约 .61546；logit 偏差 +.2 后约 .47594，已低于 .5，因而清空该工作点的选择有明确的阈值机制。乘数 1.4 后上限约 .36840。这不是 AP 排序失效的证据。

E1 等式残差最大 7.11e-15，未发现真实界违规。全局及分量界常接近 1；sigma1.5 的候选加权分量界约 .973–.990，实用约束很弱。不能用未加权的小分量平均值掩盖巨大分量。主边缘采用原 4 链、500 burn、1000 draws；辅助 joint 诊断中 34/40 图有分量采样警告，4 图全精确、2 图 Gibbs 无警告。有限采样造成的边缘差不是理论反例。

实际 MCEM overlay 是看到开发诊断后新增的机制补充，已经单独声明，不是确认实验。80/80 组合都验证 G/H、参考记录 hash、候选和推断种子匹配；每次拟合后独立重跑原推断器。公共 kappa3=1 恰好匹配本批真实强度，结论仅限此信息条件。

sigma1.5 下，相对同图参考：PE01-U 的 candidate LogMAE=2.1718，边缘 MAE=.1780，AP 下降 .18016（95% CI [−.21422,−.15062]），F1 下降 .28039（[−.30725,−.25126]），平均 FP 增加 25.75。PE01-D 的 LogMAE=.6122，边缘 MAE=.02845，AP 下降 .04626（[−.05712,−.03592]），F1 下降 .09224（[−.11828,−.07099]），Recall 下降 .1440。sigma0 的 U 组 AP/F1 差的 CI 均含零，D 组 F1 差为 −.04260 [−.08160,−.00327]。

这些数值支持检查背景误差、空间误差模式和决策工作点，但不能分解历史失败的因果份额。overlay 仅 24/80 组合无拟合/后验警告；sigma1.5 的无警告配对子集为空，已明确列 NA。完整结果的配对 CI 属开发性描述，没有消除计算质量局限，也未做多重比较校正。

## 版本、复现与交付

研究源和发布修复必须分开：冻结研究源的增量 [Git bundle](source_increment.bundle) 保存 commit 97ad2ad，以 bbf28e4 为前提。研究结束后发现 legacy dispatcher 将公共强度写入无效的 `prior_degree` 字段，而 native 读取 `prior_expected_degree`。本批研究均用 kappa3=1，与 native 默认相同；overlay 另显式设置有效 native 字段并核查实际 pi，因此旧数据不受影响。详见 [API 审计](api_limitations_audit.md)。后研究发布补丁及单独回归验证记于 `release_source_tests.json`、`release_compatibility_manifest.json`，不会将旧实验标记成新版本运行。

发布修复 commit 为 `17381db6d952774f2101c2998458cebb2b874005`，source SHA256 为 `457ddcf143f611c0e5136c9a8478b96ac7b95941bf7c8b44939ae9ca8efe2586`。已新增 10 项回归，全套 **294 测试通过**。修复将公共强度传入有效 native 字段，对显式冲突报错；PE02 的 known-pi 通道仍独立。用冻结 commit 的实际函数与修复函数，在同图同随机种子下对 PE01/PE03 × U/D 进行了共 8 次实际小图拟合；默认强度 1 时 rho、pi、节点参数及初始先验/Beta shapes 逐项相等（计时除外）。该技术兼容检查没有重跑性能研究；研究数据仍属于 source 2b5ce0fd。原研究验证文件的 hash 保持不变。

原始 revision 数据采用 7 份无损归档，含 8,201 文件、469,600,266 原始字节、53,142,293 压缩字节。全部逐文件 hash 已核验；其中分析使用的 8,187 产物与 14 个索引/manifest 分开计数。旧 E 系列归档、索引、原 gate 保留。

```bash
python results/restore_results.py --manifest results/revision/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/revision/archive_manifest.json
```

[正式分析](analysis/REPORT.md) 包含 17 张统计表、8 张图及每图 PNG/PDF/源 CSV/图注；[最终审计](analysis/final_analysis_audit.json) 核查原始产物、表格、图和脚本快照 hash。分析脚本只读取已保存结果，不重新拟合。各配置位于 `configs/revision/`；overlay 配置与声明位于本目录。若使用修补后的源码重新运行，必须先通过当前 source 的测试/R0 门槛，并生成新的 run 路径；不能续写旧 source 的已完成运行。

下一阶段应先定位异质参数估计的失败，并事先确定候选方案、罚项选择和独立确认设计。当前证据不足以进入 R3，不自动开展 R4–R7。共享强度、节点参数与恢复性能是不同问题；单图的稀疏逐节点估计、任意相关二元背景下的不可辨识性和后验采样局限仍需保留。此次未完成文献逐式原创性核查，不宣称 SOTA、普适重建或新原理。
