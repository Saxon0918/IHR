# E5真实数据续跑：实际输出与独立审查

实际运行：runs/e5/31e441706bfd0867/592d2c2113d1；manifest状态=completed_with_failures；代码commit=8ae9879cf3163971f28db1fd40fd4a5c33e3db88，source SHA-256=592d2c2113d19e59dc484bb7694dd4014aa274ac0c539a556bd388c392eb7615。本报告仅读取已保存结果，未修改冻结源码、配置或数据，未重跑推断。

## 数据来源与输入一致性

来源、许可未确认状态、固定节点/窗口、原始数据格式和校验和见[冻结来源文档](../docs/real_data_provenance.md)。所有六窗口均按预定规则保留：没有因模型成绩、低事件数、零三元事件或推断困难更换窗口/节点seed。

- 核查6窗口、144方法调用、252条决策记录；输入与协议审查异常0项；冻结源文件变化0项。
- 每个run graph的字节SHA与prepared graph一致；prepared truth原文件SHA未变，run truth的n和完整超边集合与之相同。runner添加运行metadata，所以run truth的文件SHA可不同；审计JSON同时保存两者的文件SHA及一致的规范真值内容SHA，没有把metadata差异当成换真值。
- real_dataset_id、source_dataset、window_index、correlation_group均与预处理来源相符；普通方法配置未包含真实标签/背景/真实数量。拟合保存的固定π仍由公开prior_degree=1和n决定。
- 对已产生拟合结果的54次估计调用，核查独立final posterior新调用、不复用inner draws、参数摘要匹配，requested final为4链(500 burn-in+1000 samples)。完成状态和采样诊断仍按实际保存，不将配置保证当成收敛证明。

| 来源窗口 | n | 普通边 | 真二元 | 真三元 | 三元候选 | 孤立点 |
|---|---:|---:|---:|---:|---:|---:|
| contact-primary-school-w00-n100 | 100 | 724 | 694 | 123 | 1435 | 2 |
| contact-primary-school-w01-n100 | 100 | 744 | 723 | 93 | 1668 | 1 |
| contact-high-school-w00-n100 | 100 | 192 | 190 | 9 | 93 | 11 |
| contact-high-school-w01-n100 | 100 | 60 | 58 | 2 | 8 | 43 |
| email-Eu-w00-n100 | 100 | 23 | 23 | 0 | 1 | 70 |
| email-Eu-w01-n100 | 100 | 28 | 28 | 0 | 1 | 69 |

## 统计单位和质量状态

- 三种算法seed是同一个真实图上的算法随机性，不是三个独立数据集。同来源两个窗口即使时间不重叠，也共享100节点、背景以及部分静态边/事件；不把六窗口当独立网络bootstrap。
- 下表误差范围全部是三个算法seed的描述性[min,max]，不是网络置信区间，不作显著性检验或总体优越排名。确定性基线的零范围只表示本图输出相同。
- 调用状态：{"ok": 126, "unavailable": 18}；质量状态：{"no_warning": 106, "nonconverged": 18, "None": 18, "sampling_warning": 2}。status=ok仅表示调用返回，另有18次拟合quality_status=nonconverged，全部保留。
- CSV提供全部实际返回输出的均值/范围，以及单独的quality_accepted_mean和可用seed数。不能只展示通过质量筛选的子集而隐藏失败；记录均值也不能解释为全部已收敛。

## 每窗口/方法主输出

估计模型主输出固定为marginal_0.5；确定性/外部集合方法为set。完整feasible_map和joint_map另列在决策CSV，不从三种决策中按真实F1选择最好者。AP3仅对实际提供分数且有正例的方法报告。

| 窗口 | 方法 | F1₂ mean [seed range] | F1₃ mean [seed range] | AP₃ mean [seed range] | 质量通过seed/3 |
|---|---|---:|---:|---:|---:|
| contact-high-school-w00-n100 | estimated_degree | 0.6493 [0.6429,0.6572] | 0.1154 [0.1143,0.1176] | 0.1118 [0.1111,0.1129] | 0/3 |
| contact-high-school-w00-n100 | estimated_degree_block | 0.9163 [0.9153,0.9183] | 0.1155 [0.1111,0.1176] | 0.1558 [0.1554,0.1563] | 0/3 |
| contact-high-school-w00-n100 | estimated_uniform | 0.5328 [0.5328,0.5328] | 0.1001 [0.0952,0.1026] | 0.1238 [0.1213,0.1278] | 1/3 |
| contact-high-school-w00-n100 | klmdl | 0.7031 [0.7031,0.7031] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-high-school-w00-n100 | maximal_cliques | 0.4362 [0.4362,0.4362] | 0.1765 [0.1765,0.1765] | NA | 3/3 |
| contact-high-school-w00-n100 | pairwise | 0.9948 [0.9948,0.9948] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-high-school-w00-n100 | triangles_residual | 0.4362 [0.4362,0.4362] | 0.1765 [0.1765,0.1765] | NA | 3/3 |
| contact-high-school-w00-n100 | young_2021 | NA | NA | NA | 0/3 |
| contact-high-school-w01-n100 | estimated_degree | 0.8400 [0.8400,0.8400] | 0.5000 [0.5000,0.5000] | 0.7000 [0.7000,0.7000] | 3/3 |
| contact-high-school-w01-n100 | estimated_degree_block | 0.9565 [0.9565,0.9565] | 0.0000 [0.0000,0.0000] | 0.2917 [0.2917,0.2917] | 3/3 |
| contact-high-school-w01-n100 | estimated_uniform | 0.8163 [0.8163,0.8163] | 0.4444 [0.4444,0.4444] | 0.3667 [0.3667,0.3667] | 3/3 |
| contact-high-school-w01-n100 | klmdl | 0.8846 [0.8846,0.8846] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-high-school-w01-n100 | maximal_cliques | 0.8041 [0.8041,0.8041] | 0.4000 [0.4000,0.4000] | NA | 3/3 |
| contact-high-school-w01-n100 | pairwise | 0.9831 [0.9831,0.9831] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-high-school-w01-n100 | triangles_residual | 0.8041 [0.8041,0.8041] | 0.4000 [0.4000,0.4000] | NA | 3/3 |
| contact-high-school-w01-n100 | young_2021 | NA | NA | NA | 0/3 |
| contact-primary-school-w00-n100 | estimated_degree | 0.8926 [0.8923,0.8932] | 0.0000 [0.0000,0.0000] | 0.0834 [0.0831,0.0837] | 0/3 |
| contact-primary-school-w00-n100 | estimated_degree_block | 0.9253 [0.9232,0.9272] | 0.0000 [0.0000,0.0000] | 0.0781 [0.0763,0.0793] | 0/3 |
| contact-primary-school-w00-n100 | estimated_uniform | 0.9762 [0.9760,0.9767] | 0.0000 [0.0000,0.0000] | 0.0718 [0.0710,0.0730] | 3/3 |
| contact-primary-school-w00-n100 | klmdl | 0.6471 [0.6471,0.6471] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-primary-school-w00-n100 | maximal_cliques | 0.0395 [0.0395,0.0395] | 0.1579 [0.1579,0.1579] | NA | 3/3 |
| contact-primary-school-w00-n100 | pairwise | 0.9788 [0.9788,0.9788] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-primary-school-w00-n100 | triangles_residual | 0.0395 [0.0395,0.0395] | 0.1579 [0.1579,0.1579] | NA | 3/3 |
| contact-primary-school-w00-n100 | young_2021 | NA | NA | NA | 0/3 |
| contact-primary-school-w01-n100 | estimated_degree | 0.8777 [0.8762,0.8788] | 0.0000 [0.0000,0.0000] | 0.0604 [0.0602,0.0608] | 0/3 |
| contact-primary-school-w01-n100 | estimated_degree_block | 0.9650 [0.9638,0.9659] | 0.0000 [0.0000,0.0000] | 0.0545 [0.0538,0.0553] | 0/3 |
| contact-primary-school-w01-n100 | estimated_uniform | 0.9797 [0.9787,0.9808] | 0.0000 [0.0000,0.0000] | 0.0457 [0.0454,0.0461] | 3/3 |
| contact-primary-school-w01-n100 | klmdl | 0.6754 [0.6732,0.6798] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-primary-school-w01-n100 | maximal_cliques | 0.0273 [0.0273,0.0273] | 0.1056 [0.1056,0.1056] | NA | 3/3 |
| contact-primary-school-w01-n100 | pairwise | 0.9857 [0.9857,0.9857] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| contact-primary-school-w01-n100 | triangles_residual | 0.0273 [0.0273,0.0273] | 0.1056 [0.1056,0.1056] | NA | 3/3 |
| contact-primary-school-w01-n100 | young_2021 | NA | NA | NA | 0/3 |

## email零三元窗口：真实负例

两个email窗口真实三元数均为0，所有实际有指标输出的AP3均须为NA。F1₃在真值/预测均空时也为NA，不能写成1；本段主要比较FP3和假候选FPR。

| 窗口 | 方法 | 预测/误报三元数 mean [seed range] | 假三角形FPR mean [seed range] | AP₃ | 质量通过seed/3 |
|---|---|---:|---:|---:|---:|
| email-Eu-w00-n100 | estimated_degree | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w00-n100 | estimated_degree_block | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w00-n100 | estimated_uniform | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w00-n100 | klmdl | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w00-n100 | maximal_cliques | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w00-n100 | pairwise | 0.0000 [0.0000,0.0000] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| email-Eu-w00-n100 | triangles_residual | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w00-n100 | young_2021 | NA | NA | NA | 0/3 |
| email-Eu-w01-n100 | estimated_degree | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w01-n100 | estimated_degree_block | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w01-n100 | estimated_uniform | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w01-n100 | klmdl | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w01-n100 | maximal_cliques | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w01-n100 | pairwise | 0.0000 [0.0000,0.0000] | 0.0000 [0.0000,0.0000] | NA | 3/3 |
| email-Eu-w01-n100 | triangles_residual | 1.0000 [1.0000,1.0000] | 1.0000 [1.0000,1.0000] | NA | 3/3 |
| email-Eu-w01-n100 | young_2021 | NA | NA | NA | 0/3 |

## 本次观测到的主要结果

- 小学两个窗口中，三个估计模型的固定marginal_0.5决策F1₃均为0；均匀模型不预测三元边，节点/社区模型产生少量三元误报且没有命中真实三元事件。节点/社区模型的拟合未收敛状态同时保留，不能用该输出证明稳健方法收益。
- 高中窗口0，TrianglesResidual的F1₃=0.1765、recall₃=1.0000；estimated_uniform/degree/degree_block的F1₃依次为0.1001/0.1154/0.1155，recall₃为0.2222/0.2222/0.1111。估计模型虽然降低误报数量，也明显降低召回，不能仅凭FP减少宣称优势。
- 高中窗口1仅有2条真实三元事件；estimated_degree的F1₃=0.5000，TrianglesResidual为0.4000，但degree_block的F1₃为0。该局部改善未在其他窗口稳定出现，不能从三个算法seed推成独立网络证据。
- 两个email真实负例中，三个估计模型每个seed均误报唯一的假三角形（FP₃=1、假候选FPR=1）；KL-MDL与三角形规则也误报它，pairwise误报数为0。AP₃始终NA。这些样本未被替换为更有利的阳性窗口。
- 因此，E5当前实际结果不支持“异质背景估计在真实数据上已有稳定优势”这一广泛主张；既有合成证据需与真实数据失配、先验敏感性及拟合/采样质量限制共同报告。

## 外部方法、范围和研究判断

- Young 2021不可用情况按实际错误保留，未填充虚构成绩。KL-MDL输出包含公开L=3的适配限制；其默认MDL三元保留偏好与固定三元任务不同，参见[文献交叉核查](../docs/literature_crosscheck.md)。
- L=3下capped MaximalCliques与TrianglesResidual为同一集合规则，不能算作两个独立胜利。实际真实二元/三元事件可能嵌套和隐藏，投影一致不意味着恢复正确。
- 表中真实数据与S0独立生成模型不同，不套用T2–T8数值Oracle界；本报告只有三个来源/六个相关窗口的描述性结果，不能据此证明H2/H3、普适优势、总体SOTA或完整研究完成。
- 原始来源网页许可未明确声明的状态及学校clique/邮件时间聚合的语义限制，仍以冻结来源文档为准。

实际unavailable错误：

- ExternalUnavailable: graph-tool unavailable; verified API is graph_tool.inference.CliqueState

## 产物与复现

- [每窗口×方法主决策CSV](continuation_e5_window_method.csv)：48行，包含三seed的均值/min/max/SD、可用数、状态与质量通过数。
- [所有决策CSV](continuation_e5_decisions.csv)：保留marginal、feasible MAP与joint MAP。
- [逐seed决策CSV](continuation_e5_seed_metrics.csv)：保留失败/不可用、分阶误差、校准与运行信息；full/feasible分母分别标记。
- [输入与最终推断审计](continuation_e5_audit.json)：源文件、原prepared/run图真值哈希及final调用核查。
- [失败机制评价诊断](continuation_e5_failure_diagnostics.md)：只读取现有真值/结构统计/保存后验，区分结构隐藏、0.5工作点、先验与模型失配；不新增推断或调参。
- [分析源程序](continuation_e5_analysis.py)：在项目根目录运行python reports/continuation_e5_analysis.py，只读取保存结果，不做推断。
