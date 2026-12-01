# IHR continuation：预声明矩阵与分析规范

本计划在 continuation 实验开始前写入。它记录用户明确授权后继续执行原方案中尚未完成的开发与实验，不将旧 Oracle gate 的 `inconclusive_or_no_go` 改写成通过。授权文件为 `reports/continuation_authorization.json`；每个配置均设置 `exploratory_continuation: true`。

旧 E3 已观察到：n50 异质正对照有收益但纯二元平均 FP 增加约 1；n100 的均匀 Oracle 采样警告较多。这些已知结果是本轮安排长链诊断的背景，不是调阈值或调先验以迎合真实超边的许可。本轮固定公共期望三元节点度 1、集合决策阈值 0.5、正则强度 1、分区分辨率 1。所有敏感性版本并列报告，不按测试 F1 选主配置。

## 1. 实际预声明矩阵

| 配置 | 网络/观测条件 | 独立基础重复 | 方法执行数 | 目的 |
|---|---|---:|---:|---|
| `e3_continuation.yaml` | n={50,100} × sigma={0,1.5} × pure={false,true}，背景期望度5，高阶期望度1 | 每条件10；80个超图实例，正/负共享底层D | 80×8=640 | H0/H1/H2/H3未知背景、局部/全局、长链Oracle与外部基线 |
| `e4_ablation_continuation.yaml` | n50、sigma1.5、正/负对照 | 每条件10；20个超图实例，底层D成对 | 20×7=140 | 固定/学习pi、三个先验强度、三个单初始化与多初始化 |
| `e4_noise_continuation.yaml` | n={50,100}、sigma1.5、正对照，4个固定噪声通道 | 每规模10个基础H；20个H产生80张相关观测图 | 80×4=320 | 硬投影/适配噪声Oracle、均匀/异质、KL-MDL |
| `e6_efficiency_continuation.yaml` | n={100,300,1000,3000}，均匀稀疏背景度2，高阶度1 | 每规模3；12个实例 | 12×5=60 | 运行时间、内存、规模、候选/分量与失败覆盖 |

计划合计 1160 次方法执行。多个后验决策不计作独立方法；M4 借用 M5 已拟合参数，不另计一次独立估计实验。预先的180秒方法上限是资源保护，不是预计耗时或完成时间承诺。Numba/向量化 profile 只能用于确认工程可执行性，不能根据恢复分数缩选网格。任何资源调整均在正式运行前记录；开始后改变配置应生成新配置 hash 并保留先前运行。

### E3 方法与共同拟合

八个方法为：`oracle_uniform`、`oracle_heterogeneous`、`estimated_uniform`、`estimated_degree`、`estimated_block`、`estimated_degree_block`、`local_estimated_degree_block`、`klmdl`。

M4/M5 使用同一图、同一拟合 RNG、同一个 `FitResult` 和相同 rho/pi，才是局部/全局推断因素的对照。root runner 将缓存 M5 拟合结果，M4只做局部评分；必须保存参数 hash、借用来源、原拟合耗时和增量评分耗时。重启后从 `fitted_background.json` 恢复并校验图/配置/hash，不能把新拟合当作同参数比较。

此矩阵故意复用旧 E3 的 n/sigma/pure/spec 与 seed=20261202，验证保存的图 hash 与旧 batch 一致。它是同批图上的探索性 continuation 与计算预算比较，不是新的独立确认集。旧结果不能与新结果简单当作20张独立图。长链与旧链比较按同一 `instance_id`/图 hash 配对，并同时列出代码/采样预算变化；代码变化造成的差异不单独归因于链长度。

### E4 消融的七个版本

`implementation_method` 统一为 `estimated_degree_block`：

1. 固定 pi、三初始化 `no_high/greedy/prior`（主消融参考）。
2. 学习 pi，先验强度0.1，三初始化。
3. 学习 pi，先验强度1，三初始化。
4. 学习 pi，先验强度10，三初始化。
5. 固定 pi，仅 `no_high`。
6. 固定 pi，仅 `greedy`。
7. 固定 pi，仅 `prior`。

这不是学习pi×强度×初始化的笛卡尔搜索。学习pi的分母保持完整 `comb(n,k)`，包括后验固定为0的非clique候选。先验强度调整不改变预先固定的公共先验均值。拟合初始化选择只能使用已声明的 evidence/参数先验或明确标记的近似代理，不能用真实超边数、标签或评价指标。

### E4 噪声条件与候选

固定四个通道 `(s,noise_ratio)`：`(1,0)`、`(.9,0)`、`(.8,0)`、`(.9,.1)`；不运行无必要的3×2笛卡尔组合。false-positive概率按原方案由真实投影规模确定，仅在已知噪声参数Oracle诊断中作为额外信息公开。

每个基础 H 在四个通道中相同；`graph_seed` 不包含 sensitivity/noise_ratio。观测使用相同 pair-uniform RNG 流进行 common-random-number 耦合。这提高配对效率，同时使四张观测不独立。`base_instance_id` 标记同一 H，`paired_background_id` 标记正/负对照共享 D。仅 s/f 可传入软噪声算法，真实投影边集合留在评价端。

四个方法为异质硬投影Oracle、异质软噪声Oracle、均匀软噪声Oracle、KL-MDL。硬分支显式移除噪声适配，只读取同一观测A和同级rho/pi信息；软分支使用已知s/f。两类信息/模型条件分开标记，不将Oracle与graph-only基线作为同信息SOTA排名。

三元共同候选使用至少两条观测边的 wedge；无噪声硬约束能解析排除不完整候选时，其概率为0。带噪候选截断/不完整支持应明确标记为近似，并记录候选召回。主集合指标和full-universe概率指标将遗漏真实超边记为FN/default0。feasible/共同候选指标必须对所有方法使用同一观测A定义的候选集，不能用每个方法自己的筛选集合制造优势。4/5阶噪声支持不属于本次矩阵。

### E6 规模与资源覆盖

使用 `generator: uniform_sparse`，独立二项数量加组合抽样，不枚举O(n³)理论宇宙；`compute_theory: false`。方法为 Triangles+Residual、KL-MDL、estimated_uniform、estimated_degree、estimated_degree_block。规模实验测量计算与覆盖，不给未运行区域填入恢复结果。

方法预flight内存上限1.5GiB（1610612736 bytes）。超过估计预算时，在执行前写入 `resource_skip`/原因、估计内存、规模与计划方法，保持计划运行分母；不能尝试OOM后丢失结果，也不能用少量候选冒充完整模型加速。n3000估计模型可能跳过，B2/KL仍实际运行；目标主模型尽量实际覆盖到n1000，达到与否据实报告。每规模仅3图，时间/内存主要报原始值、中位数与范围；不以小样本CI推断渐近复杂度或精度优势。

## 2. 采样与MCEM预算

所有最终报告概率来自选定、匹配的 rho/pi 下重新运行的最终后验：4链、burn-in500、保留1000 sweeps，exact_limit14，最多100000候选。小分量精确求和。可用 `gibbs_backend:auto`；实际Python/Numba后端和编译开销单独记录。

MCEM前期E-step预声明为4链、burn-in100、保留200；outer最多20、相对参数容差0.001、连续3次稳定。三初始化是默认。拟合总上限170秒，预留25%预算给最终后验，方法整体上限180秒。**不得把前期短链结果作为最终长链概率输出。** 若最终重采样不足预算，应标记partial/timeout及实际链数、draws、burn-in、R-hat/ESS。停止条件是工程规则，不是收敛证明；max_iterations或初始化未全部完成保留为质量限制。

若profile表明需要调整这些资源数值，应在首个研究运行前统一修改配置、记录理由并重跑E0。实验开始后不得为了已见恢复分数增加某些条件的链长而删除其余条件。

## 3. 必需的可复查字段

除既有manifest字段外，continuation分析需要：

- 授权/设计：`exploratory_continuation`、授权文件hash、原gate状态、配置hash与完整覆盖矩阵。
- 配对标识：`instance_id`、`base_instance_id`、`paired_background_id`、graph/input hash、graph seed、method seed、shared-fit seed/source与rho/pi参数hash。
- 预算与算法：implementation_method、alias、final/inner实际链数和sweeps、后端、编译/候选枚举/拟合/最终推断/评分/评价耗时、最大分量、候选数量、peak RSS及采样范围。
- 质量：execution status、error reason、fit converged/停止原因、所有初始化状态、M-step失败数、最终后验状态、sampling quality/warnings、ESS/R-hat（无定义应为NA）、候选截断/召回、是否借用共享fit。
- 噪声：s/f、noise ratio、common-random-number耦合说明、candidate policy、candidate support是否restricted、观测与真实投影差异。真实G只保存在评价端。
- 数据与概率：truth仅供评价；预测集合按决策分开，分数阶数与默认值明确。保存full和共同候选宇宙指标；未评分真实超边保留default0及无限理论NLL反向错误计数。

## 4. 分析规则

### 原始范围与质量范围并列

第一套结果使用所有返回有效指标的已完成运行，显式保留采样警告/非收敛标签。第二套使用预先定义的质量范围：`status=ok`且`quality_status=no_warning`，拟合与最终概率来自匹配参数、最终采样完整，候选没有静默截断。固定参数Oracle无需拟合收敛，但仍需最终采样诊断。

始终报告每条件计划/完成/质量接受网络数及每指标有定义数量。资源跳过、依赖不可用、失败、超时不进入有效分数均值，但留在执行率分母。不能用质量筛选后的容易子集替代总体结论；不能把某方法的全部样本与另一方法的筛选样本不配对比较。

### 配对差值与统计单位

- 每网络多算法种子先汇总；常规比较在相同网络、相同观测、相同目标决策下配对。主差值包括异质Oracle−均匀Oracle、estimated_degree_block−estimated_uniform、M5全局−M4同参数局部。分阶F1/AP、recall、FP、归一化风险同时解释。
- 95% percentile bootstrap固定2000次，以独立基础网络/相应cluster为单位，并保存派生种子、配对ID和指标定义数量。风险使用跨网络ratio-of-sums，bootstrap重算比值，不平均逐图归一化风险。
- 原始/质量范围分别在共同可比网络交集上配对；CI不将缺失值补0。n=1/2只作描述，零宽区间不代表总体效果确定。联合exact在独立二元成功定义下报告Wilson区间。
- 正/负对照共享D，跨两类控制组的联合重采样按paired_background_id；同一基础H的四个噪声通道按base_instance_id重采样。每个噪声条件内部仍有10个独立H，不将80张观测误报为80个独立基础超图。
- 多比较均标exploratory，不用未校正的显著性标记宣称科学突破。若计算p值再做预声明的FDR控制；本轮默认以效应与CI为主。

### 概率、校准与图

full与共同候选宇宙分别报告AP/Brier/NLL、prevalence、正/负类损失及10等质量可靠性分箱计数。局部模型只对实际提供分数的阶数作概率评价；残差二元集合不冒充二元后验。绘制风险–覆盖及正预测precision–retained true recall，防止大量容易负例掩盖高阶失败。候选不作为独立bootstrap样本。所有图从实际记录生成，失败/缺失灰色或断线，解析设计图与实测图区分。

### 效率与真实数据

方法共享fit时，比较参数相同的增量评分成本，并另报从头端到端成本；不能把借用成本当成独立方法免费完成拟合。超时记为删失，不把180秒上限当作已完成运行的精确runtime；resource_skip无runtime，不画成0。

真实数据按数据集/窗口逐项列结果。同一真实图的多个算法种子只描述计算随机性。若多个窗口或子图共享事件/节点，应记录重叠及构造规则，按数据集/相关块说明，不把它们当独立网络直接bootstrap。独立数据集数量不足时只给描述性比较。真实超边是数据源语义下的群体事件，不自动等于不可约物理多体作用；该限制随结果一起报告。

## 5. 研究判断的范围

本轮目标是补齐尚未运行的实际证据和失败机制。旧No-go保持原状，用户授权的探索性继续不等于旧门槛被满足。最终报告分别回答：长链是否解决旧采样警告；异质背景参数估计后是否保留收益；纯二元误报是否改善；同参数全局/局部差异；先验和初始化敏感性；噪声与规模的实际覆盖。任一负结果都保留，不能用Oracle成绩替代未知背景结果，也不能由复用旧batch宣布独立验证或原创性。

## 6. 冻结后的探索性社区扩展声明

在当前六个continuation配置启动后，为直接检验E3-2的社区背景机制，额外在运行前声明 `reports/e3_community_actual.yaml`。该文件位于reports，不修改已冻结src/tests/configs/scripts。使用既有生成器与相同算法预算：n100、sigma_u=1、背景期望度5、高阶期望度1、degree_block背景、K=4、gamma=2；正/纯二元各10网络，八个方法及M4/M5共享拟合规则与E3 continuation相同。额外20网络/160方法执行。没有按已见性能选择参数，不改变公共pi、阈值、链或MCEM停止规则。

这是一个预声明的单社区强度设置，不能代表K/社区强度/群组偏好的完整网格。连同root新增的E2估计压力200执行与E5真实数据144执行，本轮计划累计1664方法执行；不同研究问题和相关窗口不得当作一个同分布样本池。

真社区标签只从truth元数据的 `latent.communities` 读取，限定用于评价分层，不传给重建或选择模型。三元集合类型定义为：`within`=三个节点来自同一社区；`cross`=来自三个不同社区；`mixed`=恰来自两个社区。K=4时三类均可存在，定义互斥完备。

按类型报告真实/预测数、TP/FP/FN、precision/recall/F1、AP及默认零分数遗漏；分别给full与原图共同可行宇宙。完整类型宇宙数由真实群组大小组合计数：within为各组comb(size,3)之和，cross为三组大小乘积之和，mixed为comb(n,3)减前两者。各类的置信区间仍以网络为单位，不把三元候选当独立重复；无正例AP/recall为NA，零分母风险为NA。

正/纯二元对照共享D，保持paired_background_id说明。社区子类型结果主要用于发现“跨社区改善但漏掉社区内真边”等失败，不单凭某个类别的稀少正例高分宣称普适优势。分析脚本和源表单独记录该附加设置及其实际完成/质量覆盖。
