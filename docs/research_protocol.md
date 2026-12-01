# 异质背景下非一致超图的可辨识性与重建：研究理论、算法开发及实验执行规范

**Working title:** Identifiability-aware Reconstruction of Non-uniform Hypergraphs from Pairwise Projections with Heterogeneous Backgrounds  
**内部代号：** IHR（暂定，不代表已发表模型）  
**版本：** v1.0 | 2026-12-01  
**用途：** 交给负责开发、测试和分析的代码大模型作为自包含研究任务说明。  
**研究状态：** 理论与实验预注册式方案；部分命题已在明确假设下给出证明，方法性能、普适性及原创性尚待验证。

---

## 0. 给执行大模型的最高优先级指令

你是一名计算机科学、概率统计、组合数学及网络科学研究工程师。请按照本文件实现可复现的超图重建研究，而不是简单构建一个追求 F1 的黑箱模型。

核心流程固定为：**既有研究痛点 → 数学解释 → 可证明的恢复限制 → 针对性生成模型 → 对照实验 → 证据支持或否定研究假设。**

必须遵守：

1. 主任务是从单张无向静态二值普通图恢复其潜在真实混合阶数超图（hypergraph reconstruction），而不是节点分类、超边预测未来事件、社区检测或任务驱动的 latent hypergraph structure learning。
2. 初期只考虑大小为 2、3 的简单超边，之后扩展到 4、5。允许不同大小超边嵌套、重叠；不允许重复集合、单节点超边、自环或有向边。不能自动将超图变成向下封闭的单纯复形。
3. 不引入量子游走、GNN、注意力、节点嵌入或额外真实时间序列。主实验算法只读普通图、节点集合、预先公开的任务设定（如最大阶数）；真实超边仅用于生成数据和最终评价。Oracle 与监督对照明确隔离。
4. 不将理论期望、示意曲线、构造例子或未运行实验写成结果。不得伪造文献、数据、数值、代码运行记录。所有失败、超时、不收敛和负结果都保留。
5. 不要为了取得更高 F1，利用测试集真实超边数、真实背景概率、真实社区、真实阶数分布等进行调参。任何额外信息必须单独标记。
6. 先完成 E0 单元测试和小规模精确验证，再开展 E1 理论实验；先完成已知参数 Oracle 诊断，再实现未知参数模型；先无噪声再带噪声；最后真实数据与扩展。
7. 公式如果存在实现上的疑义，先构造反例、进行穷举或独立推导并记录，不要静默修改。研究计划提出的理论不等式不是必然成立的经验结果。渐近定理只能在指定生成模型与极限下解释。
8. 建立 `research_log.md`、`proof_log.md`、`literature_novelty.md`、`results_manifest.json`。所有配置、随机种子、代码版本、环境、数据哈希及失败原因必须持久化。
9. 先检查资源和环境；若算力不足，缩减参数网格、图规模或重复次数，标记实际覆盖范围；不能用模拟的实验结果替代运行结果。

### 0.1 最小可交付研究（MVP）

- T1–T8 理论测试及 E0 全部通过；
- 合成 2/3 阶超图的理论相图（E1）；
- 同一批异质背景数据上，比较均匀背景、异质背景 Oracle、估计背景三种模型（E3）；
- 至少一个非本模型生成的压力测试和一个纯二元负对照；
- 精确超边集合评价、分阶指标、Oracle 误差下界、概率校准；
- 至少两个外部算法基线的可核查实现或明确的不可运行说明。

**不要在 MVP 之前开展大规模高阶、深度学习或复杂动态扩展。**

## 1. 研究定位与创新性审查

### 1.1 三个方向的关系

- 原方向 4（Cross-order identifiability）：解释不同阶数为什么会混淆，建立等价类、结构隐藏、错误下界。
- 原方向 1（Non-uniform recovery theory）：量化局部歧义如何随规模、各阶密度及背景变化，给出必要条件、部分充分条件，并用实验验证。
- 原方向 2（Heterogeneous background）：在仍存在统计证据的情况下，显式建模普通二元背景，减少把密集社区或高连接节点错认为超边的倾向；同时输出概率与不确定性。

三者不是三个需要串联的神经网络模块。第一、第二项是理论分析；第三项是由理论指导的实际模型；实验必须分别检验。

### 1.2 文献基础（截至 2026-12-01 的定向核查，不是穷尽式系统综述）

| 编号 | 工作 | 已解决的问题 | 对本研究的约束 |
|---|---|---|---|
| R0 | Williamson & Tec, Random Clique Covers for Graphs with Local Density and Global Sparsity, UAI/PMLR 2020 | 贝叶斯随机团覆盖能生成稀疏但局部密集的网络，可用于潜在结构推断 | 不能声称随机团覆盖、异质度或贝叶斯生成思想本身是原创 |
| R1 | Young, Petri & Peixoto, Communications Physics 2021 | 确定性投影、泊松多重超图先验、MDL 与后验采样 | 已支持不同阶数及重叠；异质度和社区扩展已被作者提及 |
| R2 | Lizotte, Young & Allard, Scientific Reports 2023 | 带不确定性计数观测的 2/3 阶贝叶斯推断；讨论隐藏超边 | 最大类型映射与条件独立计数是其特定模型；使用异质合成网络不等于已经使用异质重建先验 |
| R3 | Wang & Kleinberg, ICLR 2024 | 嵌套、未覆盖三角形、极大团恢复条件、SHyRe 监督重建 | 不可辨识性及这些错误模式本身已有研究 |
| R4 | Bresler, Guo & Polyanskiy, COLT 2024 | 固定阶数随机超图精确恢复阈值（d=3 为 2/5） | 不能将固定阶数阈值当混合阶数阈值 |
| R5 | Bresler, Guo, Polyanskiy & Yao, COLT 2025 | 固定阶数精确/近似恢复、加权投影阈值 | 加权信息也不能一般保证唯一恢复 |
| R6 | Gong, Li & Xu, arXiv 2506.17527v3（2026-04-02，部分成果 ISIT 2026） | 固定阶数投影加独立缺失/错误边的检测与重建阈值 | 二元背景可视作三元投影的特定噪声通道；三元近似恢复部分已有相应结果 |
| R7 | Morgan & Guo, arXiv 2603.01268v1（2026-03-01） | 非一致随机超图的逐阶近似恢复充分条件 | **混合阶数推广不是新贡献**；论文结论列出最优联合阈值、精确恢复等开放问题 |
| R8 | Zang, Zhang & Kirkley, arXiv 2609.33635v2（2026-10-06） | KL/MDL、边归属、局部搜索、任意阶与不完整投影 | 已解决部分规模/噪声问题；异质背景扩展在原文展望中出现，不能仅凭采用 SBM 宣称原创 |
| R9 | Contisciani 等，Inference of hyperedges and overlapping communities in hypergraphs, Nature Communications 2022；以及 Generative hypergraph clustering (2021) | 已观测超图中的社区/超边概率建模 | 与仅有普通图的反演任务不同，但社区/度校正工具已有大量研究 |

详细原文链接在第 15 节。R6–R8 的完整预印本已定向核查相关定理与局限；不要将预印本统一写成同行评审论文。R0、R9 作为相关建模先例，仍应进一步核查其完整算法是否与本方案重合。

### 1.3 创新性判定（重要）

**不能当作新贡献：** 证明二值投影不唯一、引入伯努利先验、贝叶斯重建、使用 MDL 或 clique、混合阶数超图、使用 SBM/节点度校正、输出后验概率，或将这些工具直接拼接。

**有明确研究潜力但尚未证明首创性的候选贡献：**

- C1：逐阶、逐候选超边的有限规模 Oracle Bayes 风险界及联合精确恢复上界；特别是混合阶数隐藏导致的二维必要边界、临界点上界，并探索更紧的充分条件或必要条件。第 4 节给出可验证推导。
- C2：异质背景下虚假三元候选概率的精确公式、条件后验得分、不同背景结构的理论风险差异；分析背景估计误差如何传导至结构决策。
- C3：针对上述风险边界的可分解精确/近似后验算法、背景与高阶结构联合估计，以及分阶、分难度校准和失败诊断。组件分解、Gibbs、EM、整数规划都是已有数学工具；贡献只能来自针对本问题的严格性质或可重复的实证优势。

**专业判断：** 这项研究有理论价值，因为 R7 明确提出混合阶数精确恢复及最优阈值问题；R1/R8 提出异质背景等扩展方向。当前推导只是进入这些问题的起点，不足以保证高水平发表。若已有结果覆盖 C1/C2，或未知背景估计后模型无稳健收益，则应调整研究主张。E0/E1 只能验证数学实现和有限规模预测，不是数学证明或原创性证明。

### 1.4 三项主要研究假设（可被否定）

| 假设 | 机制 | 证据 | 否定/限制条件 |
|---|---|---|---|
| H1：跨阶数隐藏能解释精确恢复失败 | 二值 OR 投影丢失独立低阶边 | T2/T3、E1、Oracle | 推导条件不成立或代码违反生成机制时，不能使用该界 |
| H2：异质背景有助于识别真实高阶结构 | 同样的 clique 在不同背景下似然比不同 | E3 的匹配对照、AP3/F1_3、虚假 clique 率、校准 | Oracle 无改善，或估计背景的改善仅来自泄漏/牺牲召回 |
| H3：全局后验比独立候选评分更能处理重叠 | 首次覆盖的边贡献才增加似然；候选之间竞争 | E2/E4、精确后验比较、风险与校准 | 全局后验并不保证优于局部打分的所有指标，且先验主导结构不能被凭空恢复 |

## 2. 统一数学定义与数据契约

设 $V=\{0,\ldots,n-1\}$，候选全集 $\mathcal U_k=\{e\subseteq V:|e|=k\}$，$\mathcal U=\cup_{k=2}^L\mathcal U_k$，真实简单超图 $H=(V,\mathcal E)$，$z_e=\mathbf1[e\in\mathcal E]$。

对节点对 $a=\{i,j\}$（$i<j$），定义 pair-hyperedge incidence matrix：

$$B_{ae}=\mathbf1[a\subseteq e],\quad w_a=\sum_e B_{ae}z_e,\quad G_a=\mathbf1[w_a>0].$$

- $G$：无噪声二值投影，主任务输入。
- $W$：共同包含次数（不是相似度），可作为额外观测对照，不混入主实验。
- $A$：带噪观测图；无噪声时 $A=G$。
- $D_a=z_a$：真实独立二元超边，不能等同于投影边 $G_a$。
- $Z=(z_e)_{|e|\ge3}$：高阶超边状态。
- $m_a(Z)=\sum_{e\supseteq a, |e|\ge3}z_e$；$c_a(Z)=\mathbf1[m_a(Z)>0]$：覆盖计数与是否覆盖。
- $\rho_a$：二元背景概率；$\pi_e$：高阶超边先验概率。两者不是后验。
- 对固定 $H$，`hidden` 表示删除该超边后投影不变。`nested` 表示被一个严格超集超边包含。嵌套必然隐藏，但隐藏不一定嵌套。

实现必须保留孤立节点；边与超边用升序 tuple，去重且验证范围。构造投影时先遍历每条超边的所有无序节点对并累加；不构建稠密 $B$。主实验不使用真实次数、权重、真社区作为普通输入。

### 2.1 三种核心错误

1. **隐藏**：真实 $H_1=\{123,12\}$ 与 $H_2=\{123\}$ 的二值投影完全相同。
2. **虚假 clique**：真实 $H=\{12,13,23\}$ 的投影存在三角形，但 $123$ 不是真超边；也可由 $124,135,236$ 共同产生虚假三角形 $123$。
3. **重叠与替代**：$123$ 与 $124$ 共享节点对 12；仅凭共享关系不能自动确定每条超边。加权投影也有 $B_{123}=B_{12}+B_{13}+B_{23}$ 的精确线性依赖。

定义投影等价类 $\mathcal F(G)=\{H:\mathcal P(H)=G\}$。必须区分：观测结构非单射、给定随机生成分布下的统计恢复、算法计算收敛三个问题。

## 3. Part I：结构可辨识性理论

### T1. 投影等价类与不可区分性（基础命题，已有相关思想）

若两个不同超图具有相同的二值投影，且观测噪声只依赖该投影，则对任意观测 $A$ 有 $P(A|H_1)=P(A|H_2)$。后验比等于先验比（在概率为正时）。在仅有两个候选且等先验的实验中，正确识别概率最多 1/2。

固定任何与 $G$ 一致的高阶结构 $Z$，记其覆盖集合 $C(Z)=\{a:c_a(Z)=1\}$，$M=|C|$。在 $C$ 外，二元边被 $G$ 唯一决定；在 $C$ 内，二元边可独立取 0/1 而不改变 $G$。因此，固定该 $Z$ 的二元原像恰有 $2^M$ 个，整个等价类至少有这么多个元素。

三节点全连接图，$L=3$：无三元边时只有三个二元边全在的方案；有三元边时二元边有 $2^3$ 种方案，因此完整等价类为 9，而不是 5。E0 必须实际穷举确认。

对加权投影 $W=Bz$，允许 2/3 阶时，上述列依赖意味着零空间非平凡；即使限制 $z\in\{0,1\}$ 也有一条三元边与三个二元边的反例。非单射不代表所有实例都不可恢复，更不代表任意稀疏性先验均无效。

## 4. Part II：恢复风险、隐藏概率及密度边界

### 4.1 生成模型 S0（均匀、独立、2/3 阶）

$$D_a\sim\mathrm{Bern}(p_2),\qquad z_e\sim\mathrm{Bern}(p_3),\quad |e|=3,$$

所有候选独立。令 $p_2=c_2n^{-1+\delta_2}$，$p_3=c_3n^{-2+\delta_3}$，$c_2,c_3>0$ 固定。渐近推导默认 $-1<\delta_2,\delta_3<1$，因此 $p_2,p_3\to0$、期望超边数趋于无穷。有限实验检查概率合法，不得悄悄截断后仍称使用原公式。纯二元/纯三元用 $p_k=0$ 的独立负对照处理。

$$\mathbb E|\mathcal E_2|=\binom n2p_2\sim \frac{c_2}{2}n^{1+\delta_2},\quad \mathbb E|\mathcal E_3|=\binom n3p_3\sim\frac{c_3}{6}n^{1+\delta_3}.$$

定义 $C_3=\{a:\exists e\in\mathcal E_3,a\subseteq e\}$。对任意节点对：

$$q_3=P(a\in C_3)=1-(1-p_3)^{n-2},\quad P(G_a=1)=1-(1-p_2)(1-p_3)^{n-2}.$$

### T2. 隐藏二元边的精确期望及 Oracle 风险（候选理论贡献的基础）

$$N_{\mathrm{hid},2}=\sum_a D_a\mathbf1[a\in C_3],\qquad \boxed{\mathbb E N_{\mathrm{hid},2}=\binom n2p_2q_3}.$$

证明：固定节点对，覆盖事件与 $D_a$ 独立；使用期望线性性，不需要不同节点对的覆盖相互独立。

现在给 Oracle 真实 $Z$ 和已知背景概率。若 $a\notin C_3$，则 $D_a=G_a$；若 $a\in C_3$，则 $G_a=1$ 与 $D_a$ 无关，因此条件后验仍是 Bernoulli($p_2$)，这些隐藏变量条件独立。于是最小期望二元对称差风险：

$$R_{2,\mathrm{oracle}}=\binom n2\min(p_2,1-p_2)q_3.$$

所有仅用普通图的算法（即使知道生成参数）的期望二元错误数 $R_2\ge R_{2,\mathrm{oracle}}$。当 $p_2\le1/2$ 时该界恰是期望隐藏二元边数。注意这是期望风险而非单个实例上的必然错误数；某次运行低于期望并不构成反例。

整个超图精确恢复概率满足

$$\boxed{P(\widehat H=H)\le U_{\rm exact,2}:=\mathbb E[\max(p_2,1-p_2)^{|C_3|}]}.$$

证明：在额外给出 $Z$ 的实验中，高阶结构无需猜测，所有被覆盖的二元变量只能按其独立先验选最可能状态。额外信息不会降低最优成功概率。

### T3. 联合精确恢复的跨阶数必要边界（已给出证明；不声称完整阈值或首创）

令 $T_3=|\mathcal E_3|$。由于 $T_3$ 为二项随机变量且均值发散，$T_3/\mathbb E T_3\to1$ in probability。每个三元超边包含三个节点对，重复覆盖导致

$$0\le 3T_3-|C_3|\le\sum_a\binom{m_a}{2}.$$

右侧期望为 $\binom n2\binom{n-2}{2}p_3^2=O(n^{2\delta_3})$。其与 $n^{1+\delta_3}$ 的比值趋于零（$\delta_3<1$）。由 Markov 不等式，

$$|C_3|=(1+o_P(1))\frac{c_3}{2}n^{1+\delta_3}.$$

从而 $p_2|C_3|=(1+o_P(1))c_2c_3n^{\delta_2+\delta_3}/2$。由于 $p_2\to0$ 且 $\log(1-p_2)\sim-p_2$，结合 T2 与有界随机变量的期望收敛：

- $\delta_2+\delta_3>0$：任何算法的联合精确恢复概率趋于 0。
- $\delta_2+\delta_3=0$：$\limsup P(\widehat H=H)\le e^{-c_2c_3/2}<1$。
- $\delta_2+\delta_3<0$：此 Oracle 上界趋于 1；**只表示隐藏机制不再排除精确恢复，不是充分条件**。

另：$\mathbb E N_{\rm hid,2}\sim(c_2c_3/2)n^{\delta_2+\delta_3}$，但归一化 Oracle 二元风险 $R_{2,\rm oracle}/\mathbb E|\mathcal E_2|=q_3\to0$。所以联合精确失败与近似完整恢复可以同时成立。

### T4. 虚假三角形的精确期望（基础结果，与既有恢复理论相连）

固定三元候选 $e=\{i,j,k\}$，条件于 $z_e=0$。每个内部节点对可由二元边或其余 $n-3$ 个三元候选覆盖。令

$$r=1-(1-p_2)(1-p_3)^{n-3}.$$

排除 $e$ 后，三个节点对对应的候选生成变量互不相交（因为任意其他三元集合不可能同时覆盖 $e$ 中两个不同节点对），因此三者条件独立：

$$\boxed{P(e\text{ 为假三角形}\mid z_e=0)=r^3,\quad \mathbb E N_{\rm false,3}=\binom n3(1-p_3)r^3}.$$

这个独立性只在最大阶数为 3、候选独立时成立，不能直接推广到 4 阶，因为四元超边可覆盖同一个三角形的所有节点对。

令 $\delta_*=\max(\delta_2,\delta_3)$，有 $r=\Theta(n^{-1+\delta_*})$，因此

$$\frac{\mathbb E N_{\rm false,3}}{\mathbb E |\mathcal E_3|}=\Theta(n^{3\delta_*-1-\delta_3}).$$

预测全部三角形时，在无噪声、最大阶数为 3 条件下 FN3=0，FP3 就是上述假三角形数。

### T5. 可达性：一个简单估计器的逐阶近似恢复充分条件

定义 `Triangles+Residual`：预测所有三角形为三元超边，将未被任意预测三元边覆盖的观测普通边预测为二元超边。

若 $3\delta_*<1+\delta_3$，则三元归一化期望对称差趋于 0（T4）。对一个真实二元边 $ij$，在给定 $D_{ij}=1$ 后，其被估计器误删的概率最多

$$\min\{1,(n-2)[p_3+(1-p_3)r^2]\}.$$

证明：对每个 $k$，若 $ijk$ 存在则必被删；否则 $ik,jk$ 由互不相交的其他候选覆盖，条件概率 $r^2$。对 $k$ 用 union bound；该估计器没有二元假阳性，因为所有真实三元边必被预测，任何未覆盖的观测边都来自真实二元边。

上述充分条件隐含 $\delta_3<1/2$ 且 $\delta_*<1/2$，因此 $np_3\to0$ 且 $nr^2\to0$，从而二元归一化错误也趋于 0。

**一个更强但非必要的精确恢复充分条件：** 若 $\delta_*<0$，则 $\mathbb E N_{\rm false,3}\to0$ 且 $\mathbb E N_{\rm hid,2}\to0$。Markov 不等式保证两种错误事件同时不发生的概率趋于 1，因此该简单估计器实现联合精确恢复。

不得将 $\delta_*<0$ 写为最优阈值。精确恢复的充分区域和 T3 的必要区域之间仍有缺口。三元近似恢复条件与 R7 的 d=3 结论及 R6 噪声通道对应；这是理论基线而非独立首创。R6 的相关反面结论在对应参数范围内也可用于三元恢复，因为 $G$ 是纯三元投影再以概率 $p_2$ 添加非投影边的通道。核对原文参数范围后才能画不可恢复区域，临界线不外推。

### T6. 异质背景的精确虚假结构率及风险界（建议优先研究）

条件于固定的参数 $\Theta$（含社区、节点倾向等），假设各二元及高阶候选独立，但概率可因候选而异。2/3 阶模型：

$$D_a\sim\mathrm{Bern}(\rho_a),\quad z_e\sim\mathrm{Bern}(\pi_e).$$

$$q_a=1-\prod_{e\supseteq a,|e|=3}(1-\pi_e),\quad \mathbb E N_{\rm hid,2}=\sum_a\rho_a q_a.$$

$$R_{2,\rm oracle}=\sum_a q_a\min(\rho_a,1-\rho_a),\quad U_{\rm exact,2}=\mathbb E_Z\prod_{a:c_a=1}\max(\rho_a,1-\rho_a).$$

对候选 $e=\{i,j,k\}$ 与其内部节点对 $a$，定义

$$r_{a,-e}=1-(1-\rho_a)\prod_{f\supseteq a,\ |f|=3,\ f\ne e}(1-\pi_f).$$

由于排除 $e$ 后三组生成变量不相交：

$$\boxed{\mathbb E N_{\rm false,3}=\sum_{e\in\mathcal U_3}(1-\pi_e)\prod_{a\subset e,|a|=2}r_{a,-e}}.$$

它允许精确预测同一全局平均密度、不同社区背景下的假三角形数量。若 $\Theta$ 随机且未观测，以上先条件计算，再对 $\Theta$ 取期望，不能直接用边缘平均概率代入乘积。

对于纯二元背景且 $\pi_e=0$，$\mathbb E N_{\rm false,3}=\sum_{i<j<k}\rho_{ij}\rho_{ik}\rho_{jk}$；令 $P$ 是零对角对称背景概率矩阵，该量等于 $\mathrm{tr}(P^3)/6$。这为 E3 的纯二元负对照提供精确检查。

### T7. 逐候选高阶 Oracle Bayes 风险（连接理论和算法的新候选命题）

固定任意高阶候选 $e$，已知所有其他高阶变量 $Z_{-e}$ 和参数 $\Theta$，但未知真实二元边 $D$。令 $U_e=\{a\subseteq e:|a|=2,c_a(Z_{-e})=0\}$，即如果加入 $e$ 将首次覆盖的节点对集合。

令 $v_e=\prod_{a\in U_e}\rho_a$（空积为 1）。若 $z_e=1$，$U_e$ 中每个观测必为 1；若 $z_e=0$，这些观测独立为 Bernoulli($\rho_a$)。不在 $U_e$ 中的观测不提供关于 $z_e$ 的额外信息。只要其中任意一个观测为 0，即可确定 $z_e=0$；全部为 1 时发生二义性。

因此，在零一损失下，该 Oracle 的条件 Bayes 最小错误概率为

$$\boxed{r_e^{\rm oracle}(Z_{-e})=\min\{\pi_e,(1-\pi_e)v_e\}}.$$

证明：全部为 1 的观测对应两个联合概率分别为 $\pi_e$ 与 $(1-\pi_e)v_e$，其他观测只能由缺席结构产生。取较小联合概率就是最优错误率。

对任意不具有 Oracle 信息的重建算法，逐阶风险满足

$$\boxed{R_k=\mathbb E|\widehat{\mathcal E}_k\triangle\mathcal E_k|\ge\sum_{e\in\mathcal U_k}\mathbb E_{Z_{-e}}[r_e^{\rm oracle}(Z_{-e})]},\quad k\ge3.$$

这是给每个候选不同额外信息得到的风险下界，并非一个可实际运行且同时实现所有下界的算法，也不能把单候选风险相乘当作联合精确上界。

均匀 2/3 阶情形下，未被其他三元边覆盖的内部节点对数 $M_e=|U_e|\sim\mathrm{Bin}(3,t)$，其中 $t=(1-p_3)^{n-3}$。因此：

$$R_{3,\rm oracle}^{\rm coord}=\binom n3\sum_{m=0}^3\binom3m t^m(1-t)^{3-m}\min\{p_3,(1-p_3)p_2^m\}.$$

该有限规模表达式能够直接用于 E0/E1，比较算法风险与理论下界。它可能较松，不能据此宣称完整恢复阈值。对于异质 2/3 阶，可对三个覆盖 mask 的 8 种情况精确加权；$t_a=\prod_{f\supseteq a,f\ne e}(1-\pi_f)$，每个未覆盖 mask 的概率为 $\prod_{a\in U}t_a\prod_{a\notin U}(1-t_a)$。

额外诊断：在无噪声模型、背景已知时，$H(D\mid G,Z,\Theta)=\mathbb E_Z\sum_{a:c_a=1}h(\rho_a)$（条件熵，$h$ 为二元熵）。若给定固定的 $Z$，则去掉期望并按覆盖集合求和。这能量化二元结构剩余不确定性。加权投影 $W$ 给定真实 $Z$ 时可由 $D_a=W_a-m_a(Z)$ 唯一确定二元边；不代表未知 $Z$ 时也能唯一恢复。

### T8. 向任意阶推广的隐藏下界（可证明的初步推广）

对于指定阶数 $k\ge2$，设 $C_k^+=\{e\in\mathcal U_k:\exists f\in\mathcal E_{>k},e\subset f\}$。给 Oracle 所有不属于 $C_k^+$ 的结构以及所有高阶真实超边和参数。$C_k^+$ 内的 k 阶变量不改变二值投影，独立先验下仍保持其先验。若各阶生成概率均匀 $p_l$，则

$$P(e\in C_k^+)=1-\prod_{l=k+1}^L(1-p_l)^{\binom{n-k}{l-k}},$$
$$R_k\ge\binom nk\min(p_k,1-p_k)\Big[1-\prod_{l=k+1}^L(1-p_l)^{\binom{n-k}{l-k}}\Big].$$

$$P(\widehat H=H)\le\mathbb E[\max(p_k,1-p_k)^{|C_k^+|}].$$

这是由单个更大超边包含造成的隐藏下界；不涵盖多个超边联合覆盖。可进一步分析多阶临界指数，但不得直接套用 T3：需另行证明各覆盖集合集中、主导阶数及重复覆盖量级。作为扩展先验证有限 n 公式。

### 4.2 还未完成的理论目标（不要在代码报告中标为定理）

- P1：完整混合阶数联合精确恢复相图；在 T3/T5 间的缺口中分析最小歧义 motif、概率集中、可达算法与下界。
- P2：不同阶数和度/社区异质性共同增长时，逐阶风险和恢复阈值的最优性；不能以平均密度替代全部异质性。
- P3：未知背景与高阶结构联合可辨识性。若背景概率每对自由变化，模型可用二元边解释任意观测；需要受限参数、先验与模型失配检验。
- P4：高阶重叠条件下的计算复杂度、后验混合和可控近似误差。不要从局部最优推断全局最优。

## 5. Part III：异质背景生成模型与可实施的推断

### 5.1 主生成机制

独立二元关系 $D_a\sim\mathrm{Bern}(\rho_a)$；独立高阶边 $z_e\sim\mathrm{Bern}(\pi_e)$，给定参数条件独立。无噪声图：$G_a=D_a\lor c_a(Z)$。

背景采用逐级嵌套（先实现简单版本）：

- H0：$\rho_{ij}=\sigma(\alpha)$。
- H1：$\rho_{ij}=\sigma(\alpha+u_i+u_j)$。
- H2：$\rho_{ij}=\sigma(\alpha+K_{g_i g_j})$。
- H3：$\rho_{ij}=\sigma(\alpha+u_i+u_j+K_{g_i g_j})$。

$K$ 对称；设 $\sum_i u_i=0$；固定一个 block 截距为 0 或采用明确的加权零和约束，避免与全局截距重合。使用高斯岭先验或正则约束 $u,K$；若节点倾向与社区项存在额外不可辨识性（例如社区内共同偏移），可令每个社区的 $u$ 均值为零并把共同偏移吸收至 $K$，或明确仅用正则化选择参数表示。评价背景主要使用 $\rho_{ij}$ 而非潜变量符号/标签。

高阶先验默认 $\pi_e=\pi_k$（按大小分组），避免候选级自由参数吸收噪声。可使用 Beta$(a_k,b_k)$ 超先验；稀疏先验均值用预先固定的期望高阶度 $d_k^0$ 设置：$\pi_k^0=d_k^0/\binom{n-1}{k-1}$（需合法）。默认 $d_k^0=1$，先验强度 $a_k+b_k$ 建议用 $\binom{n-1}{k-1}$ 的数量级作为初始实验，另做 0.1、1、10 倍敏感性；不是由真值估计。主实验同时报告固定先验与估计先验的版本。数值计算中避免 $\rho,\pi$ 恰为 0 或 1，理论/极端测试单独处理边界。

### 5.2 解析边缘化（重要：后验精确对应生成模型）

给定 $Z$ 和背景参数，对独立 $D$ 求和：

$$q_a(Z)=P(G_a=1\mid Z,\Theta)=\rho_a+(1-\rho_a)c_a(Z).$$

$$P(G\mid Z,\Theta)=\prod_a q_a(Z)^{G_a}(1-q_a(Z))^{1-G_a}.$$

无噪声时只允许观测图的完整 clique 作为高阶候选（包括非极大 clique）。候选全集之外的变量在后验中固定为零；在计算参数学习时不能忘记它们的先验因子。候选集不是所有极大团，也不是只取每节点 top-K。候选可行性不等于真实性。

记 $\mathcal C=\cup_{k=3}^L\{e\in\mathcal U_k:\forall a\subseteq e,G_a=1\}$，定义 $S=\{e\in\mathcal C:z_e=1\}$。在参数固定时，忽略与 $S$ 无关的常数，

$$\boxed{F(S)=\log P(S\mid G,\Theta)+\mathrm{const}=\sum_{a:G_a=1}c_a(S)\,w_a+\sum_{e\in S}\eta_e},$$

其中 $w_a=-\log\rho_a\ge0$，$\eta_e=\log[\pi_e/(1-\pi_e)]$。这里 $w_a$ 为似然权重，不是第 2 节共同包含计数 $W_a$；代码用 `pair_log_weight` 避免混淆。

证明：未覆盖的观测边似然为 $\rho_a$；被覆盖的为 1；非观测边不允许被覆盖，似然为 $1-\rho_a$；先验 log odds 加总。注意覆盖只计一次，但允许多个超边重叠存在，不是强制给一条观测边指定唯一归属。

对增加候选 $e\notin S$ 的精确 log posterior 增量：

$$\Delta_e^+(S)=\eta_e+\sum_{a\subseteq e,|a|=2,m_a(S)=0}w_a.$$

对移除 $e\in S$：

$$\Delta_e^-(S)=-\eta_e-\sum_{a\subseteq e,|a|=2,m_a(S)=1}w_a.$$

固定其他候选时，条件存在概率为 $\sigma(\eta_e+\sum_{a\in U_e}w_a)$（若任何内部节点对不存在，硬投影下概率为 0）。这与 T7 的全 1 观测 Bayes 判定一致。

例：先验 $\pi_e=0.01$，一个完整三角形且三个节点对均首次覆盖。若 $\rho=0.9$，条件后验 odds $=(0.01/0.99)/0.9^3$，约 0.0139；若 $\rho=0.02$，odds 约 1262.6。它说明模型在不同背景下产生不同结构偏好，不能说明跨社区三角形必然是真实群体事件。

### 5.3 可分解结构与精确优化（已有工具，新增明确实现路线）

**性质 A（次模性）：** 对 $S\subseteq T$ 与 $e\notin T$，$e$ 在 $T$ 中新覆盖的节点对是 $S$ 中新覆盖节点对的子集，因此 $\Delta_e^+(S)\ge\Delta_e^+(T)$。$F$ 是次模集合函数；由于 $\eta_e$ 通常为负，$F$ 不保证单调，也不保证简单贪心全局最优。不要随意使用单调次模最大化的 $1-1/e$ 保证。

**性质 B（条件后验分解）：** 构建候选冲突图：候选超边为顶点，两个候选共享至少一个节点对时连边。不同连通分量覆盖的节点对不相交，在固定背景及独立先验参数下 $F(S)=\sum_jF_j(S_j)$，故条件后验按分量因子分解，高阶边缘化 MAP 与 partition function 可以分别求解（$\log Z_{\rm norm}=\sum_j\log Z_j$，忽略共同常数）。只共享一个节点不构成冲突。若将共享参数积分掉或引入依赖先验，则不再有无条件分解。

实现上用 `pair_to_candidates` 倒排表 + union-find，无需构建稠密候选冲突图。记录分量大小分布、最大分量、精确解覆盖候选比例。小分量可穷举，较大分量使用 Gibbs/MH。分量分解类似既有团覆盖/局部子问题思路，不应独立声称原创。

**高阶边缘 MAP 的整数规划对照：** 引入 $y_a\in\{0,1\}$ 表示覆盖。最大化

$$\sum_{a:G_a=1}w_a y_a+\sum_{e\in\mathcal C}\eta_e z_e$$

约束 $y_a\le\sum_{e\supseteq a}z_e$，对每个 incidence $y_a\ge z_e$，所有变量为二元。空覆盖令 $y_a=0$。使用 scipy.optimize.milp/HiGHS（或等价 MILP 求解器）并记录 optimality gap、time limit、status。它求的是**边缘化 D 后的高阶 MAP**，不是联合超图 MAP。

### 5.4 采样与输出必须区分的三个决策目标

**Gibbs（固定参数）：** 随机顺序扫描候选；每次将当前候选从覆盖计数中暂时移除（如果存在），计算其他候选的 $m_a$，再按精确条件概率采样是否存在，并更新计数。候选 $z_e$ 为 0/1。无噪声可行候选都可自由组合，$0<\pi,\rho<1$ 时单点 Gibbs 在有限状态空间不可约且非周期；不等于有限时间一定混合良好。候选每次更新成本 $O(\binom{|e|}2)$。

**推断输出：**

1. 边缘概率 $\widehat p_e=P(z_e=1\mid G)$（通过精确求和或 Gibbs 后验均值）；用于 AP、Brier、NLL、边缘 Hamming 风险最优决策。
2. 边缘化高阶 MAP $S^*=\arg\max F(S)$；对 $D$ 使用给定 $S^*$ 的条件众数可得可行超图，但它不一定是联合 MAP。
3. 联合 MAP 如需实现，固定 $Z$ 后，未覆盖的节点对 $D=G$，覆盖处 $D$ 取 Bernoulli($\rho_a$) 的众数，因此联合 MAP 目标为 $F(S)+\sum_{a:c_a=1}\log\max(\rho_a,1-\rho_a)$（常数忽略）。单独命名 `joint_map`，不要混淆。

二元边缘概率对于 $G_a=1$、固定参数：

$$s_a=P(c_a=1\mid G,\Theta),\qquad \boxed{P(D_a=1\mid G,\Theta)=1-(1-\rho_a)s_a}.$$

$G_a=0$ 时 $P(D_a=1|G)=0$。实现利用每次采样的 `cover_count > 0` 直接估计 $s_a$，不能将边缘超边概率代入 $1-\prod(1-p_e)$（后验超边通常相关）。若参数采样，计算 $\mathbb E[1-(1-\rho_a)s_a(\Theta)\mid G]$ 或每次样本的条件二元概率再平均。

逐超边阈值 0.5 在等代价对称差损失下是边缘 Bayes 决策，但可能导致最终集合投影不完全一致；F1 最优阈值不是一般等于 0.5。主实验同时报告 `marginal_0.5` 与 `feasible_map` 两类输出的恢复指标及投影差异；可选 `feasible_hamming` 用所有候选（包括二元）在 $Bz\ge1$ 约束下最大化 $\sum_e(2\widehat p_e-1)z_e$，该目标给出投影一致约束下的 Hamming Bayes 决策。不要为提高指标用真值选择阈值。

### 5.5 背景未知时：先实现经验贝叶斯/正则化 MCEM，再考虑全贝叶斯

不要直接将普通图度当成真二元度。它只能用于初始化。采用多个初始化（无高阶、贪心覆盖、高阶先验抽样）以及若干先验强度。已知参数实验成功后才开发本节。

E-step：给定当前 $\rho,\pi$，使用精确/采样后验计算 $\tau_e=\mathbb E[z_e|G]$、$s_a$ 与 $d_a=\mathbb E[D_a|G]$（上式）。

M-step：最大化完整数据期望对数似然加参数先验：

$$Q(\alpha,u,K)=\sum_{a}[d_a\log\rho_a+(1-d_a)\log(1-\rho_a)]-\tfrac{\lambda_u}{2}\|u\|_2^2-\tfrac{\lambda_K}{2}\|K\|_F^2.$$

使用 L-BFGS 等优化器；固定社区标签时是带线性参数约束的凹优化（负目标凸），联合未知标签时不保证凸或全局最优。所有 $\binom n2$ 节点对均属于背景拟合，非边不能丢弃。大图可使用固定负样本抽样并按抽样概率加权，明确记录近似及种子。

若高阶先验按 k 阶独立 Beta$(a_k,b_k)$，完整候选全集大小 $N_k=\binom nk$，以 MAP 更新为例：

$$\pi_k^{new}=\frac{\sum_{e\in\mathcal C_k}\tau_e+a_k-1}{N_k+a_k+b_k-2}$$

仅在内部众数存在（两侧有效形状 >1）时使用此式；否则按边界最大值或带下界的正则化优化处理。可采用 $(a_k+\sum\tau)/(a_k+b_k+N_k)$ 作为稳定的平滑更新，但在 MCEM 中它不是严格的 MAP M-step，必须另标为近似经验更新，不能声称单调 EM。分母不能使用 clique 候选数替代全集大小；非 clique 的后验 z 为 0。后验预测需要考虑参数不确定性时，不能把 plug-in 结果描述为完整贝叶斯后验。

**未知社区：** 用 Leiden/Louvain 或谱聚类仅从观测图初始化，固定标签运行条件模型为可复现的第一版（分别标 `estimated_partition_fixed`）。默认候选分辨率 {0.5,1,2}，预先固定主配置 1；比较不同分辨率作为敏感性。第二版可对推断出的二元期望网络迭代更新标签，或采用完整 block model 后验；这一步不保证目标上升，须记录近似、评分及停止原因。不能用真实社区选择最优配置。

**收敛：** 精确 EM 可检验边缘 log evidence + 参数先验单调性；MCEM 有采样误差，不要求每次严格单调。可使用小分量精确 evidence 检验；大分量跟踪 Q、参数变化、结构样本统计量、多个初始化差异，报告不稳定。初始 20–50 outer iterations，连续 3 次相对参数/目标变化 <1e-3 可作为工程停止条件，不能等同于理论收敛证明。所有 hyperparameters 固定在开发集或事先声明的范围内。

**全贝叶斯可选：** $Z$、$\Theta$ 交替抽样。若用 Beta 先验并显式采样 Z，则 $\pi_k|Z\sim\mathrm{Beta}(a_k+|S_k|,b_k+N_k-|S_k|)$；背景可先采样隐藏 $D$ 再用 MCMC 更新 logistic 参数。主要方法先使用 plug-in，并清楚标注其校准局限。

### 5.6 背景估计误差传播：可验证的简单稳健性结论

对固定 $Z_{-e}$，若 $\rho_a,\widetilde\rho_a\ge\epsilon>0$，则由均值定理

$$|\widetilde\Delta_e-\Delta_e|\le |\widetilde\eta_e-\eta_e|+\epsilon^{-1}\sum_{a\in U_e}|\widetilde\rho_a-\rho_a|.$$

由于 sigmoid 的全局 Lipschitz 常数为 1/4，条件后验概率误差至多为上界的 1/4（也可截到 1）。若真实条件 log odds 的绝对值大于该上界，0.5 阈值的条件决策不变。该结论仅针对固定其他结构的条件概率；不能直接推出整体后验误差或精确恢复。稀疏网络 $\epsilon$ 很小时界可能松；可改用 log 概率误差 $\sum|\log\widetilde\rho-\log\rho|$ 直接计算。E3 记录 log odds margin 与实际误判变化。

### 5.7 可选带噪扩展（主任务完成后）

$P(A_a=1|G_a=1)=s$，$P(A_a=1|G_a=0)=f$，条件于 $G$ 各节点对观测独立，$0\le f<s\le1$。

$$P(A_a=1|Z,\Theta)=f+(s-f)[\rho_a+(1-\rho_a)c_a].$$

令 $q_a^0=f+(s-f)\rho_a$，$q_a^1=s$。覆盖权重替换为

$$w_a(A)=A_a\log(q_a^1/q_a^0)+(1-A_a)\log[(1-q_a^1)/(1-q_a^0)].$$

在非退化噪声参数下，目标仍是覆盖权重加先验 log odds，但是 $w_a$ 可能为负，因此 第 5.3 节次模性不再一般成立。无噪声时应走硬约束分支，避免无穷值/NaN。不可沿用无噪声的 `D=G` 后验公式：给定 $c=1$，$P(D=1|A,Z)=\rho_a$；给定 $c=0$，二元后验由 Bernoulli 检测模型得出：

$$P(D=1|A=a,c=0)=\frac{\rho s^a(1-s)^{1-a}}{\rho s^a(1-s)^{1-a}+(1-\rho)f^a(1-f)^{1-a}}.$$

然后对 $Z$ 平均。带噪候选需包含不完整 clique（例如三元候选至少 2 条观察边；小 n 可全部枚举），报告候选 recall；无候选不等于不存在真实高阶边。已知噪声参数与未知噪声推断分别报告。R6 的噪声阈值不能直接用于任意异质/相关噪声。

## 6. 工程实现规范

### 6.1 推荐项目结构（可调整，但必须有等价职责分离）

```text
hypergraph_reconstruction/
  README.md
  pyproject.toml / requirements.lock
  configs/
    e0.yaml  e1_smoke.yaml  e1_full.yaml  e2.yaml  e3.yaml
    e4.yaml  e5.yaml  e6.yaml
  src/
    data/          # hypergraph IO, projection, synthetic generators, real datasets
    theory/        # exact expectation, oracle bounds, analytic phase regions
    candidates/    # clique enumeration, incomplete candidates, pair incidence
    models/        # homogeneous/degree/block background, likelihood, prior
    inference/     # exact component, Gibbs, MILP, local scoring, MCEM
    baselines/     # adapters, version metadata, standalone baseline code
    evaluation/    # exact set metrics, error strata, calibration, runtime
    experiments/   # E0–E6 runners, plots and aggregations
  tests/
  data/{raw,processed}/
  runs/<experiment>/<config_hash>/<instance_id>/<method>/<seed>/
  reports/
  research_log.md
  proof_log.md
  literature_novelty.md
  results_manifest.json
```

建议 Python 3.11+、NumPy、SciPy、NetworkX（初期）及 igraph/graph-tool（扩展），pandas、matplotlib、pytest；可选 Numba、joblib、leidenalg。固定实际依赖版本，不预设 GPU 必需。对 graph-tool 等编译依赖允许独立环境，用统一交换格式连接。禁止用库的默认二元投影替代本文件明确的投影定义而不测试。

### 6.2 核心接口

```python
# Pseudocode interface, not an implementation
class Hypergraph:
    n: int
    edges: set[tuple[int, ...]]

def project(h: Hypergraph) -> tuple[PairSet, PairCountMap]: ...
def sample_uniform(n, p_by_size, rng) -> Hypergraph: ...
def sample_heterogeneous(n, rho_spec, pi_spec, rng) -> Hypergraph: ...
def enumerate_candidates(graph, max_order, policy) -> CandidateIndex: ...
def theoretical_stats(n, p2, p3) -> dict: ...
def exact_posterior(graph, candidates, rho, pi) -> PosteriorResult: ...
def gibbs_posterior(graph, candidates, rho, pi, config, rng) -> PosteriorResult: ...
def fit_background(graph, candidates, config, rng) -> FitResult: ...
def reconstruct(graph, public_config, rng) -> Prediction: ...
def evaluate(prediction, truth, graph, evaluation_config) -> dict: ...
```

`reconstruct` 不得接受 `truth` 或合成参数真值；Oracle adapter 是独立入口，并在 manifest 中明确 `information_regime=oracle`。所有实验方法共用同一份输入图，不同方法不能重新生成各自的测试实例。

### 6.3 独立随机生成与效率

均匀生成器可对每个阶数先采样 $K_k\sim\mathrm{Bin}(\binom nk,p_k)$，再在全部候选的组合编号中均匀无放回采样 $K_k$ 个索引，unrank 成排序节点集合。这与逐候选独立 Bernoulli 完全等价，因为在给定 K 下所有集合等概率。单纯固定 $K_k=\mathbb E K_k$ 或只采 Poisson 数量属于不同生成模型，不能用于验证 Bernoulli 精确期望。可用 Floyd sampling 或安全的大整数索引抽样，不创建长度为 $\binom nk$ 的数组。异质模型用分块 Bernoulli 或按上界 thinning（明确证明采样概率）生成。生成速度与推断速度分开统计。

计算 $1-(1-p)^m$ 使用 `-expm1(m*log1p(-p))`；风险上界用 log product；组合数用 `math.comb` 或 log-gamma。注意 p=0、1 的单独分支。后验 log normalizer 用 `logsumexp`。图的非边集合可用隐式补集。

候选枚举优先采用邻接集合交集 / degeneracy ordering；L=3 直接三角形枚举，L=4/5 递归限制阶数。极大团基线必须单独实现。不把内存上限截断后的候选集称为完整候选；如设置上限（建议初期 100,000 候选或 2 GiB），返回 `truncated`/`oom_risk` 状态，记录覆盖真超边比例，仅作近似实验。

### 6.4 精确推断与 Gibbs 开发流程

```text
INPUT graph, rho, pi, L
C = all observed cliques of sizes 3..L
index = inverse list mapping each pair to all candidate ids
components = union-find via index
for each component:
    if size <= 18 (configurable; memory check):
        enumerate all subsets; compute F and exact marginals via logsumexp
    else:
        run independent Gibbs chains with different starts
        for each sweep:
            shuffle candidates
            for e:
                remove current e from cover_count if selected
                score = logit(pi[e]) + sum(-log(rho[a]) for a in e.pairs
                                             if cover_count[a] == 0)
                sample z[e] ~ Bernoulli(sigmoid(score))
                if selected: increment cover_count on its pairs
        after burn-in: accumulate inclusion and pair-cover indicators
combine conditional component results
compute dyad posterior using coverage marginals
return scores, feasible MAP/approx MAP, marginal decisions and diagnostics
```

初始建议 4 chains、500 burn-in sweeps、1000 retained sweeps，dense candidate 分量可按预算减少并标记；根据 ESS、rank-normalized split R-hat（有定义的非恒定序列）、不同初始化、log score 和超边数量轨迹决定是否增加预算。记录对重要候选与分量统计的 ESS，不要求对所有常量概率计算 R-hat；这些工程阈值不能保证收敛。局部贪心/多起点 MAP 作为快速版本；精确/MILP 仅在验证或预算允许时使用，超时标 `approx_map`。最终概率来自精确/采样而不是把 MAP 的 0/1 输出称作概率。

### 6.5 数据与结果存储契约

每个合成/真实实例创建 `graph.json`（n、普通边、公开任务设定）和单独 `truth.json`（原始超边集合及生成参数，仅 evaluation/Oracle 读取）。可采用 Parquet/NPZ 以适配大图，schema 不变。

每次运行必须记录：`dataset_id, instance_id, generator, graph_seed, method_seed, config_hash, code_commit, input_sha256, n, L, num_true_by_size (evaluation only), num_candidates_by_size, information_regime, inference_kind, wall_seconds, cpu_seconds, peak_rss_bytes, status, error_reason`。

输出至少包括 `predicted_hyperedges.jsonl`、`posterior_scores.parquet`（可用稀疏表示，明确默认非候选分数）、`metrics.json`、`diagnostics.json`。参数学习日志、采样诊断、候选截断、原始计时、理论预测和不确定性单独保存。真值文件不传给 baseline adapters，不允许通过文件名/目录中隐藏的真实参数作弊。

## 7. E0：数学与实现正确性验证（第一道门槛）

### 7.1 精确穷举测试

对 n=3/4 全部候选 2/3 阶变量枚举；n=4 有 6 个二元候选和 4 个三元候选，共 1024 个状态。n=5 有 20 个变量、约 104 万状态，仅用于少量扩展并按内存流式处理。对固定概率可枚举完整生成分布，从而直接计算所有图的概率、条件后验、Bayes 风险等。

| ID | 输入/操作 | 验收标准 |
|---|---|---|
| E0-01 | n=3，所有 16 个超图状态 | 完全三角形原像恰有 9 个；概率总和为 1 |
| E0-02 | 嵌套、重叠、加权反例 | 删除隐藏边二值投影不变；三元列等于三个二元列和；加权仍有歧义 |
| E0-03 | 固定已知 Z，穷举 D | 覆盖集合内原像为 $2^M$，后验 Bernoulli 与先验相同 |
| E0-04 | n=4，p2=.15,p3=.2 及异质 rho/pi | 穷举期望隐藏数、假三角形数、Oracle 风险与 T2/T4/T6/T7 相符 |
| E0-05 | 完整 joint 后验 vs 边缘化后验 | 对所有非零概率图，高阶边缘后验一致；二元边缘公式一致 |
| E0-06 | 所有候选状态的 add/remove | 局部 delta 等于重算全局 F 的差；Gibbs 条件概率与穷举条件后验一致 |
| E0-07 | 两个不共享节点对的候选分量 | 分量 log normalizer、边缘概率、MAP 等于整体穷举；共享一个节点不应错误合并 |
| E0-08 | n=4 多组概率 | 实际 Bayes 最优二元、三元风险不低于对应 Oracle 下界；实际最优联合精确率不超过 T2 上界 |
| E0-09 | n=4，L=4，含嵌套 | T8 包含概率与风险下界正确；验证 T4 不应直接套用到 L=4 |
| E0-10 | exact vs MILP | 小图目标一致，最优解可能不唯一；分别验证 joint MAP 与 marginal MAP |
| E0-11 | exact vs Gibbs | 小图边缘、覆盖概率和主要状态概率在 Monte Carlo 误差允许范围内一致 |
| E0-12 | 退化、异常输入 | 空图、全图、单个高阶边、纯二元、纯三元、p=0/1、孤立节点、重复节点、非法输入、截断，正确处理且不产生 NaN |
| E0-13 | 带噪 n=3/4 | 完整二元边缘化与带噪公式一致；校验非边候选不应被硬排除 |
| E0-14 | T5 随机实例 | FN3=0、FP2=0；所有预测二元边为真实 D 的子集；理论风险界成立（期望） |

精确公式默认 `atol=1e-10, rtol=1e-8`。采样比较使用误差区间而非机械要求每次落在固定阈值；例如小图主边缘 MAE <0.02 作为初始工程目标，结合 ESS 和重复链检验。不收敛需增加预算或标记失败。总变差距离 $TV(P,Q)=\frac12\sum_h|P(h)-Q(h)|$ 仅用于可穷举状态的分布比较。

### 7.2 蒙特卡洛公式验证

先固定 n=20、50、100，选择 6–10 组 p2/p3，重复 500–2000 个独立实例（小 n）。逐组计算均值、标准误差、95% CI 和理论值。极稀有事件若均值为零但理论为正，不能直接判定失败；增加样本或使用精确穷举。记录理论值为零时的绝对误差。对多个测试的偶然显著差异做解释，避免逐点 CI 检验的伪失败。

**E0 验收：** 所有确定性单元测试通过；小规模 exact posterior 一致；随机统计结果在合理 MC 误差内。任何理论/实现冲突必须先调查再运行 E1。

## 8. E1：混合阶数恢复边界（第二道门槛）

### 8.1 目标及计算预算

- 验证隐藏数、假三角形数及 Oracle 风险的有限规模理论值。
- 分别观察 exact recovery、各阶 near-exact recovery，明确必要/充分条件间的未知区域。
- 检验同一生成模型下理论限制与算法误差，避免把算法失败当作信息论不可能。

| 参数 | Smoke / 优先运行 | 完整建议 |
|---|---|---|
| n | 50, 100, 300 | 100, 300, 1000, 3000；更大仅统计生成/Oracle |
| δ2, δ3 | {-0.4, 0, 0.2, 0.4, 0.6} | -0.6 到 0.8，步长 0.2；边界附近步长 0.05 |
| c2, c3 | 1,1 | 0.5,1,2 的敏感性，概率合法才运行 |
| repetitions | 10–20 | 理论统计 100 或以上；复杂算法重点格点 30–50 |
| input | 纯二值无噪 | 同一真值的 W 作为额外信息对照，仅选定场景 |

先跑 theory+TrianglesResidual+Oracle 的全网格，再挑边界和难例运行完整推断。不要在 n=3000 每个网格点都强行枚举所有候选或跑所有 MCMC。按可观测候选数和内存预算提前设定复杂度上限并报告跳过区域；不能因性能差临时删点。

### 8.2 重点参数点（以 T3/T5 判定，不预设有限规模性能）

| 场景 | δ2 | δ3 | 预期理论性质 |
|---|---:|---:|---|
| A | -0.4 | -0.4 | T5 的联合精确充分条件满足 |
| B | 0.2 | 0.3 | T3 排除联合精确，T5 允许两阶近似完整 |
| C | 0.6 | 0.1 | T3 排除联合精确；T5 不适用；R6 对应区间的三元恢复限制需核对 |
| D | 0.1 | 0.65 | T3 排除联合精确；三元密度高，已有固定阶数理论限制 |
| E | -0.3 | 0.3 | T3 临界点上界 $e^{-c_2c_3/2}$，T5 近似恢复可达 |
| F | -0.6 | 0.3 | T3 隐藏限制消失，但不保证联合精确；T5 近似恢复可达 |
| G | 0.3 | -0.6 | T3 隐藏限制消失，T5 不给近似恢复保证；考察二元虚假三角形 |

### 8.3 E1 子实验与输出

| ID | 做什么 | 主指标/图 |
|---|---|---|
| E1-1 | 固定 n 扫描 p2,p3；独立生成 | 理论与实际隐藏/假三角形数，CI |
| E1-2 | 在 δ2+δ3 为负、零、正的点增大 n | Oracle exact ceiling、联合与各阶经验 exact success（Wilson CI） |
| E1-3 | 对每阶对称差计算经验均值及理论风险 | $R_2,R_3,\ell_2,\ell_3$、excess risk、T7 三元下界 |
| E1-4 | 三角形估计器验证近似恢复充分条件 | $\ell_2,\ell_3$ 对 n 的趋势与相图 |
| E1-5 | 纯固定阶数基线（单独生成） | R4/R5 的已知阈值趋势，仅做 sanity check |
| E1-6 | 二值与共同包含次数对照 | 在已知 Z 的 Oracle 下 W 恢复 D 完全正确；未知 Z 的加权实验仅作为扩展 |
| E1-7 | L=4/5 的嵌套风险实验 | T8 的有限期望与 Oracle ceiling，不直接推断新渐近阈值 |

相图必须以数值不等式计算边界，而不是手绘猜测。分开绘制联合 exact 与逐阶 near-exact；T3 排除区、T5 充分区、未知区明确区分；已有文献的不可恢复线标明原模型及适用参数域。若有限 n 未显示渐近趋势，报告有限规模限制，不能直接宣布定理错误。

## 9. E2：结构歧义、嵌套与重叠实验

### 9.1 生成对照 S1–S4

固定 n={100,300,1000}、最大阶数 L={3,4,5}（先 L=3）、各阶超边数量目标和随机种子。以下生成器是受控压力测试，不满足 S0 独立生成时不得套用其风险公式。

- S1 低重叠：逐次均匀生成高阶候选，拒绝与已有高阶超边共享节点对的候选；如果在指定预算内无法达到目标，报告失败，不改变真值数量后隐瞒。
- S2 高重叠：高阶边以概率 ω 选择已有高阶边的一个节点对作为 anchor，补充其他节点；否则均匀抽样。ω={0,.25,.5,.75,1}，去重并记录实际共享对比例，而非把 ω 当作真实重叠程度。
- S3 嵌套：先生成高阶边，再按计划比例 ν 从其内部节点对中抽取真实独立二元边，剩余二元边从外部节点对抽取。ν={0,.1,.3,.5,.8}，只有在可用组合数足够时执行；L=4/5 可同样嵌套三元边。实际 `hidden` 比例按投影重算。
- S4 虚假 clique：选择不是真实三元边、且尚未被选作同类 motif 的三节点集合，将三条独立二元边植入；控制植入数并从普通二元边预算中扣除。另构造由其他三元边联合投影产生的假三角形。注意随机背景也会产生额外 motif，真实统计以最终图为准。

实验中尽可能匹配各阶真值数量，记录投影密度及度分布。增加受控的投影密度匹配分析（例如根据生成器的可观测投影密度区间接受样本，不根据算法结果选样）。匹配会改变样本分布，单独标记，不用独立随机理论解释。

### 9.2 关键对照与指标

- 按 `hidden/nested/nonhidden`、超边大小、其他高阶覆盖数、私有节点对数分层报告 recall、AP 和错误数；不能用高 hidden recall 单独宣称解决不可辨识性。
- 比较均匀与异质背景、局部独立评分与全局后验，观察虚假 clique 率及精确分阶 F1；给出同一 precision 或 recall 工作点上的比较（只通过开发集选择阈值）。
- 真超图和替代结构具有同一 G 的配对负对照：两者用等先验随机选择，算法只读 G，应无法超过 0.5 的最优正确识别概率；避免把不同随机输入顺序当结构证据。
- 记录相同投影中不同真值对应的后验是否一致；这是泄漏检查和模型诚实性检查。

## 10. E3：异质背景验证（核心方法实验）

### 10.1 E3-1 节点异质性

生成 $u_i\sim N(0,\sigma_u^2)$，中心化后令 $\rho_{ij}=\sigma(\alpha+u_i+u_j)$。对给定目标平均背景密度 $\bar\rho$，用一维 bisection 求 $\alpha$ 使 $\sum_{i<j}\rho_{ij}/\binom n2=\bar\rho$，因为左侧严格单调。这样只改变异质性而非期望背景边总数。

- n={100,300,1000}；$\bar\rho$ 默认 {2/n,5/n,10/n}（平均背景度近似 2/5/10）；$\sigma_u$={0,.5,1,1.5,2}。
- 高阶边生成独立，默认三元期望节点超边度 $d_3\in\{.5,1,3\}$，用 $p_3=d_3/\binom{n-1}2$；再增加与 u 相关的高阶生成作为模型失配。
- 至少每组 20 独立网络，主条件 50，先使用 n=100/300 的部分组合避免全笛卡尔爆炸。
- 比较均匀 H0、节点 H1、真实 rho Oracle、估计 H1，以及外部基线。

### 10.2 E3-2 社区异质性

生成 K={2,4,8} 社区，可先等大后不等大。$K_{gg'}=\gamma\mathbf1[g=g']$，$\gamma\in\{0,1,2,4\}$ 为 log-odds 社区内优势，按同样方法校准 $\alpha$ 以保持平均背景密度。联合度/社区生成时加入中心化 u。真正跨社区高阶边和社区内高阶边均需要测试，不能只植入跨社区群组。

令三元候选的类型是 `within`、`cross` 或 `mixed`。按照指定类型权重抽样（均匀独立模式可按类型分别设 Bernoulli 概率，并校准期望高阶边数；固定数抽样另标为 controlled）。默认 within/cross 比例 {0, .5, 1}，记录实际计数。社区真值只用于 Oracle 或评价，主模型只从 G 初始化分区。报告按群组类型的 F1/AP3，防止模型提高跨社区性能却系统性漏掉社区内真超边。

### 10.3 E3-3 纯二元负对照

高阶边生成率为 0，但拟合算法不得被告知这一事实；对照组为具有相同背景配置且植入少量真实高阶边的网络。

指标：预测高阶边数量、至少产生 1 个 FP 的实验比例、假 clique FPR、后验校准（全为负时 AP 无定义/NA，不伪造 1）。用 T6 的 $\mathrm{tr}(P^3)/6$ 验证生成器期望假三角形数。通过与正对照的 paired recall 对比，排除“从不预测任何高阶边”导致虚假边率低的伪优势。

### 10.4 E3-4 背景估计误差与理论诊断

1. Oracle 已知 rho/pi（合成）对照均匀已知 mean rho/pi；固定高阶 prior 及推断算法，隔离背景模型价值。
2. 只估计 rho，固定同一 pi；再同时估计 rho/pi。报告逐步性能损失和收益。
3. `rho perturbation`: 在 logit 空间加入已知噪声或将 rho 与均匀密度混合，控制扰动幅度；记录 第 5.6 节的 conditional log-odds margin 和翻转率。
4. 在合成数据上以 MSE、pairwise log-loss、平均绝对 log-rho 误差评价背景估计；标签恢复仅可用 ARI/NMI，不能直接比较社区编号。
5. 做多初始化与先验敏感性，若相似 graph likelihood 对应明显不同的高阶重建，报告 model non-identifiability。

### 10.5 非同源生成机制（避免 inverse crime）

至少实现一类独立于拟合模型的生成器：优先 triangle-edge configuration 或 degree-conditioned stub matching（明确实现细节，去重/self-loop 策略及失败率）；另可使用 R2 所述分层 β-model、社区偏好超图、固定数量重叠生成或 degree-preserving rewiring 的纯二元图。

- 不能用与拟合模型完全相同的生成机制作为全部实验。
- 主实验生成器与评估指标固定后再比较算法；不得挑选只让本模型赢的参数组合。
- 如果 Oracle 背景与均匀背景相比无稳定优势，则停止扩大模型，分析假设错误、候选困难与先验主导。

## 11. E4–E6：消融、鲁棒性、真实数据与效率

### 11.1 E4 消融矩阵

| ID | 背景 | 推断 | 参数信息 | 对照目的 |
|---|---|---|---|---|
| M0 | 均匀 | 独立候选局部评分 | 估计/固定声明 | 基础 |
| M1 | 均匀 | 全局 posterior | 同 M0 | 全局推断贡献 |
| M2 | 节点倾向 | 全局 posterior | 从 G 估计 | 度异质性贡献 |
| M3 | 社区 | 全局 posterior | 从 G 估计 | 社区贡献 |
| M4 | 度+社区 | 独立候选局部评分 | 同 M5 的背景参数 | 全局推断对照 |
| M5 | 度+社区 | 全局 posterior | 从 G 估计 | 主模型 |
| M6a | 真实 rho | 全局 posterior | Oracle rho；pi 与 M5 一致 | 背景估计损失 |
| M6b | 真实 rho/pi | 全局 posterior | 完全参数 Oracle | 理想诊断 |

局部评分统一用第 5.2 节公式在其他候选均缺席时的 sigmoid；不要称该分数为全局后验。局部二元分数可使用明确标记的近似覆盖概率或阈值后的残差规则。为了只改变推断因素，至少做一组 M4/M5 使用完全相同的已固定 rho/pi。M2/M3/M5 的估计流程差异是方法整体差异，另做 Oracle 固定参数的消融以隔离贡献。

附加消融：固定 vs 学习高阶稀疏先验；精确组件 vs 全局 Gibbs（同目标）；小图 MILP vs greedy（同目标）；输出 joint MAP、marginal decisions、feasible Hamming 的比较。

### 11.2 E4 带噪压力测试（后置）

真实图的每条边以概率 s 保留，非边以概率 f 添加（独立）。建议 $s\in\{1,.95,.9,.8,.7\}$；令 $f=\gamma|E_G|/(\binom n2-|E_G|)$，$\gamma\in\{0,.05,.1,.2\}$，使期望错误边数为原边数的一定比例（空/全图特殊处理并验证 $f<s$）。真值的高阶结构与 D 不随观测噪声改变。

分别比较：硬投影原模型、噪声适配模型、支持不完整投影的 KL-MDL；已知 s/f 与估计 s/f 分开。使用相同噪声 realization；测量 candidate recall、分阶指标、观测/真实投影差异（真投影只在评价中可见）。相关缺失和结构性偏差只能作为模型失配实验。

### 11.3 E5 真实数据（先小后大）

从公开的真实高阶事件记录构造静态简单超图，不直接使用只有普通边的 Cora/CiteSeer/PubMed 作为 Ground Truth。

| 数据集 | 来源及语义 | 优先级 |
|---|---|---|
| contact-primary-school | https://www.cs.cornell.edu/~arb/data/contact-primary-school/；多人接触 simplex 记录 | 1 |
| contact-high-school | https://www.cs.cornell.edu/~arb/data/contact-high-school/；学校接触 | 1 |
| email-Eu | https://www.cs.cornell.edu/~arb/data/email-Eu/；按数据集定义构造的邮件群组 | 1 |
| coauth-DBLP | Cornell 数据主页中的 coauth-DBLP；论文作者集合 | 2，先受限窗口/子图 |
| phs-email-Enron | Cornell 数据主页中的 Enron hypergraph（不是 pvc 普通图） | 2 |
| 董事会、语言、Foursquare 等 | R1/R3 数据及 Netzschleuder，核对真实超边定义及下载版本后添加 | 扩展 |

统一预处理：

1. 保存原始下载地址、许可、checksum、原始文件。依据 nverts/simplices/times 的原始格式解析，严格检查记录数量与节点索引。
2. 按预先定义的时间窗口或子图协议选择原始事件（时间信息只用于数据构造/分割，不作为主算法输入）。同一事件集合去除重复节点，过滤 size<2，完全相同的超边集合去重。保持不同大小的嵌套事件，不进行 simplicial closure，不只保留极大超边。
3. 受限阶数实验：先删除 size>L 的真实超边，再从剩余超边构造 G。不要对大超边任意拆成三元边后仍宣称是原始真实三元边。节点范围事先固定，报告孤立节点与被过滤超边数量。
4. 子图限制：若按节点集合取样，主协议只保留完整位于该集合中的真实超边；不要把被截断的大群组自动视为真实小超边。另有截断协议需独立标记。
5. 若真实数据量过大，使用预先定义的早期连续时间窗口或固定种子节点采样；所有方法复用同一实例。记录完整网络规模和保留比例。
6. 真实数据的超边代表数据集定义下的共同事件；部分学校接触超边从两两记录构造，邮件群组也可能来自时间聚合，不必然是独立测量的不可约物理多体作用。

实际输入只给 G 与 n、L。独立开发图用于参数/阈值选择（可以为合成图；若使用有标签真实开发数据，必须另标 supervised tuning）。同一真实图多随机种子只反映算法随机性，不当作多个独立网络的统计证据；多时间窗/子图如重叠，报告相关性，不能直接独立 bootstrap。

数据统计表必须包含 n、投影边数、密度、各阶超边数、候选数、隐藏率、嵌套率、虚假候选比例、共享节点对率、度异质性（例如 CV）、最大候选分量。

### 11.4 E6 计算效率与可靠性

- 固定硬件、CPU threads、预算；报告 runtime、peak RSS、候选枚举与推断分开时间、候选数量、最大组件、ESS/second、收敛状态。
- 逐步 n={100,300,1000,3000}；按投影密度和候选分量大小分层。设置统一 time limit（smoke 120s，正式可 1800s，实际按算力预先固定）；报告 censored timeouts 及有效运行率。
- 校准、风险–覆盖曲线、分阶 hidden 与 nonhidden 误差、先验敏感性。对于固定参数精确后验，理论上在同分布重复实例中校准；未知参数 plug-in 不保证。
- 分量策略效率比较使用相同目标与参数；禁止因为截断候选而把信息损失误报为算法加速。

## 12. Baselines、对比公平性与评价指标

### 12.1 基线清单与适用条件

| ID | 名称 | 输入/信息 | 实现要求 |
|---|---|---|---|
| B0 | Pairwise only | G | 所有普通边视为二元；纯二元负对照 |
| B1 | All Cliques | G, L | 所有大小为 2 至 L 的 clique 均预测，作为高召回/低精度参考 |
| B2 | Triangles+Residual | G, L=3 | 所有三角形加未覆盖的二元边，严格对应 T5 |
| B3 | Maximal Cliques | G | 所有极大团；若大小>L，单独定义 capped maximal（在大小<=L 的可行团中不被更大允许团包含）并标明与原法不同 |
| B4 | Young et al. 2021 Bayesian-MDL | G | 优先作者公开实现（graph-tool），按原文多重超图推断；评价时投影为简单集合并记录重复数；最大阶数和默认设置核实 |
| B5 | R7 maximal clique estimator | G, target size k | R7 的原始逐阶算法，只取大小恰为 k 的极大团，k>=3；若加二元残差则标为扩展版本 |
| B6 | Zang et al. KL-MDL 2026 | G / noisy G | 作者代码，保留默认参数；检查输出归属及超边定义，L 限制适配单独标明 |
| B7 | Minimum preimage | G, known uniform d | COLT 固定阶数理论场景；混合版本最少超边数仅为自定义基线 |
| B8 | Homogeneous Bayesian | G | 本方案 H0，全局后验；隔离背景模型效应 |
| B9 | SHyRe | G + 已标注训练超图 | 独立监督组；不得与纯无监督主表等信息混比 |
| B10 | Lizotte et al. 2023 | 不确定整数计数 X | 只在独立计数实验使用，不能拿二值输入使其人为失配后作为优势 |
| Ours | Heterogeneity-aware Bayesian | G | M5；固定/估计/Oracle 清楚区分 |

第一批必须跑 B0/B1/B2/B3/B8 和 Ours；外部优先 B4、B6。B3/B5 在某些 L/k 设置下可能输出相同集合，不算两个独立算法胜利。若作者代码不可用、依赖失败或接口不匹配，先尝试可核验复现，明确 `faithful_reproduction` 或 `adapted` 或 `unavailable`；不得虚构作者结果。不能把局部评分当全局后验，或使用事后真值选择 K/阈值。参数已知的合成 Oracle 仅作为诊断，不能放入“公平方法排名”误导。

### 12.2 超边集合主指标

使用严格集合匹配（相同节点集合和大小才是真阳性）。令 TP=|Ehat∩E|、FP=|Ehat\E|、FN=|E\Ehat|：

$$P=TP/(TP+FP),\quad R=TP/(TP+FN),\quad F1=2TP/(2TP+FP+FN),\quad J=TP/(TP+FP+FN).$$

主表：$F1_3$（MVP 主高阶结构指标）、$AP_3$（具有排序分数的算法）、$F1_2$、$\ell_2,\ell_3$、高阶合并 micro-F1、整体 Jaccard、macro-F1（固定允许阶数的定义）。按 k 单独输出 precision/recall/F1/J/AP。对于 TP+FP+FN=0，F1/J 设 NA 并明确真值/预测均为空；precision/recall 分母为零同样 NA，另报空集正确率。macro 只对预先规定、指标有定义的阶数取平均，报告实际使用的阶数，不能让大量空阶提高结果；纯二元负对照主要报告 FP。

AP 使用非插值 average precision（例如 sklearn average_precision_score，处理 ties 的版本固定）；无正例记 NA。无概率/连续分数的基线只报告其确定集合指标，或标记 AP 为 binary-score AP（只含 0/1 排序，不能与连续概率混淆）。

### 12.3 候选宇宙与数据泄漏

- Full universe：所有 2..L 节点集合。无噪声情况下非 clique 概率为 0，可用组合计数隐式计算负例，不枚举巨量组合；若采用候选截断，遗漏的真实边作为 FN，未评分项按事先定义的默认最低分并报告 candidate recall。
- Feasible universe：所有原始 G 的可行 clique（不是每个方法自己的筛选后集合）；比较难负例上的 AP/Brier/NLL。带噪时使用共同、预定义的候选 universe（或小图全集），另报每方法候选 recall。
- 需要负例抽样时，同一组 sampled pairs/candidates 和 seed 用于所有方法；标明 `sampled AP` 不等于完整 AP；总体加权指标使用逆抽样概率。不能只报告均衡采样 AP 而隐藏实际正例比例。

### 12.4 理论与错误类型指标

$$\widehat\ell_k=\frac{\sum_{r=1}^R (FP_{k,r}+FN_{k,r})}{\sum_{r=1}^R |\mathcal E_{k,r}|},\quad \widehat P_{\rm exact}=R^{-1}\sum_r\mathbf1[\widehat H_r=H_r].$$

理论中 $\ell_k$ 是期望对称差除以期望真值数，使用 ratio-of-sums 估计，而不是逐实例比率的均值。若所有实例无正例则 NA。各阶 exact rate、整体 exact rate 分别报告。Oracle excess risk 在同分布重复实验上计算：$\widehat R_k-R_{k,\mathrm{oracle}}$；样本波动可能使其略为负值，报告 CI，不逐实例裁成 0。

$$R_{\mathrm{hidden},k}=\frac{|\widehat{\mathcal E}_k\cap\mathcal E_{\mathrm{hidden},k}|}{|\mathcal E_{\mathrm{hidden},k}|}.$$

$$FPR_{\mathrm{clique},k}=\frac{|\widehat{\mathcal E}_k\cap(\mathcal C_k(G)\setminus\mathcal E_k)|}{|\mathcal C_k(G)\setminus\mathcal E_k|}.$$

额外可重复定义：

- `nested_recall_k`：真实 k 阶超边严格包含于某个更大真实超边的召回率。
- `pure_dyad_confusion_3`：假三角形中，三个节点对均是真实 D 且三个节点对均未被任何真实高阶边覆盖者，被误预测为三元超边的比例。更宽松的“有三条二元边”条件可另报告但不要混用。
- `higher_induced_false_3`：假三角形且其三个节点对均被其他真实高阶超边覆盖的候选误判比例；混合类单独统计。L>3 时将单个更高阶包含导致的 false 三元候选与多个高阶联合覆盖分开。
- `pair_overlap_fraction`：在被高阶边覆盖的节点对中 $m_a\ge2$ 的比例。`private_pair_fraction(e)`：e 的节点对中，仅被 e 一条真实超边（包括 D 时须注明）覆盖的比例。
- `projection_violation`：$|\mathcal P(\widehat H)\triangle G|$；带噪时同时报告对 A 和真实 G 的差异。投影一致性不是超图恢复准确性。

所有分母为零返回 NA，同时保留分子、分母。分层指标可能高度相关，不能将每个候选视为独立重复实验。

### 12.5 后验概率、校准与选择性推断

$$BS_k=M_k^{-1}\sum_{e\in U_k}(p_e-z_e)^2,$$
$$NLL_k=-M_k^{-1}\sum_{e\in U_k}[z_e\log p_e+(1-z_e)\log(1-p_e)].$$

$U_k$ 需明确是 full 还是 feasible universe，$M_k=|U_k|$。数值 NLL 用预注册 epsilon（如 1e-12）clip，记录真实 0/1 反向错误次数；理论上的无限 log-loss 不可假装为有限。报告分阶 Brier、NLL、reliability diagrams（10 equal-mass bins；另报每 bin 数量）、ECE（分箱依赖，非唯一标准）。类别极不平衡时同时报告正/负例分层损失与候选 prevalence。

Risk-coverage：对固定候选集合，将置信度 $\max(p_e,1-p_e)$ 从高到低排序，对保留的候选报告 0/1 分类错误率，覆盖率为保留候选比例；按阶数报告，并额外画正预测 precision–retained true recall，避免大量易负例掩盖效果。记录对隐藏边的后验 entropy 与先验 entropy；只有当证据足以改变后验时才可声称信息增益。

### 12.6 统计比较方案

- 合成图以**独立真实网络实例**为统计单位；所有方法配对。多个算法种子在每图内先汇总，或做分层 bootstrap。主结果报均值/中位数及 95% CI，真实数据同时列各数据集原始值。
- 对关键对比 M5 vs B4/B6/B8、M5 vs M4 计算 paired differences、bootstrap CI（建议 2000 resamples）及效应量；可用配对置换检验。多指标/多比较需要控制 FDR 或标为 exploratory。不要凭 p<0.05 宣称科学重要性。
- 主指标预先固定为 F1_3、AP_3（可评分算法）、虚假 clique 率、逐阶归一化风险；校准与效率是次主指标。实质改善目标可设 F1_3 绝对提升 0.03 作为工程参考，而非理论保证。负例减少需同时检查 recall，不以人为选阈值牺牲所有真阳性。
- 对 exact success proportion 使用 Wilson CI；若 0/20，不等于真实概率为 0。渐近趋势至少观察多个 n，并报告有限样本偏差。
- 超时/失败不删除：主表单列运行成功率；同一可比子集上的分数须标明 n、数据集和覆盖率。不得用最优种子替代均值。

## 13. 实验运行顺序、验收门槛与研究决策

### 13.1 推荐执行阶段（可根据计算资源调整，不是承诺的完成时间）

| 阶段 | 任务 | 产物 | Gate |
|---|---|---|---|
| Phase 0（第1–2周） | 文献重查、数学定义、生成器、E0 | proof log、pytest、穷举结果 | 精确测试全部通过 |
| Phase 1（第2–4周） | E1 theory-only + 简单基线 + Oracle | 风险曲线、两类相图 | 观察与理论一致，边界解释准确 |
| Phase 2（第4–6周） | 固定参数 H0/H1/H2/H3、精确/Gibbs/MILP、E3 Oracle | 后验校准、背景对照 | 验证模型是否确有优势 |
| Phase 3（第6–8周） | 估计背景与 MCEM、E2/E3、M0–M6 | 分阶恢复、假结构控制、误差诊断 | 未知背景下仍有收益，或明确失败机制 |
| Phase 4（第8–10周） | E4 噪声/消融/失配、外部复现 | 稳健性、可比基线结果 | 不依赖同源生成/信息泄漏 |
| Phase 5（第10–12周） | E5/E6、文献更新、论文证据汇总 | 真实数据、效率、限制与证据矩阵 | 可支持或否定各研究假设 |

初期可以将 E0/E1 smoke 与 Oracle E3 在更小规模运行，以尽早否定错误方向；每个阶段单独配置、可断点续跑。

### 13.2 Go / No-go 判定

- **理论 Go：** T1–T8 证明在其假设下经独立审查，E0/E1 实现一致。若只是重复已有 theorem，应将其降为背景，不因实验验证就称原创。若找不到能比已有文献更强的结果，继续研究更紧的混合阶数恢复边界或明确转为实证研究。
- **方法 Go：** 已知背景下，异质模型在多个困难场景有稳定的高阶识别/校准收益；估计背景后仍保留有意义的收益；纯二元误判率减少而真高阶 recall 未严重下降；至少一个非同源生成机制上效果成立。
- **No-go 1：** Oracle 都无优势 → 不要开发更复杂的估计器；先检查生成模型、先验、候选和可辨识性。
- **No-go 2：** Oracle 有优势，估计背景无优势 → 重点研究背景与高阶结构混淆、分区估计、正则化及后验敏感性；不能拿 Oracle 成绩冒充实际结果。
- **No-go 3：** 性能仅在本模型生成数据改善 → 增加不同生成器、真实数据及失配诊断；调整方法主张。
- **No-go 4：** 某些结构理论上无证据可恢复 → 不强求 100% F1，报告不可辨识性与合理的不确定性。

### 13.3 论文主图/主表与证据链

| 结果 | 应证明什么 | 对应实验 |
|---|---|---|
| Fig.1 等价 motif、理论模型与投影 | 为什么跨阶数混淆 | T1/E0 |
| Fig.2 理论隐藏/假三角形期望、Oracle 风险 | 理论可核查、非单纯经验评分 | E0/E1 |
| Fig.3 两张相图（exact / near-exact） | 必要条件、充分条件与未知区 | E1 |
| Fig.4 背景强度/异质性 vs F1_3、假 clique 率 | 方法针对的痛点是否改善 | E3 |
| Fig.5 重叠、嵌套、分阶数性能与消融 | 是否处理结构歧义；哪些仍无法辨识 | E2/E4 |
| Fig.6 可靠性/风险–覆盖、先验敏感性 | 是否能够合理表达不确定性 | E6 |
| Fig.7 规模/分量大小 vs 时间、ESS | 计算可行性 | E6 |
| Table 1 数据结构统计 | 为什么各数据集难度不同 | E5 |
| Table 2–4 合成、真实、分阶及错误类型 | 可重复的恢复性能 | E1–E5 |
| Table 5 消融、失配、Oracle–estimated 差距 | 机制贡献与限制 | E3/E4 |

所有图从实际运行结果自动生成；理论线与实测点分别标注。任何预期图仅放在 research design，不放 Results。

## 14. 开发大模型首次执行清单（先做这些，不要一口气运行所有实验）

1. 初始化项目环境、记录依赖和代码版本；建立配置与数据契约。
2. 实现 2/3 阶简单超图生成器、投影、候选枚举、理论公式 T2/T4/T6/T7。
3. 写 n=3/4 精确穷举验证器和 E0-01 至 E0-08。先跑测试并给出实际通过/失败日志。
4. 实现 Triangles+Residual、Pairwise only、All Cliques、Maximal Cliques；校验指标与极端情况。
5. 实现固定参数的边缘后验目标、局部 delta、精确组件求解、Gibbs 和二元后验恢复；补齐 E0-09 至 E0-14（噪声 E0-13 可在对应模块开发时执行）。
6. 跑 E1 smoke；输出 CSV/JSON、理论风险曲线、必要/充分区相图、失败日志。汇报理论与实际是否一致，不要立即优化 F1。
7. 跑 E3 Oracle 小规模实验，固定背景与高阶先验对照，检查纯二元负例。随后决定是否继续实现未知背景 MCEM。
8. 再按照 Phase 3–5 扩展，不自动引入未授权的新算法模块。

首次研究报告模板：

```text
1. 本次实现与环境（commit、配置、实际耗时）
2. 理论测试（公式、预期、真实计算、容差、PASS/FAIL）
3. 生成器统计（实际 n、各阶边数、候选数、隐藏/重叠）
4. 实际实验指标（逐实例、汇总、CI，标明信息 regime）
5. 失败与异常（原因、复现命令、未完成内容）
6. 研究判断（哪些 H1/H2/H3 被支持，哪些未被支持）
7. 下一步（仅基于已有证据，不宣称未验证创新）
```

## 15. 原文及代码/数据入口

以下链接用于核查本方案，开发模型必须自行保存所用版本。对照算法以原文为准；不要把本方案的推导错误归于原作者。

- R0: Williamson, S. A., Tec, M. (2020). Random Clique Covers for Graphs with Local Density and Global Sparsity. https://proceedings.mlr.press/v115/williamson20a.html
- R1: Young, J.-G., Petri, G., Peixoto, T. P. (2021). Hypergraph reconstruction from network data. Communications Physics 4, 135. https://doi.org/10.1038/s42005-021-00637-w ; preprint https://arxiv.org/abs/2008.04948 ; correction https://doi.org/10.1038/s42005-022-00846-x ; graph-tool https://graph-tool.skewed.de/
- R2: Lizotte, Young & Allard (2023). Hypergraph reconstruction from uncertain pairwise observations. Scientific Reports 13, 21364. https://doi.org/10.1038/s41598-023-48081-w ; open text https://pmc.ncbi.nlm.nih.gov/articles/PMC10695935/ ; code https://github.com/DynamicaLab/hypergraph-bayesian-reconstruction
- R3: Wang, Y., Kleinberg, J. (2024). From Graphs to Hypergraphs: Hypergraph Projection and its Reconstruction. ICLR. https://proceedings.iclr.cc/paper_files/paper/2024/hash/e92b8441b702d142435f243806f9ec5a-Abstract-Conference.html ; https://arxiv.org/html/2401.08519 ; authors' code/data entry https://bit.ly/SHyRe
- R4: Bresler, Guo & Polyanskiy (2024). Thresholds for Reconstruction of Random Hypergraphs From Graph Projections. COLT. https://proceedings.mlr.press/v247/bresler24a.html
- R5: Bresler, Guo, Polyanskiy & Yao (2025). Partial and Exact Recovery of a Random Hypergraph from its Graph Projection. COLT. https://proceedings.mlr.press/v291/bresler25a.html ; https://arxiv.org/html/2502.14988
- R6: Gong, Li & Xu. Detection and Reconstruction of a Random Hypergraph from Noisy Graph Projection. https://arxiv.org/html/2506.17527v3 (2026-04-02)
- R7: Morgan, A., Guo, C. (2026). Achievability of Heterogeneous Hypergraph Recovery from its Graph Projection. https://arxiv.org/html/2603.01268v1 ; check Theorem 1.1 and Section 8.
- R8: Zang, Zhang & Kirkley (2026). Scalable detection of higher-order interactions in network data. https://arxiv.org/html/2609.33635v2 ; check Sections II, III, V and appendix G ; authors' code https://github.com/zangyingbang/KLMDL-Hypergraph-Inference
- R9: Inference of hyperedges and overlapping communities in hypergraphs. Nature Communications (2022). https://doi.org/10.1038/s41467-022-34714-7 ; Generative hypergraph clustering (2021) https://pmc.ncbi.nlm.nih.gov/articles/PMC11559555/
- Related: Chen, Fang, Lin & Liu (2024). Relational Learning in Pre-Trained Models: A Theory from Hypergraph Recovery Perspective. https://proceedings.mlr.press/v235/chen24l.html ; 不同观测任务，需作为相关工作而非直接同输入基线。
- Data: Austin Benson https://www.cs.cornell.edu/~arb/data/ ; Netzschleuder https://networks.skewed.de/

### 最终创新性声明的标准

当前只能说：本研究具有明确理论问题及可检验的潜在贡献；已经给出限定假设下的风险/后验公式及部分可达性推导。不能声称已解决混合阶数完整恢复阈值、首次提出异质超图模型，或已经优于现有 SOTA。只有在完成针对性文献比对、独立理论审核以及公平的实证验证之后，才能确定论文真正的贡献范围。


## 附录 A. 本方案撰写时已实际执行的独立小规模数学核查

为避免仅凭符号推导判断实现可行性，撰写本文件时使用 NumPy 对 n=4、L=3 的完整 1024 个超图状态及全部 64 个普通图逐一穷举。节点按 0,1,2,3 编号；二元与三元候选均按字典序排列。均匀组 rho=(.15,.15,.15,.15,.15,.15)，pi=(.2,.2,.2,.2)；异质组 rho=(.05,.13,.45,.25,.31,.77)，pi=(.1,.2,.3,.4)。检查了概率总和、理论隐藏数与假三角形期望、T2/T7 风险界、完整联合与解析边缘化后验一致性、二元后验公式及局部增加得分。

| 实际穷举结果 | 均匀组 | 异质组 |
|---|---:|---:|
| 最优二元期望错误数 R2 | 0.414590976 | 0.859301106651 |
| T2 Oracle 二元期望错误下界 | 0.324 | 0.6697 |
| 最优三元期望错误数 R3 | 0.1048576 | 0.234876248 |
| T7 逐候选 Oracle 三元风险下界 | 0.0856576 | 0.189064248 |
| 最优联合精确恢复概率 | 0.7008511545 | 0.461092483105 |
| T2 联合精确恢复概率上界 | 0.739557202825 | 0.534245127964 |
| 完整与边缘化后验最大绝对差 | 4.44e-16 | 9.99e-16 |
| 局部增加得分与全局重算最大绝对差 | 6.66e-16 | 2.22e-15 |

两组均通过上述检查（浮点容差 1e-12）。这里的最优 R2/R3 由真实生成参数下的精确边缘 Bayes 决策得到；联合精确率由对每张图选择最大联合概率的完整超图得到。两类最优决策不一定相同。以上是本次确实运行的数学核查，不是正式基线或拟议模型性能实验；未运行完整 E0、E1–E6、MCEM、MCMC、大规模数据和外部算法。执行大模型必须自行实现并复现这些数值，然后完成剩余测试。
