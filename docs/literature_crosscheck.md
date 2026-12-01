# IHR 与 R6–R8 的原文定向交叉核查

核查日期：2026-12-02。核查对象是本地已经下载的三个 HTML 文件；本次未联网检索、未运行研究实验，也未复核完整证明。本文只记录实际阅读到的定义、定理、相关证明段落和局限。**这是定向核查，不是穷尽式综述、独立正确性证明或原创性证明。** 未在所读范围看到某个公式，不足以证明其他论文或同一工作的其他版本没有相同结果。

## 1. 来源与可复查范围

| 协议编号 | 本地原文与作者 | 本次实际阅读的主要定位 |
|---|---|---|
| R6 | [arxiv_2506.17527v3.html](arxiv_2506.17527v3.html)，Shuyang Gong、Zhangsong Li、Qiheng Xu | Section 1；Section 2 全部定义与主结果；Section 6 的 Proposition 2.8 证明 |
| R7 | [arxiv_2603.01268v1.html](arxiv_2603.01268v1.html)，Alexander Morgan、Chenghao Guo | Definition 1；Section 1.1、Algorithm 1、Theorem 1.1；Section 8 |
| R8 | [arxiv_2609.33635v2.html](arxiv_2609.33635v2.html)，Yingbang Zang、Yanting Zhang、Alec Kirkley | Sections II.1–II.3；Section V；Appendices B、C、G |

文件 SHA-256：

```text
R6  5c396f429ae4262b901d68ae29f50b5c8a97b358e54cd8872631ca943865c1bd
R7  5acea6f1a911a99ee0bbba59f055e50557da165048ec6b6db674244effdd5211
R8  34c0dee369ef2a947c995dea390c7f4237560ae4957a7acf3effcdafa02de1f0
```

版本号依照缓存文件及其抓取来源识别。本文未另行联网核实版本日期、最新版变化或出版状态，不能将三个预印本统一称为已同行评审论文。R6 摘要脚注自身声明部分内容曾在 ISIT 2026 报告；这不等于本文核验了其全部出版记录。

## 2. R7：混合阶数的逐阶近似恢复已经存在

**可检索定位：** `Definition 1 (Heterogeneous Random Hypergraph)`，HTML `#Thmdefinition1`，源文件第 215 行；`Algorithm 1 Maximal Clique Estimation`；Equation (1)，`#S1.E1`；`Theorem 1.1`，`#S1.Thmtheorem1`，第 261 行；`8 Conclusion`，`#S8`，第 852 行。在线定位：[Theorem 1.1](https://arxiv.org/html/2603.01268v1#S1.Thmtheorem1)、[Section 8](https://arxiv.org/html/2603.01268v1#S8)。

Definition 1 的 heterogeneous 指**不同超边大小混合**：固定大小 \(2\le d_1<\cdots<d_k\)，每个大小内部使用相同概率

\[
p_j=n^{1-d_j+\delta_j+o(1)},\qquad 0<\delta_j<1,
\]

所有大小、所有候选独立生成，观测是无噪声 OR 投影。这里不能把 heterogeneous 一词直接等同于 IHR 的节点倾向或社区二元背景 \(\rho_{ij}\)。

Algorithm 1 对指定 \(d_j\ge3\)，只输出**大小恰为 \(d_j\) 的极大团**。它不是输出所有 clique，也不包括 IHR 的二元残差规则。Theorem 1.1 在

\[
\delta^*:=\max_\ell\delta_\ell
<\frac{d_j-2}{d_j}+\frac{2\delta_j}{d_j(d_j-1)}
\]

下给出

\[
\mathbb E|\mathcal H_j\triangle\widehat{\mathcal H}_j|
=o(1)\mathbb E|\mathcal H_j|.
\]

这是逐阶的**期望归一化对称差趋于零**，不是全部超边集合完全一致的概率趋于一。原文也说明，各阶条件同时满足时可同时近似恢复各个 \(d_j\ge3\)，但不能据此加入二元阶数或联合精确恢复结论。

对 IHR 的 2/3 阶设定，取 \(d_j=3\) 后条件正是

\[
3\max(\delta_2,\delta_3)<1+\delta_3.
\]

这与协议 T5 的三元近似恢复充分区相同，但估计器不同：R7 使用极大团，T5 使用全部三角形加二元残差。R7 已经排除了把“推广到混合阶数并给逐阶近似恢复充分条件”整体当作新贡献的做法。

**适用边界：** R7 Definition 1 明确要求所有 \(\delta_j>0\)。协议允许 \(-1<\delta_2,\delta_3<1\)，因此不能直接引用 R7 定理覆盖负指数区域；那些区域需依靠协议自己的推导或另行引用。文献以 \(n^{o(1)}\) 形式吸收固定常数，也不直接提供协议 T3 临界线上的 \(e^{-c_2c_3/2}\) 常数。

Section 8 明确列出的开放方向包括：最大阶数恢复充分条件的 converse、一般混合阶数最优恢复阈值，以及 heterogeneous random hypergraphs 的 exact recovery。原文用语是 “exact recovery for heterogeneous random hypergraphs is not understood”。这支持继续研究精确恢复的动机，**不证明 IHR 的 T3 或 C1 已有首创性**。尤其联合精确恢复与近似恢复必须分别说明；正指数条件下，T3 排除联合精确恢复与 R7 的逐阶近似恢复结果可以同时成立。

## 3. R6：均匀二元背景可精确映射成三元投影噪声通道

**可检索定位：** `Definition 2.1`，`#S2.Thmthm1`，第 226 行；`Theorem 2.2`，`#S2.Thmthm2`，第 262 行；`Definition 2.6`，`#S2.Thmthm6`；`Proposition 2.7`，`#S2.Thmthm7`；`Proposition 2.8`，`#S2.Thmthm8`；`Proposition 2.9`，`#S2.Thmthm9`；Section 6，`#S6`。在线定位：[模型](https://arxiv.org/html/2506.17527v3#S2.Thmthm1)、[重建结果](https://arxiv.org/html/2506.17527v3#S2.SS2)。

R6 的潜变量是固定大小 \(d\) 的独立随机超图，超边概率记为

\[
s_{\mathrm{HG}}=n^{-(d-1)+\delta+o(1)},\qquad 0\le\delta<1.
\]

条件于该潜在超图，投影内的节点对独立以概率 \(p\) 被观测，投影外独立以概率 \(q\le p\) 被观测，其中 \(p=n^{-1+\alpha+o(1)}\)、\(q=n^{-1+\beta+o(1)}\)。**这些符号与协议的 \(p_2,p_3\) 及检测灵敏度并不相同。**

对协议 S0，只研究恢复三元结构 \(Z\)，有严格的观测分布映射：

\[
d=3,\quad s_{\mathrm{HG}}=p_3,\quad\delta=\delta_3,
\quad p=1,\quad q=p_2,\quad\beta=\delta_2.
\]

理由是给定 \(Z\)，被三元结构覆盖的 pair 必为 1，其余 pair 由独立 Bernoulli\((p_2)\) 二元背景决定。二元变量在已覆盖 pair 内是否存在不影响图；R6 的通道没有把这些独立二元变量设为待恢复目标。

Theorem 2.2 和 Propositions 2.7–2.9 的重建度量由 Definition 2.6 给出，是期望对称差相对于期望真超边数量的比例。它区分 partial 与 almost-exact reconstruction，**almost-exact 不等于 exact**。在上述 \(d=3,p=1\) 映射下，严格的可达区域为

\[
\delta_3<\tfrac12,\qquad
\delta_2<\tfrac{1+\delta_3}{3}.
\]

这等价于 \(3\max(\delta_2,\delta_3)<1+\delta_3\)。R6 已给出对应的三元近似恢复可达性，且在其模型和参数域内，若 \(\delta_3>1/2\) 或 \(\delta_2>(1+\delta_3)/3\)，给出不能恢复正比例结构的反面结论。因此，协议 T5 的三元条件应作为已有理论背景与实现基线，不能独立包装为新阈值。

**不能外推的部分：**

- 原文要求 \(\delta_3\ge0\)，不能直接套到协议的负 \(\delta_3\) 区域。边界等号未由上述严格不等式结果处理。
- 其结论针对三元潜在超图，未据此保证隐藏二元边恢复，更未给出完整 \((D,Z)\) 的联合精确恢复阈值或 T3 的临界常数。
- 单一均匀 \(q\) 的结果不能直接替代节点/社区异质 \(\rho_{ij}\) 的结论，也不能外推到相关缺失与相关背景。
- 对协议进一步施加独立观测噪声，若灵敏度为 \(s_{\mathrm{det}}\)、假阳性率为 \(f_{\mathrm{det}}\)，均匀背景下通道应映射为 \(p=s_{\mathrm{det}}\)、\(q=f_{\mathrm{det}}+(s_{\mathrm{det}}-f_{\mathrm{det}})p_2\)，随后仍需重新核对 R6 的概率尺度条件。固定非零缺失率通常不满足 R6 的 \(p=1-o(1)\) almost-exact 可达条件。

Section 6 的 Proposition 2.8(2) 证明确实使用 posterior/replica 与贝叶斯论证。因此不能把“使用贝叶斯风险或后验推导恢复下界”本身称为首创。本次读到的主定理与这段证明未直接给出 IHR 的 T2/T7 有限规模表达式，但这不排除其被其他结果隐含、易于推得或在其他文献中出现。

## 4. R8：背景敏感性与异质背景方向已经被明确提出

**可检索定位：** `II.1 Description lengths`，`#S2.SS1`，第 265 行；`II.2 Gain, cost, and detectability`，`#S2.SS2`，第 364 行；`II.3 Optimality of the detectability boundary`，`#S2.SS3`；`V Conclusion`，`#S5`，第 938 行；`Appendix B MAP interpretation`，`#A2`；`Appendix C` 的 `C.2 The information limit`、`Proposition 1`，`#A3.SS2`，以及 `C.3`、`Proposition 2`，`#A3.SS3`；`Appendix G Background density sensitivity and rescaling`，`#A7`，第 2376 行。在线定位：[主模型](https://arxiv.org/html/2609.33635v2#S2.SS1)、[结论](https://arxiv.org/html/2609.33635v2#S5)、[背景敏感性](https://arxiv.org/html/2609.33635v2#A7)。

II.1 使用观测全图密度 \(\rho=m/\binom N2\) 作为均匀二元背景。原文不仅提到替代背景编码可能利用 community、core-periphery 或 hubs，也明确分析了它们对直接局部密度解释及可分解计算的影响。因此，采用社区或节点异质模型本身不能构成新意。

其目标是 hyperedge specification cost 减去背景相对 KL gain；每个 pair 的 ownership 归给背景或恰好一个超边。II.2 的实际可扩展目标 Equation (11) 在重叠时是相对于 Equation (9) 的近似上界，不等同于协议把独立二元变量解析求和得到的 OR 覆盖后验。Appendix B 已经给出独立 inclusion prior 和 MAP/profile-likelihood 联系，并明确因局部密度 profiling、ownership 无先验等原因，该联系是 penalized profile likelihood，不能把它直接说成 IHR 的精确后验。

II.3 / Appendix C 的理论最优性范围是：没有或只有一个已知大小 \(s\) 的 planted interaction、独立均匀背景、\(s\to\infty\)、\(s=o(N)\)，以无假检出和节点定位归一化误差趋零为可靠性要求。Proposition 1(b) 还要求 \(c,1-c,c-\rho\) 有正常数下界。它比较 \(\binom s2D_{KL}(c\|\rho)\) 与 \(\log\binom Ns\)。原文明确说 exhaustive minimization 计算不可行，并不声称其局部搜索一般达到这个统计边界。因此不能把它当成固定三元、多阶重叠 OR 模型的完整恢复定理，也不能反过来说 R8 完全没有理论可辨识性分析。

Section V 明确写道：

> “heterogeneous or community-structured background models could better account for systematic variation in pairwise density across the network”

Appendix G 已分析高阶投影污染观测背景密度的问题，并采用 \(\rho_{\mathrm{obj}}=\alpha\rho_{\mathrm{obs}}\) 的标量网格，通过 description length 选择尺度；它不是节点对级异质背景估计，但说明“观测密度高估真实背景”和“调节背景可以改变重建”已经有直接先例。本次读到的上述模型、目标和附录中未见已完成协议式 \(\rho_{ij}\) 与高阶结构的联合估计；这仅限定本次所读内容，不能证明整个方向尚未被其他工作解决。

**对三元基线比较的直接影响：** II.2 特别指出，常见稀疏背景下该方法主要面向大小至少为 4 的超边。即使完整三角形，平均度超过约 1 时，其 exact gain–cost ratio 也会小于 1。故 KL-MDL 在 IHR 三元主指标上输出很少或不输出三元结构，可能反映其预先规定的目标/结构编码偏好。可以如实报告原法结果，但必须附此机制解释；不能把三元成绩差单独解释为算法普遍较差、异质背景必然有效或 IHR 已优于 SOTA。建议另报已知参数均匀后验对照，并将 R8 的背景尺度敏感性作为后续公平性检查。

## 5. 对 T3/T5/C1/C2 的可用结论与保留事项

| 研究主张 | 已读文献直接约束 | 当前允许的表述 |
|---|---|---|
| T3 联合精确隐藏边界 | R7 明确区分近似结果并列 exact 为开放问题；R6 恢复固定高阶潜变量 | 可以把 T3 作为限定 S0 下需独立审核的必要条件及临界常数；不能因此宣称完整阈值或首创 |
| T5 逐阶近似可达性 | R7 对混合阶数已有对应指数条件；R6 对三元加均匀二元噪声已有可达与反面结果 | 作为理论与实现基线；负指数域、二元残差性质分别说明推导来源 |
| C1 有限规模 Oracle 风险 | 已有贝叶斯推断、恢复下界与后验论证；本次主结果中未直接定位到相同 T2/T7 闭式 | 可继续逐公式比对；“未找到相同公式”不能等于原创，尤其二元检验取两个联合质量较小者是基本工具 |
| C2 异质背景与假结构率 | R8 已明确提出节点/社区背景扩展，并做全局背景尺度敏感性；R6/R7 的已读定理不是节点对级异质模型 | 可以检验受限异质背景下的精确公式、估计误差和公平实证收益；SBM/logistic、平均背景校正或三角形期望本身不能独立宣称首创 |

在论文证据形成之前，仍需核查 R0/R1/R2 等贝叶斯团覆盖和超图反演模型的完整似然、隐藏边处理、先验及作者实现，并更新相关文献检索。该工作不由本次三个缓存文件的定向阅读替代。
