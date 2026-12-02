# IHR Stage 4 — Finite-Sample Statistical Information Separation and Hypergraph Recovery

# 有限样本统计信息分离与超图重建研究协议

- 日期：2026-12-02  
- 基础版本：IHR 0.4.0  
- 仓库：[https\://github.com/Saxon0918/IHR](https://github.com/Saxon0918/IHR)  
- 基准提交：b660f8b49f977c41803c9dbd652ab5fda9b0b490  
- 性质：下一阶段数学研究、算法开发和实验执行协议。  
- 状态：待开发、待验证。本文件整理上一轮研究计划，保留其主要推导、实验配置和执行顺序；不是已经实现的新模型或确认性实验报告。

---

## 0\. 研究原则与范围

本阶段不再通过无目的地增加模型复杂度追求指标提升，而是研究单张静态普通图中能够分离二元背景与高阶生成机制的信息。区分投影不可辨识性、有限样本统计误差、模型失配、计算误差、决策误差。仅在明确证明新增统计量提供有效信息后才扩大实验。

限定：无向简单图；无噪声 OR 投影；二元和三元超边；独立三元生成；均匀或节点异质二元背景；单张静态图。暂不扩展四元以上、真实网络大规模推断、量子游走和 GNN。保留 Stage 1–3 原始代码、结果及失败记录，不覆盖历史报告。新增方法使用独立 ID；真值仅进入评价及显式 Oracle 对照，不进入普通估计器。不得使用测试标签调参，不得将优化收敛视作统计准确，不得将参数估计成功视作结构恢复成功，不得将拒绝某一二元零假设视作证明物理高阶交互存在。

## 1\. 历史证据与问题定义

历史来源：

- [https\://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/development\_report.md](https://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/development_report.md)  
- [https\://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/analysis/86f8bd6db5d48ac3/parameter\_summary.csv](https://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/analysis/86f8bd6db5d48ac3/parameter_summary.csv)  
- [https\://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/analysis/86f8bd6db5d48ac3/data\_units.csv](https://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/analysis/86f8bd6db5d48ac3/data_units.csv)  
- [https\://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/analysis/86f8bd6db5d48ac3/numerical\_quality.csv](https://github.com/Saxon0918/IHR/blob/b660f8b49f977c41803c9dbd652ab5fda9b0b490/reports/stage3/analysis/86f8bd6db5d48ac3/numerical_quality.csv)

### 1.1 Stage 1–2：背景污染与复合似然退化

G 同时包含真实二元边与高阶投影。从 G 直接估计背景不等同于拟合 D。逐节点拟合可能吸收高阶结构。Stage 2 中，40/40 阳性异质网络估计 b=0；Stage 3 复现 60 张历史图的 480 个剖面点，零强度为所有图的最佳扫描点。

| 场景 | 边缘 score | 依赖 score | 总 score |
| :---- | ----: | ----: | ----: |
| 弱异质阳性 | \-9.8291 | 0.1410 | \-9.6881 |
| 强异质阳性 | \-22.0756 | 1.0335 | \-21.0421 |
| 强异质纯二元 | \-48.4767 | 0.1982 | \-48.2787 |

原目标 J=L\_E+L\_dep/(n-2)-R。边缘拟合项压制依赖信号是特定目标、参数化、有限样本的机制诊断，而非普遍失败定理；剖面扫描也非全局最优证明。

### 1.2 Stage 3：共享参数估计与高方差

MOM-RE3 估计三个共享参数 (alpha,tau,b)，使用平均度、二星、三角形；RE4 增加三星。GEN-IID D1-core 每个条件20张图。

| GEN-IID 条件 | RE3 b MAE | RE4 b MAE | PE03-D b MAE |
| :---- | ----: | ----: | ----: |
| n100 tau=.5 b=1 | .247365 | .250676 | .719640 |
| n100 tau=1.5 b=1 | .412064 | .850767 | .301069 |
| n100 tau=1.5 b=0 | .202709 | .706831 | .000049 |
| n300 tau=.5 b=1 | .156372 | .151409 | 未运行 |
| n300 tau=1.5 b=1 | .221443 | .785784 | 未运行 |
| n300 tau=1.5 b=0 | .152884 | .793349 | 未运行 |

PE03-D 阳性组存在拟合警告，只能作为固定预算历史比较，不能认为已充分收敛。G1 未通过；D2/D3 未启动。强异质阳性 RE3 n100 均值 .9611、SD .4997；n300 均值 .9979、SD .3471。误差更多来自有限样本波动，而非平均偏差。

$$
\operatorname{MSE}(\widehat b)=\operatorname{Var}(\widehat b)+\operatorname{Bias}(\widehat b)^2.
$$

&nbsp;

强异质纯二元中正强度意味着模型内期望数量 n b\_hat/3：n100 约6.76，n300 约15.29；不是实际结构误报数量。

| GEN-IID 条件 | Corr(f2,t) | Corr(f2,f3) |
| :---- | ----: | ----: |
| n100 弱阳性 | .9351 | .9823 |
| n100 强阳性 | .9906 | .9706 |
| n100 强 null | .9840 | .9519 |
| n300 弱阳性 | .9136 | .9718 |
| n300 强阳性 | .9730 | .9330 |
| n300 强 null | .9587 | .8655 |

RE3 缩放 Jacobian 条件数中位数：弱阳性 n100 43.34、n300 16.97；强阳性 197.34、112.66；强 null 111.51、111.11。条件数依赖坐标与缩放，不是不可辨识证明。强阳性近零残差拟合分别18/20和19/20，说明匹配经验矩不等于准确估计总体参数。高度节点使星矩贡献按度数二次、三次增长；额外三星与现有矩冗余、方差大。固定缩放 (7,70,5,1000) 未考虑协方差。RE4 在部分条件达到 tau=2.5 边界。

### 1.3 本阶段研究问题

RQ1：联合协方差与局部反演几何能否解释现有高方差？ RQ2：能否通过条件化或正交化消除干扰参数？ RQ3：能否构造对高连接倾向节点更稳健且保留高阶信号的统计量？ RQ4：统计信息改善能否转化为参数估计、候选排序及结构恢复改善？ RQ5：何种有限网络条件下依然存在不可避免的信息限制？

三条路线：误差传播与局部信息；条件度序列检验；有界缺边统计量及外部邻域加权三角形。不得默认三条路线一定成功。

## 2\. 统一模型与符号

$$
U_i\overset{iid}{\sim}N(0,\tau^2),\quad
D_{ij}\mid U\sim\operatorname{Bernoulli}(\rho_{ij}),\quad
\rho_{ij}=\sigma(\alpha+U_i+U_j),\quad
\sigma(x)=(1+e^{-x})^{-1}.
$$

&nbsp;

给定 U 后二元边独立；三元 Z 独立且与 U、二元随机化独立。

$$
K_n=\binom{n-1}{2},\quad \pi=b/K_n,\quad q=1-\pi,\quad
Z_{ijk}\sim\operatorname{Bernoulli}(\pi),
$$

&nbsp;

$$
G_{ij}=\mathbf1[D_{ij}+\sum_{k\notin\{i,j\}}Z_{ijk}>0].
$$

&nbsp;

b 是每节点期望三元参与数，合法域 0\<=b\<=K\_n。a\_n 为总体期望二元节点度。GEN-IID 先用总体积分求固定截距 (n-1)E\[rho\]=a\_n，再抽取节点效应；GEN-CAL 每图抽取 U 后重新校准截距，有限 IID 矩不再精确对应 CAL；GEN-ODDS 固定稀疏 odds 强度。分开报告。

## 3\. 理论 I：有限样本误差传播

原始矩： ${}$ \\widehat g=(\\widehat\\mu,\\widehat f\_2,\\widehat t)^T,\\quad \\widehat\\mu=2M/n,\\quad \\widehat f\_2=n^{-1}\\sum\_i(d\_i)\_2,\\quad \\widehat t=3T/n,\\quad \\widehat f\_3=n^{-1}\\sum\_i(d\_i)\_3. ${}$

设总体矩 g\_n(theta)=E\_theta\[ g\_hat \]，整图协方差 Sigma\_n(theta)=Cov\_theta(g\_hat)，不能将节点、边、motif 当作独立重复。

在真实参数 theta0 的内部邻域、精确可行根、可微满秩条件下： ${}$ \\widehat g-g(\\theta\_0)=J(\\theta\_0)(\\widehat\\theta-\\theta\_0)+R,\\quad \|R\|\\le C\|\\widehat\\theta-\\theta\_0\|^2. ${}$ ${}$ \\delta\_\\theta^{lin}=J^{-1}(\\widehat g-g(\\theta\_0)),\\qquad \\operatorname{Cov}(\\widehat\\theta)\\approx J^{-1}\\Sigma J^{-T}. ${}$ ${}$ V\_b^{local}=e\_b^TJ^{-1}\\Sigma J^{-T}e\_b. ${}$

记录实际误差、线性预测、非线性余项 r\_theta=(theta\_hat-theta0)-delta\_lin，比较 b 的 RMSE、方差、边界和多根情况。局部近似不是精确有限样本定理。坐标可用 c=alpha+log(n-1)，tau=0 时由于偶函数导致关于 tau 导数为0，改用 v=tau^2 的单侧导数。注意 v 不等于 lognormal 权重方差 exp(v)-1。

## 4\. 理论 II：干扰参数消除与局部有效信息

令 theta=(eta,b)，eta=(alpha,tau) 或在零边界采用方差坐标；J=\[J\_eta,j\_b\]。线性对比 w^T(g\_hat-g(theta0)) 需要满足 w^TJ\_eta=0、w^Tj\_b=1，使其局部对背景不敏感、对 b 单位响应。

Sigma 正定且 J\_eta 满列秩时，求解 min w^T Sigma w：

$$
A=J_\eta^T\Sigma^{-1}J_\eta,\quad
r=j_b-J_\eta A^{-1}J_\eta^T\Sigma^{-1}j_b.
$$

&nbsp;

$${I}_{b}^{mom}={r}^{T}{\Sigma }^{-1}r={j}_{b}^{T}{\Sigma }^{-1}{j}_{b}-{j}_{b}^{T}{\Sigma }^{-1}{J}_{\eta }{A}^{-1}{J}_{\eta }^{T}{\Sigma }^{-1}{j}_{b}.$$

&nbsp;

$$
w^*=\Sigma^{-1}r/I_b^{mom},\qquad
\operatorname{Var}((w^*)^T\widehat g)=1/I_b^{mom}.
$$

&nbsp;

证明：r 与 nuisance 方向在 Sigma^{-1} 内积下正交；w\* 满足两个约束。任意其他可行 w=w\*+h，有 h^T J\_eta=h^Tj\_b=0，故 h^T r=0，交叉项 h^T Sigma w\*=0，因此方差增加 h^T Sigma h\>=0。要求 I\_b^{mom}\>0；边界、秩亏情况单独处理。

此量不是完整图 Fisher 信息。恰好识别三矩时 w\* 与 J^{-1} 的 b 行相同，不能凭变换创造信息。

### 新统计量的信息增益

对新增标量 Y，令 C=Cov(g\_hat,Y)，s=Var(Y)，j\_Y 为其总体矩 Jacobian 行。 ${}$ \\Sigma\_+=\\begin{pmatrix}\\Sigma\&C\\C^T\&s\\end{pmatrix},\\quad s\_\\perp=s-C^T\\Sigma^{-1}C,\\quad j\_\\perp=j\_Y-C^T\\Sigma^{-1}J. ${}$ 若 s\_perp\>0，分块矩阵求逆得到 ${}$ J\_+^T\\Sigma\_+^{-1}J\_+ \=J^T\\Sigma^{-1}J+j\_\\perp^Tj\_\\perp/s\_\\perp. ${}$ 新增项半正定。真实协方差已知且线性、满秩条件下不会降低局部最优信息，但新增矩可能冗余、实际协方差估计不准或非线性使 MAE 变差。比较真实参数下 Oracle covariance、独立模拟近似、由目标图 pilot 参数模拟的可部署近似。真实参数不能免费输入 graph-only 方法。

## 5\. 理论 III：协方差加权 GMM

$${Q}_{W}(\theta )=(\widehat{g}-g(\theta ){)}^{T}W(\widehat{g}-g(\theta )).$$

&nbsp;

当三矩三参数存在唯一精确可行根时，任意正定 W 的最小值均为0且根不变；多根时权重不能区分所有零残差根。不能仅修改 RE3 缩放期待根本改善。

过度识别情形局部线性化： ${}$ B\_W=(J^TWJ)^{-1}J^TW,\\quad \\widehat\\theta-\\theta\_0\\approx B\_W(\\widehat g-g(\\theta\_0)),\\quad V\_W=B\_W\\Sigma B\_W^T. ${}$ W=Sigma^{-1} 时 V\_opt=(J^T Sigma^{-1}J)^{-1}。渐近有效性另需联合极限定理及正则条件，不预设成立。

实施：RE3 pilot \-\> 用 pilot 参数独立模拟 B 张整图 \-\> 计算相同矩向量 \-\> 样本协方差 \-\> 在标准化矩坐标下收缩 \-\> 固定 W 做第二步拟合。 ${}$ \\widehat\\Sigma=(B-1)^{-1}\\sum\_{r=1}^B(g\_r-\\bar g)(g\_r-\\bar g)^T, ${}$ ${}$ \\widehat\\Sigma\_\\lambda=(1-\\lambda)\\widehat\\Sigma+\\lambda\\operatorname{diag}(\\widehat\\Sigma)+\\epsilon I. ${}$ 初始 lambda=.2，epsilon 按公开规则设定，报告实际值。不用真实 b 选权重。若每个 theta 都重新估计 covariance 属于不同目标。先比较 GMM-RE4-DIAG、GMM-RE4-COV-ORACLE、GMM-RE4-COV-PLUGIN；若 Oracle 无优势，不急于昂贵逐图模拟。

## 6\. 理论 IV：一般 motif 精确有限联合概率

给定 U，要求普通边集合 F 全部缺失，等价于对应 D=0 且所有覆盖 F 任意节点对的三元事件缺失。令 T(F) 为这些三元组。 ${}$ P(G\_a=0,\\forall a\\in F\\mid U)=\\prod\_{a\\in F}(1-\\rho\_a)q^{\|\\mathcal T(F)\|}. ${}$ 若 F 的端点集合为 V(F)，大小 k： ${}$ \|\\mathcal T(F)\|=(n-k)\|F\|+\\sum\_{e\\in\\binom{V(F)}3}\\mathbf1\[\\exists a\\in F:a\\subset e\]. ${}$ 外部第三节点不会产生重复计数；内部三元组单独去重。

对不相交的出现边 E+、缺失边 E-，容斥： ${}$ P(G\_{E+}=1,G\_{E-}=0)=\\sum\_{S\\subseteq E+}(-1)^{\|S\|}P(G\_{E-\\cup S}=0). ${}$ 积分 U 得有限总体概率，容斥成本随 \|E+\| 指数增长并存在抵消。优先作为小 motif 参考。

设 N\_F=sum\_phi I\_F,phi： ${}$ \\operatorname{Cov}(N\_F,N\_H)=\\sum\_{\\phi,\\psi}\[P(I\_{F,\\phi}=1,I\_{H,\\psi}=1)-P(I\_{F,\\phi}=1)P(I\_{H,\\psi}=1)\]. ${}$ 在 GEN-IID 最大阶3时，两个仅依赖各自内部边且节点完全不相交的 motif 独立：随机效应及生成变量不共享，三元组无法同时包含两个不相交内部节点对。不能推广到全邻域统计、CAL 或阶\>=4。组合精确协方差可按部分双射描述重叠方式，明确有序/无序及自动同构修正。先小网络验证，大规模用独立整图 Monte Carlo，不要求立即推导全部协方差。

## 7\. 理论 V：有界缺边邻域统计量

对每个 i，从其余 n-1 节点均匀选 m 个，全部非邻居的图内平均概率： ${}$ \\widehat A\_m(G)=\\frac1n\\sum\_i\\frac{\\binom{n-1-d\_i}{m}}{\\binom{n-1}{m}},\\quad 0\\le m\\le n-1. ${}$ 分子不足 m 时为0，m=0 为1。每节点贡献在\[0,1\]，避免度的高次幂，但不自动证明 O(1/n) 方差。

定义 h(u)=E\_V\[sigma(alpha+u+V)\]。给定中心效应，m 条真实二元边缺失概率为 (1-h(u))^m。必须排除所有包含中心且至少包含一个标记节点的三元事件： ${}$ B\_m=\\binom{n-1}{2}-\\binom{n-1-m}{2}. ${}$ 因此精确有限总体矩： ${}$ A\_m(\\theta)=q^{B\_m}E\_U\[(1-h(U))^m\]. ${}$

检查 A0=1；Ahat1=1-mu\_hat/(n-1) 与平均度完全冗余；b=0 时为 E\[(1-h)^m\]；tau=0 时为 q^{B\_m}(1-rho)^m。固定小 m 随 n 增加趋近1，建议按比例选 m。

稀疏极限：令 W=exp(U-tau^2/2)，E W=1，odds=a W\_i W\_j/(n-1)，m/(n-1)-\>s in (0,1)，b 固定。 ${}$ A\_m\\longrightarrow e^{-b(2s-s^2)}E\[e^{-saW}\]. ${}$ 推导：条件二元缺边因子 (1-h(U))^m \-\> e^{-saW}；三元缺边因子 q^{B\_m}-\>e^{-b(2s-s^2)}；有界收敛。与极限混合 Poisson 度 X+2Y 的 PGF 一致，X\|W~~Pois(aW)，Y~~Pois(b) 独立于 W、X。正式有限网络估计用精确矩。初始比例 s1=.1、s2=.3，四舍五入到合法 m，检查冗余、b 方向信息、真实方差。

## 8\. 理论 VI：外部邻域加权三角形

### 8.1 定义与目标

真实三元事件在当前模型下与节点效应独立，但虚假三角形更集中于高背景连接倾向。利用候选 e={i,j,k} 的外部邻域（不包含内部边）： ${}$ N\_{out}(e)=(N(i)\\cup N(j)\\cup N(k))\\setminus e,\\quad L\_e=\|N\_{out}(e)\|,\\quad N=n-3. ${}$ ${}$ w\_m(e,G)=\\frac{\\binom{N-L\_e}{m}}{\\binom Nm},\\quad \\widehat C\_m(G)=\\frac3n\\sum\_{e\\in\\mathcal C\_3(G)}w\_m(e,G). ${}$ 0\<=w\<=1，m=0 恢复普通三角形 t\_hat。单候选贡献有界但整图 C\_m 不具统一常数上界。权重不是超边存在概率。

### 8.2 精确有限概率

固定 e 和大小 m 的外部标记集 B，Q\_B 为三个候选节点到 B 的全部普通边缺失。给定候选效应 U\_e=(u1,u2,u3)，令 ${}$ H\_0(U\_e)=E\_V\\left\[\\prod\_{\\ell=1}^3(1-\\sigma(\\alpha+u\_\\ell+V))\\right\]. ${}$ m 个标记节点独立，二元缺边贡献 H\_0^m。必须不存在的三元事件分为两个候选+一个标记（3m 个）及一个候选+两个外部且至少一个标记： ${}$ F\_m=3m+3\\left\[\\binom N2-\\binom{N-m}2\\right\]. ${}$ 这两类互不重叠，不含候选 Z\_e。故 P(Q\_B\|U\_e)=q^{F\_m}H\_0^m。

给定 Q\_B 且 Z\_e=0，内部每条普通边由独立 D 及含未标记外部节点的三元事件生成；三条内部边的剩余潜在变量互不相交： ${}$ R\_a^{(m)}=1-(1-\\rho\_a)q^{N-m},\\qquad P(G\_e=111\\mid Q\_B,U\_e)=\\pi+q\\prod\_{a\\subset e,\|a\|=2}R\_a^{(m)}. ${}$ 乘法法则并对 U\_e 积分，利用 (3/n) C(n,3)=K\_n： ${}$ C\_m(\\theta)=K\_nq^{F\_m}E\\left\[H\_0^m\\left(\\pi+q\\prod\_aR\_a^{(m)}\\right)\\right\]. ${}$ 即精确有限总体矩（数值积分误差另计），不是稀疏近似。

### 8.3 真/假贡献

$$
C_m^{true}=bq^{F_m}E[H_0^m],\quad
C_m^{false}=K_nq^{F_m+1}E[H_0^m\prod_aR_a^{(m)}],\quad
C_m=C_m^{true}+C_m^{false}.
$$

&nbsp;

m=0 恢复 C\_0^{true}=b 和 Stage3 原三角形矩。m\>0 同时降低真实贡献，不能直接令 b\_hat=C\_m，须利用精确矩估计。

## 9\. 理论 VII：加权背景抑制不等式

固定 alpha、pi，B\_m^*(U)=prod R\_a^(m) 逐坐标非减，A\_m^*(U)=H\_0^m 逐坐标非增。独立坐标的 Harris association 不等式给出 ${}$ E\[A\_m^\* B\_m^*\]\\le E\[A\_m^*\]E\[B\_m^\*\]. ${}$ 证明思路：一维 2Cov(f(X),g(X))=E\[(f(X)-f(X'))(g(X)-g(X'))\]\<=0；对独立坐标依次条件化推广。两函数有界。

在 0\<pi\<1、b\>0 且 E\[H\_0^m\]\>0 时： ${}$ \\frac{C\_m^{false}}{C\_m^{true}}=\\frac q\\pi\\frac{E\[A\_m^*B\_m^*\]}{E\[A\_m^*\]} \\le\\frac q\\pi E\[B\_m^*\]\\le\\frac{C\_0^{false}}{C\_0^{true}}. ${}$ 末项来自 R\_a^(m)\<=R\_a^(0)。因此在指定模型下，期望虚假/真实加权质量比不增加。不是逐图 precision、平均随机比例、AP、F1 或估计方差的保证。

同时记录真实质量保留率 R\_true(m)=C\_m^true/b=q^{F\_m}E\[H\_0^m\]，以及 R\_false/true(m)。禁止为降低虚假比例无限增大 m，可能损失真实信息。需结合局部有效信息和实测误差选 m。假设：iid 节点效应、单调二元概率、均匀独立三元强度、无噪声、最大阶3。高阶强度依赖 U 时证明不再直接成立。

### 9.1 上一轮协议记录的独立有限核验

n=5，alpha=-2，节点效应 {-0.6,0.6} 等概率，pi=.09，m=1,2。完整状态数 2^5*2^10*2^10=33,554,432。上一轮记录如下，正式开发须独立复算：

| 统计 | 枚举 | 解析 |
| :---- | ----: | ----: |
| A1 | .642871969134 | .642871969130 |
| A2 | .457020030448 | .457020030448 |
| C1 | .218500911682 | .218500911682 |
| C2 | .097750598765 | .097750598765 |

最大绝对差约4e-12；总概率累加误差约1.77e-11。仅一个离散设置，不代表 Gaussian 性能或原创性已确认。

## 10\. 理论 VIII：条件度序列零假设检验

纯二元 null b=0 时，非负估计边界可能引入正偏差。示例未约束估计 N(0,s²) 截断为 max(0,X)，其期望 s/sqrt(2pi)\>0；真实 RE3 不等价于该分布。必须分开检测和强度估计。

对 H0:b=0： ${}$ P(G\\mid U,\\alpha)=\\frac{\\exp\[\\alpha M+\\sum\_i U\_id\_i\]}{\\prod\_{i\<j}(1+\\exp(\\alpha+U\_i+U\_j))}. ${}$ 固定带标签度序列 d，M=sum\_i d\_i/2 亦固定，所有同度序列简单图概率相同。积分 U 或参数混合仍成立： ${}$ P(G\\mid d,H\_0)=1/\|\\Omega(d)\|. ${}$ GEN-CAL 在 b=0 时亦为该类混合。无需估计每个节点效应。检验统计 S=T 或 C\_m。精确单侧 p=\|{G' in Omega(d): S(G')\>=S(G)}\|/\|Omega(d)\|，ties 用 \>= 保守。n100 不可完整枚举，采用下一节有效随机化构造。

## 11\. 理论 IX：Besag–Clifford parallel MCMC 检验

普通有限步 edge swap 链不能直接当作 iid 均匀样本。构造对称 lazy switch kernel：以1/2 概率自环；否则从 M 条边均匀抽两条不同无序边，四端点不互异则自环；均匀选择两种交换连接之一；若自环/重边则拒绝并保持状态；否则交换。M\<2 时恒等核。反向合法交换概率相同，K(x,y)=K(y,x)，均匀度序列分布 nu\_d 可逆。必须计所有提议（包括无效及 lazy），不能不断重试直到成功。

步骤：

1. G0 为观测图；固定 L、B、统计量 S。  
2. 从 G0 运行 L 次转移得中心 Y。  
3. 条件于 Y，独立运行 B 条 L 步链得 G1,...,GB。  
4. p\_parallel=(1+sum\_r 1\[S(Gr)\>=S(G0)\])/(B+1)。

证明：H0 下 G0\~nu\_d，K^L 可逆，nu\_d(x)K^L(x,y)=nu\_d(y)K^L(y,x)，故 P(G0=x\|Y=y,d)=K^L(y,x)。给定 Y，G0,...,GB 独立同分布，可交换；保守秩 p 值满足 P\_H0(p\<=delta)\<=delta。无需充分混合才能保证水平，但链短会降低功效。副本并非无条件独立均匀样本，不能用于无偏估计均匀图空间均值。

建议 B=199，L=10M 提议（另开发比较2M、50M）。L 仅依赖已条件化的度序列或独立外部随机性，不能根据观测统计量或 p 值动态停止；所有统计对 G0...GB 对称计算。多个预先定义 S 用 Bonferroni 或完全对称联合秩检验，禁止挑最小未校正 p。拒绝仅表明独立 Logistic beta null 不相容；社区、相关二元、三角闭合亦可能导致拒绝。未拒绝不证明 b=0。

## 12\. 理论 X：检测、强度估计与决策的分离

DETECT、ESTIMATE、RECONSTRUCT 分别评价。Test-gated estimator： ${}$ \\widehat b\_{gate}=\\widehat b\_{raw}\\mathbf1\[p\\le\\delta\]. ${}$ 有效 null 检验下 P\_H0(b\_gate\>0)\<=delta。若 0\<=b\_raw\<=b\_max，则 E\_H0\[b\_gate\]\<=b\_max delta，模型内期望三元数上界 n b\_max delta/3，不自动随 n 消失。网络层控制不等于逐边 FDR。

检测基本限制（固定同一背景分布）：N3\~Bin(C(n,3),pi)，p0=(1-pi)^{C(n,3)}。在 N3=0 条件下 G 服从 P0，故 Pb=p0 P0+(1-p0)Qb，TV(Pb,P0)\<=1-p0，任何 level delta 检验 ${}$ \\operatorname{Power}(b)\\le1-(1-\\delta)p\_0. ${}$ 当 b=O(1/n) 时没有真实事件的概率可能不消失；不说明当前 b=1 强异质已达信息极限。

## 13\. 新方法及参数估计流程

| ID | 定义 |
| :---- | :---- |
| M0 MOM-RE3 | 历史三矩 |
| M1 MOM-RE4 | 历史四矩 |
| M2 GMM-RE4-COV-ORACLE | 真实参数 covariance，诊断 |
| M3 GMM-RE4-COV-PLUGIN | pilot 模拟 covariance |
| M4 MOM-ABS3 | (mu,A\_m1,t) |
| M5 MOM-EXT3 | (mu,A\_m1,C\_m2) |
| M6 GMM-EXT5 | (mu,A\_m1,A\_m2,t,C\_m3) |
| M7 COND-T | 条件度序列 T 检验 |
| M8 COND-EXT | 条件度序列 C\_m 检验 |
| M9 GATED-RE3 | 检验门控 RE3 |
| M10 GATED-EXT | 检验门控冻结新矩方法 |

A\_m1/2 初始比例 .1/.3，对 n-1 取整；C 按 n-3 取整，初始 .1，开发比较 .05/.1/.2（M5、M6 的具体 C 比例冻结前明确）。筛选满秩 Jacobian、协方差、I\_b、真实质量保留及近似多解，不应依靠强制正则制造虚假可辨识性。最多保留两个新方法进入性能实验。

流程：Graph+public\_config+rng \-\> 观测矩 \-\> RE3 pilot \-\> 检查总体矩与梯度 \-\> 多初值优化与 b=0/tau=0/零背景边界 \-\> 如适用 pilot 模拟 covariance 固定 W 再拟合 \-\> 输出参数、风险、收敛和边界 \-\> 可选独立检验门控。禁止普通方法接收 latent truth、true\_rho、true\_tau、true\_b、true\_u、oracle\_parameters。

## 14\. 参数估计与结构恢复的联系

给定候选效应，仅使用三角形内部： ${}$ P(Z\_e=1\\mid G\_e=111,U\_e)=\\pi/(\\pi+q\\prod\_a R\_a^{(0)}). ${}$ 进一步观测固定标记集合 Q\_B： ${}$ P(Z\_e=1\\mid G\_e=111,Q\_B,U\_e)=\\pi/(\\pi+q\\prod\_a R\_a^{(m)}). ${}$ 后者在固定 U\_e 下不小于前者。积分效应得到 ${}$ P(Z\_e=1\\mid G\_e=111,Q\_B)=\\frac{\\pi E\[H\_0^m\]}{E\[H\_0^m(\\pi+q\\prod\_a R\_a^{(m)})\]}. ${}$ 该式仅为局部标记缺边事件的后验，不是给定完整 L\_e 或整图的后验。外部邻域权重只能作为排序分数，除非另推导精确条件分布。未知效应不能随意套用固定 U 不等式。共享参数不等于逐节点 rho，明确背景收缩、预测近似和后验推断误差。

控制变量：A 固定推断器改参数估计来源；B 固定真实共享参数改背景节点效应估计；C 固定背景、强度与后验改决策。不得混合三类后仅报 F1。

Oracle 层级：O0 全未知；O1 已知 tau；O2 已知 alpha；O3 已知 alpha,tau；O4 已知全部 rho 仅估计 b；O5 已知 rho,pi 推断结构；O6 观察真实 D 诊断背景。O1–O4 尽可能同目标，否则注明不同；近似推断 Oracle 不等于贝叶斯最优风险。

## 15\. 实验总安排 S0–S6

仅在前置阶段达到门槛后执行后续阶段。历史图仅用于诊断和开发；新确认样本独立；不重复以大量无关实验寻找有利随机种子。

## 16\. S0 数学、数值和历史诊断

S0-A：n3/4 优先完整离散 U/D/Z 枚举，n5 明确资源限制；覆盖 tau=0、非均匀离散效应、pi=0/1/内部、零背景及饱和背景。验证一般缺边事件、三元覆盖数、容斥、A\_m、C\_m、真/假贡献、质量比、局部后验、Gaussian 积分、梯度、组合数边界及图内显式标记平均；精确参考不能只调用被测公式。小规模概率 atol=1e-10，梯度用绝对相对混合容忍，求积沿用 Stage3 缩放审计。

S0-B：n\<=6 完整带标签度序列图空间；枚举 K、核对行和/对称/均匀平稳、无效自环、K^L 详细平衡、用小 B,L 精确概率验证秩检验水平；与 exact enumeration 比较功效，不要求逐图 p 值相同。

S0-C：读取历史 data\_units、numerical\_quality、parameter\_summary、paired\_b\_mae\_differences 和原始 graph.json/generator\_parameters.json；验证图/真值 hash，复算原始矩、A\_m/C\_m、候选权重、真实与虚假加权质量、保留率。标签只进入评价。若 S0 不通过停止；初步信息证据不足不自动扩大。

## 17\. S1 有限样本误差来源

S1-A：GEN-IID n=100,300；a\_n=5；tau=.5,1.5；b=0,1，共8场景。每场景100张独立 statistics-only 校准图，关键协方差不稳定时增至300–500；另30–50张开发评估图。计算联合协方差、真实参数 J、局部预测与实际方差、余项、边界、多根。整图 bootstrap 估计 Sigma 与 I\_b 不确定性。

S1-B：同图 O0–O4 对照，比较 b MAE/RMSE/bias/variance/边界。区分 alpha、tau、效应实现波动及剩余随机性。保持同矩目标；已知 rho 的条件矩/复合似然单列。

S1-C：固定参数坐标及缩放，扫描 b profile、最小奇异值、局部有效信息、矩曲面、近似等矩参数组合；以 covariance 尺度比较总体矩距离及更丰富 motif，不能仅凭二维投影交叉宣称全局不可辨识。

## 18\. S2 新增统计量的有效信息

先不拟合所有方法。对 RE3/RE4/ABS3/EXT3/EXT5 比较总体矩、J、Sigma、正交对比、I\_b、预测方差、残差方差及新增响应方向。报告 I\_b(new)/I\_b(RE3)（分母近零报告绝对信息）。

逐图评价 C\_m^true(G,H)=(3/n)sum\_{e in E3}w\_m、C\_m^false(G,H)=(3/n)sum\_{e in C3\\E3}w\_m。估计总体质量比 sum\_r C\_false/sum\_r C\_true（分母0未定义）；另报逐图加权 precision 分布、真实质量保留、权重0比例、均值方差。不挑最佳 m 隐藏其他结果。

开发实验：同一批配对图，RE3、RE4、一个新恰好识别及一个新过度识别方法，保留历史必要基线。评价 b MAE/RMSE、tau MAE、a\_n MAE、边界、数值失败和成本。先 Oracle covariance 再 plug-in；仅在机制和实际改善均支持后冻结方法。

## 19\. S3 条件零假设检验

S3-null：GEN-IID b=0，n100/300，tau=0,.5,1.5，a\_n=5；每场景30图 smoke，关键 n100/n300 tau1.5 可扩至200。理论水平由构造保证，模拟检查实现与功效。

S3-positive：b=.25,.5,1,2；先 n100、tau=.5,1.5、b=.5,1，每条件30–50图。COND-T、COND-EXT、可选真实背景 parametric Oracle。显著性 .05，报 Type I、power、false negative、Wilson 或 Clopper–Pearson CI、计算成本。扫描 L 必须遵守对称/固定规则。

决策：比较原 RE3、新 raw、GATED-RE3/GATED-EXT；报告 null 正输出比例、null/positive MAE、检测功效、假阴性、模型内期望三元数。低误报若来自极低功效，则不成功。

## 20\. S4 模型失配及反例

1. GEN-CAL：历史逐图校准，检验 iid 矩有限失配。  
2. 非 Gaussian U：两点分布、Gaussian mixture、有限矩权重；仍独立 Logistic beta 的纯二元 null 条件检验有效，Gaussian 矩未必正确。  
3. 纯二元社区：rho\_ij=sigma(alpha+U\_i+U\_j+B\_{g\_i,g\_j})，b=0。非 beta null，拒绝不代表定理失效或高阶真实存在；报告失配拒绝率及高阶误估。已知社区可研究按充分统计量分层，未知社区从同图估计后条件化须另证有效性。  
4. 高阶偏向枢纽：pi\_ijk=sigma(beta0+gamma(U\_i+U\_j+U\_k))，gamma=0,.5,1，校准 beta0 使总体参与度达目标。权重可能抑制真实三元，原质量比证明不适用。报告真实保留、质量比、b 偏差和排序。

正确模型和失配场景分开汇总。所有失配均为诊断，不把模型拒绝率冒充正确 null Type I。

## 21\. S5 小规模结构恢复

仅获前置开发支持后执行。n100，a\_n=5，tau=.5,1.5，b=0,1，每条件20独立开发图。对照：全部三角形、最大团、历史 MCEM+原后验、RE3+相同公开背景近似、新参数估计+同近似、外部权重排序、真实 rho/pi Oracle、小分量精确后验。保持相同候选空间、推断预算和决策；显式报告推断质量。不得直接把共享 alpha,tau,b 当作 rho，不得把排序分数称为完整后验。参数改善而 AP 不改善时，应检查背景预测和不可辨识，不盲目复杂化。

## 22\. S6 独立确认

冻结最终算法、m、协方差规则、所有超参、L/B、随机种子命名空间、指标与成功条件。建议每主要场景至少100张未参与调参的图，按开发配对误差方差制定样本规模。预先定义多个场景及主要指标的多重比较处理。不把确认当作自动授权真实网络扩展。

## 23\. 评价规范

参数：b MAE、RMSE、signed bias、variance、median absolute error、zero/upper boundary、alpha/c、tau/v、a\_n；IID/CAL 目标分别说明。 局部信息：J、Sigma、特征值、秩、I\_b、局部方差、非线性余项、正则化和收缩值；ridge 后的逆不冒充真实信息。 检测：Type I、power、false negative、p-value 分布、链 mobility、运行时间。 结构：三元 precision、recall、F1、Jaccard、AP、Brier、marginal NLL、calibration、FP 数量、any FP probability、candidate recall；null 无正例 AP 未定义或库规定单列，不能填零混合阳性。后验概率校准仅用于概率输出，不适用于任意分数。 ${}$ \\ell\_k=\\frac{\\sum\_r\|\\widehat{\\mathcal E}*{k,r}\\triangle\\mathcal E*{k,r}\|}{\\sum\_r\|\\mathcal E\_{k,r}\|}. ${}$ 分母0单列。二元、三元分别报告，避免总体 F1 被二元主导。配对差 Delta\_r=\|bhat\_A,r-b\_r\|-\|bhat\_B,r-b\_r\|，整图配对 bootstrap；节点、边、候选、MCMC 样本、初值均不是独立网络重复。

## 24\. 工程目录

```
src/ihr/
    stage4_motifs.py
    stage4_bounded_moments.py
    stage4_weighted_triangles.py
    stage4_information.py
    stage4_covariance.py
    stage4_gmm.py
    stage4_parallel_null.py
    stage4_oracles.py
    stage4_experiments.py
    stage4_validation.py
tests/
    test_stage4_motifs.py
    test_stage4_bounded_moments.py
    test_stage4_weighted_triangles.py
    test_stage4_information.py
    test_stage4_covariance.py
    test_stage4_gmm.py
    test_stage4_parallel_null.py
    test_stage4_information_isolation.py
configs/stage4/
    s0_validation.yaml
    s0_history.yaml
    s1_information.yaml
    s1_oracles.yaml
    s2_moment_screen.yaml
    s3_null_smoke.yaml
    s4_misspecification.yaml
    s5_structure_smoke.yaml
    s6_confirmation.yaml
reports/stage4/
    preregistration.md
    theory_audit.md
    development_report.md
    decision_log.md
    numerical_validation.json
    information_summary.csv
    paired_parameter_errors.csv
    detection_summary.csv
    gate_decision.json
```

历史模块不直接重写，沿用可复现归档、图/真值哈希、源码冻结和信息权限检查。

## 25\. API 与输出

```
def observed_absence_moment(graph, m: int) -> float: ...
def population_absence_moment(n, alpha, tau, b, m, quadrature_order=64): ...
def observed_weighted_triangles(graph, m, return_candidate_weights=False): ...
def population_weighted_triangle_moment(n, alpha, tau, b, m, quadrature_order=32): ...
def nuisance_adjusted_information(jacobian, covariance, nuisance_indices, target_index, regularization=None): ...
def switch_step(graph, rng): ...
def parallel_conditional_test(graph, statistic, chain_length, n_replicates, rng): ...
def fit_stage4_moments(graph, public_config, rng): ...
```

矩输出 total/true/false 总体期望；真值逐图评价放独立 evaluation。信息输出 information、weights、nuisance/target response、estimated\_variance、rank、singular\_values、regularization、status。条件检验保存原图 hash、带标签度序列、中心 hash、分支 seeds、总提议数、成功/无效交换及 lazy step、统计量、ties、p 值、核版本。Oracle 使用单独方法 ID/API。普通输入拒绝真实参数字段。

## 26\. 数值实现与梯度

组合数比值： ${}$ \\binom{N-L}{m}/\\binom Nm=\\prod\_{r=0}^{m-1}(N-L-r)/(N-r). ${}$ 使用 log product、loggamma 或递推；m=0、N-L\<m、L=0、m=N 单独处理。q^F=exp(F log1p(-pi))，pi=0/1、空乘积0^0按事件定义处理。使用稳定 expit 和缺边概率，避免 1-h 抵消。

Gaussian quadrature 使用标准正态归一化节点 z\_l、权重 w\_l，U\_l=tau z\_l： ${}$ h\_l=\\sum\_r w\_r \\sigma(\\alpha+\\tau(z\_l+z\_r)),\\quad A\_m\\approx q^{B\_m}\\sum\_lw\_l(1-h\_l)^m. ${}$ 直接积分缺边。C\_m 中 ${}$ H\_{abc}=\\sum\_r w\_r\\prod\_{l\\in{a,b,c}}(1-\\rho\_{lr}). ${}$ 朴素 O(Q^4)，不同 m 共用 H；Q16/32 开发、Q64 审核，必要升级；einsum/分块避免 Q^4 大数组；记录时间内存及警告，不冒称普通三角 trace 复杂度。

解析梯度： ${}$ p\_{lr}=\\sigma(\\alpha+\\tau(z\_l+z\_r)),\\quad \\partial\_\\alpha p\_{lr}=p\_{lr}(1-p\_{lr}),\\quad \\partial\_\\tau p\_{lr}=(z\_l+z\_r)p\_{lr}(1-p\_{lr}). ${}$ 对 eta=alpha,tau： ${}$ \\partial\_\\eta A\_m=-mq^{B\_m}E\[(1-h)^{m-1}\\partial\_\\eta h\],\\quad \\partial\_b A\_m=-B\_mq^{B\_m-1}E\[(1-h)^m\]/K\_n. ${}$ m=0 导数为0。设 P\_m=prod R\_a^(m)，V\_m=pi+qP\_m： ${}$ \\partial\_\\eta C\_m=K\_nq^{F\_m}E\[mH\_0^{m-1}(\\partial\_\\eta H\_0)V\_m+H\_0^mq\\partial\_\\eta P\_m\], ${}$ ${}$ \\partial\_b C\_m=-F\_mq^{F\_m-1}E\[H\_0^m V\_m\]+K\_nq^{F\_m}E\[H\_0^m\\partial\_b V\_m\], ${}$ ${}$ \\partial\_b V\_m=(1-P\_m)/K\_n+q\\partial\_b P\_m,\\quad \\partial\_b R\_a^{(m)}=(N-m)(1-\\rho\_a)q^{N-m-1}/K\_n. ${}$ N=m 时 R 的 b 导数为0；边界采用多项式或展开乘积单侧导数，不直接除 q、R 或 H\_0。全部解析梯度经独立数值差分核对。

## 27\. 阶段门槛与停止标准

以下是待审核并预注册的建议标准，不是已达成结果。

- Gate S0：关键概率、参考枚举、边界、梯度、条件核、信息隔离、历史回归全部通过。关键公式失败则停止。  
- Gate S1：报告统计波动、局部反演及余项，Oracle 分解、边界、协方差不确定性。局部近似失败亦有科研价值，修正解释而非隐瞒。  
- Gate S2：至少一个强异质阳性条件中局部预测 b 方差下降且实际开发 MAE 或 RMSE 改善；不能明显伤害 null，真实质量不能近乎全部丢失，无严重积分/优化问题。信息提升不代替实际性能。  
- Gate S3：可交换性实现和小图验证通过，null 无明显实现错误，阳性功效有用；建议强异质 b=1 功效\>=.8，不能靠极低功效减少误报。  
- Gate S4：至少一种新估计或排序在强异质阳性有开发支持且 null 无不可接受损害，才授权有限结构诊断，不授权完整真实数据。  
- Gate S5：冻结方法后独立确认；RE3 强异质 MAE 改善、弱异质无明显损害、null/阳性权衡、结构 AP/F1、基线质量。不得依据结果降低标准。不成功时允许否定性结论。

## 28\. 结论报告规范

区分 A 数学恒等式（A\_m、C\_m）；B 假设下不等式（期望质量比）；C 局部近似（协方差传播、有效信息）；D 经验结论（MAE/AP/F1）。不得将 C/D 升级为 A/B。完整报告新增矩冗余、GMM 失败、真实质量损失、功效不足、失配、参数改善但结构不改善等负结果。零概率、不可行、超资源或未运行明确记录，不填伪造数据。

## 29\. 理论价值与创新性

SUGM、GMM、nuisance 正交投影、beta 度条件化、可交换 MCMC 检验、贝叶斯超图重建与恢复阈值均已有基础。候选原创贡献须进一步查新：异质有限投影下局部有效信息与估计风险；具有精确有限期望的缺边/外部邻域统计量；期望虚假/真实质量抑制与真实信号保留及估计信息权衡；检测、共享强度估计、具体重建的定量联系；有限强异质下渐近一致性与实际恢复的差异。数学正确性不证明创新，性能尚待实验。

## 30\. 参考文献及阅读任务

- Chandrasekhar & Jackson, A Network Formation Model Based on Subgraphs, Review of Economic Studies (2025). [https\://doi.org/10.1093/restud/rdaf013](https://doi.org/10.1093/restud/rdaf013) ; [https\://arxiv.org/abs/1611.07658](https://arxiv.org/abs/1611.07658) — 潜在子图生成、间接子图、识别及稀疏条件。  
- Monte Carlo Goodness-of-fit Tests for Degree Corrected and Related Stochastic Blockmodels, JRSS B. [https\://doi.org/10.1093/jrsssb/qkad084](https://doi.org/10.1093/jrsssb/qkad084) — 充分统计量、条件图空间、Markov bases。  
- Besag & Clifford, Generalized Monte Carlo Significance Tests, Biometrika 76(4), 633–642 (1989). [https\://academic.oup.com/biomet/article-abstract/76/4/633/254338](https://academic.oup.com/biomet/article-abstract/76/4/633/254338) — parallel 构造、可逆性、有限样本水平及功效。  
- Sampling for Conditional Inference on Network Data. [https\://experts.illinois.edu/en/publications/sampling-for-conditional-inference-on-network-data/](https://experts.illinois.edu/en/publications/sampling-for-conditional-inference-on-network-data/) — 固定度序列采样与重要性权重；重要性样本非自动均匀。  
- Young, Petri & Peixoto, Hypergraph Reconstruction from Network Data, Communications Physics (2021). [https\://doi.org/10.1038/s42005-021-00637-w](https://doi.org/10.1038/s42005-021-00637-w) — 投影不可辨识、贝叶斯重建。  
- Wang & Kleinberg, From Graphs to Hypergraphs: Hypergraph Projection and its Reconstruction, ICLR (2024). [https\://arxiv.org/abs/2401.08519](https://arxiv.org/abs/2401.08519) — 嵌套、虚假团、结构信息损失。  
- Bresler, Guo & Polyanskiy, Thresholds for Reconstruction of Random Hypergraphs From Graph Projections, COLT (2024). [https\://proceedings.mlr.press/v247/bresler24a.html](https://proceedings.mlr.press/v247/bresler24a.html)  
- Bresler, Guo, Polyanskiy & Yao, Partial and Exact Recovery of a Random Hypergraph from its Graph Projection, COLT (2025). [https\://proceedings.mlr.press/v291/bresler25a.html](https://proceedings.mlr.press/v291/bresler25a.html) — 均匀随机模型阈值不得直接推广当前异质背景。  
- Morgan & Guo, Achievability of Heterogeneous Hypergraph Recovery from its Graph Projection, preprint (2026). [https\://arxiv.org/abs/2603.01268](https://arxiv.org/abs/2603.01268) — 混合阶数与不同生成强度；区别节点背景异质性。

正式投稿前核查原文、假设、作者和定理，不依据标题宣称首次提出。

## 31\. 研究时间安排（建议）

第1–2周 S0 理论审计、测试及历史复算；第3周 S1 协方差/信息/Oracle；第4–5周 S2 新矩及 GMM，最多保留两个方法；第5–6周 S3 条件检验及门控；第7周 S4 失配；第8周阶段决策，获得支持才运行有限 S5；其后独立确认。时间仅为计划，不保证成功。

## 32\. 开发大模型首次执行清单

第一次只执行 S0 数学与历史诊断，不一次运行 S0–S6。

1. 读取 Stage3 开发报告、理论审计、研究协议、当前源码与归档清单，记录 commit、依赖及运行环境。  
2. 独立核对第4、6–9、11节推导；发现错误先修理论，禁止改定义迎合测试。  
3. 最小实现 stage4\_motifs、bounded\_moments、weighted\_triangles、information、parallel\_null；不立即实现全量 GMM、全图推断、GNN、量子或真实网络。  
4. S0 精确概率、离散穷举、梯度、Gaussian 求积、条件核、信息隔离、历史回归，保留失败。  
5. 历史图计算原始/新矩、协方差、真实/虚假质量、保留率与初步有效信息。  
6. 生成阶段报告：数学正确性、源代码位置、测试、历史诊断、真实信号、背景抑制、信息比较、问题和是否授权 S1。Gate S0 失败则停止；即使通过，也不自动扩大实验。

## 33\. 最终原则

不是证明模型必然有效，而是确定普通图中的哪些信息可区分二元与高阶机制、什么有限网络条件下可以稳定区分、哪些误差不可避免。优先检验外部邻域加权的精确有限矩、真实质量保留与局部信息，而非直接扩展优化模型。参数估计、检测与结构恢复是不同目标。数学公式有明确条件，新增方案未完成正式性能实验，原创性待查新。所有新结果和代码均在独立开发/确认流程中验证。

# END OF PROTOCOL