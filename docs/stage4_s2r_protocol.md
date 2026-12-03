# IHR Stage 4 — S2r Research and Implementation Protocol

# 加权非线性最小距离求解器修复、数值误差控制与统计优势保持验证

版本：S2r-protocol 1.0（研究设计，待冻结、待执行） 日期：2026-12-03 证据基线：Saxon0918/IHR main，commit fd0092c729a4bcbf7139e2ba618902ae90bda382，IHR 0.7.1。 S2 研究冻结源码 SHA256：06191bc53d66fcce2b90e73225bded773bae87d02393e0dd6ecaebdfd45f18f8。 文件用途：供研发人员或代码生成模型直接执行。本文不是实验结果报告，不宣称新求解器已经通过验证。

## 0\. 研究目标与严格范围

### 0.1 核心研究问题

从一张无噪声二元投影图 G 推断混合二元/三元超图总体生成参数。S2 已证明在历史强异质网络上，EXT3、EXT5 的近似非线性输出显著降低三元强度估计误差，但固定 Oracle 协方差加权的 EXT5 大量不满足独立 KKT 条件。尚不能将这些输出的统计风险等同于理想固定权重最小距离估计器的风险。

S2r 要回答：

1. 加权拟合的 KKT 失败究竟是尺度、局部病态、提前终止、预算分散、边界、积分误差，还是实际遗漏更好解造成的？  
2. 在不修改生成模型、统计矩、权重矩阵和规范目标的情况下，能否通过稳定的最终联合精修获得更可靠的局部驻点？  
3. 数值修复对最终 b、背景参数及统计风险的影响有多大？  
4. 修复是否在固定30秒/300次总体矩评估的完整预算以及实际 FGMM 的12秒/120次 pilot、15秒/180次 refit 预算下可用？  
5. 若复杂加权方法的额外收益有限，简单 EXT3-PROFILE 和 EXT5-I 是否仍值得保留为独立路线？

### 0.2 不做什么

- 不修改 GEN-IID、OR 投影、九维矩定义、标记比例、参数盒、原始 S1 校准协方差、S2 公共矩尺度。  
- 不新增统计量、不扫描新的 m、不扩大 n、不引入量子游走、GNN、真实数据或其他超边阶数。  
- 不执行 S3、S4、S5、S6，不开展正式高阶存在检验或真实超边恢复。  
- 不生成完整 S2d 的600张 DEV 网络，也不生成完整协方差 bank，不启动 S2e。  
- 不允许真值参与初始化、终止、候选选择、求积阶数、预算、阻尼、步长或回退。真值仅用于模拟生成、明确的 Oracle 权重及事后评价。  
- 不修改原 Gate C 的历史布尔值和已闭合结果；不得覆盖旧报告、重新标注旧 KKT 失败或删除失败图。  
- 不因希望证明新模型有效而选择较高 b 性能的候选。算法选择必须只依据可观测输入、规范目标及数值诊断。  
- S2r 的新鲜 Oracle 图属于独立数值/机制验证，不是 S2e graph-only 确认。

### 0.3 研究阶段授权

先执行 R0 只读证据审计和 R1 数学/软件验证，再执行 R2 历史主场景修复验证。仅在数值门槛支持时进入 R3 全历史场景复核、R4 缩短预算压力试验、R5 独立 Oracle 数值验证。S2d 需要另行审查与批准，S2e 仍需单独授权。下述数字为拟冻结的建议协议，不是现有运行事实。

## 1\. 已有证据：不能把统计进展误判为模型失败

### 1.1 来源与版本

以下链接固定到实际审查提交，禁止将后续 main 的变化混入基线：

- 主报告：[https\://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/development\_report.md](https://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/development_report.md)  
- Gate：[https\://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/gate\_decision.json](https://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/gate_decision.json)  
- 数值机制：[https\://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/C\_n100\_Oracle\_KKT\_mechanism.json](https://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/C_n100_Oracle_KKT_mechanism.json)  
- 独立建议：[https\://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/C\_independent\_expert\_review\_recommendation.md](https://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/C_independent_expert_review_recommendation.md)  
- 源审查：[https\://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/independent\_source\_review.md](https://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/independent_source_review.md)  
- 预注册：[https\://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/preregistration.md](https://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/preregistration.md)  
- 契约：[https\://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/STAGE4\_S2\_CONTRACT.md](https://github.com/Saxon0918/IHR/blob/fd0092c729a4bcbf7139e2ba618902ae90bda382/STAGE4_S2_CONTRACT.md)  
- 主要 CSV：[https\://github.com/Saxon0918/IHR/tree/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/analysis/e13e43a8ef54e61b](https://github.com/Saxon0918/IHR/tree/fd0092c729a4bcbf7139e2ba618902ae90bda382/reports/stage4/s2/analysis/e13e43a8ef54e61b)  
- 源码：[https\://github.com/Saxon0918/IHR/tree/fd0092c729a4bcbf7139e2ba618902ae90bda382/src/ihr](https://github.com/Saxon0918/IHR/tree/fd0092c729a4bcbf7139e2ba618902ae90bda382/src/ihr)

S2a 首次247/249检查通过，两个失败为 a=9,v=6.25,b=4 处的一维背景梯度积分收敛问题。修正一维背景有效阶数 min(512,2Q) 后321/321通过；仓库安装日志760 tests passed, 1 deprecation warning。没有失败或跳过。本文未重新执行这些测试。

S2b：312总体参数点、888反演、24剖面、240历史图。888次均有合法参数输出，116条 KKT 未满足；EXT3 6、EXT5 13个总体反演未认证真值附近候选。四强异质主锚点支持有限可达性，不证明全域唯一。

S2c：12场景各30张历史 S1 EVAL，共360张；2520主拟合、90额外 Oracle 对照。没有新独立性能图，DEV、bank、EVAL2均为0。全部2520主输出合法不等于全部收敛；原报告门槛正确地保留统计筛查通过而拒绝 S2d 准入。

### 1.2 主场景统计结果

a\_n=5, tau=1.5, b=1，所有方法使用同一30张图/条件。

| 方法 | n100 MAE | n100 MSE | n300 MAE | n300 MSE |
| :---- | ----: | ----: | ----: | ----: |
| B0 原RE3 | .403431 | .289077 | .333378 | .152921 |
| B1 共用RE3-I | .403431 | .289077 | .333378 | .152921 |
| N1 EXT3-PROFILE | .225689 | .076810 | .128423 | .025564 |
| B3 EXT5-I | .249145 | .091024 | .127314 | .024378 |
| O5 EXT5 Oracle W | .217620 | .070450 | .122765 | .023241 |
| RE4-I | .842663 | .965489 | .886198 | 1.058979 |
| O4 RE4 Oracle W | .249306 | .122650 | .185083 | .064658 |

O5/B1 MAE ratio=.539424/.368244，改善46.06%/63.18%，历史配对95% MAE差区间\[-.299057,-.074556\]、\[-.284395,-.141237\]。这些区间条件于冻结 CAL R500 和近似数值 pipeline。

EXT5-I 已贡献 RE3→O5 总MAE下降的83.03%/97.84%（算术分解，不是因果分解）；Oracle权重相对 EXT5-I 额外下降12.65%/3.57%。EXT3 比 O5 的 MAE仅高3.71%/4.61%。因此不能把所有研究价值绑定在复杂 FGMM 上，但也不能在历史结果出现后直接把主要方法从 N2 换成 N1/B3。

强异质 null：

| 方法 | n100 MAE | n300 MAE | n100 b\>.1 | n300 b\>.1 |
| :---- | ----: | ----: | ----: | ----: |
| B1 | .204582 | .256121 | 11/30 | 19/30 |
| N1 | .044216 | .005441 | 6/30 | 0/30 |
| B3 | .026389 | .026233 | 3/30 | 2/30 |
| O5 | .031061 | .005851 | 2/30 | 0/30 |

这里的 b\>.1 只是估计诊断，不是显著性检验。强阳性中 B1 近零2/30、1/30，新方法0/30。均匀和弱异质条件没有建立普适优势。n300均匀 null 的 O5/B1 MAE比1.23577，绝对差+.001369，MAE差区间跨0，但MSE差95%区间\[.00000525,.00017866\]全为正。

强阳性背景a MAE，B1为1.514137/1.137735，N1为1.153227/.884040，B3为1.136174/.875334，O5为1.138762/.941128。加权未同时改善所有参数；不等于逐节点 U 或逐边 rho 恢复。

### 1.3 数值质量问题

| 方法 | 全部KKT通过/360 | n100强阳性/30 | n300强阳性/30 |
| :---- | ----: | ----: | ----: |
| B1 | 347 | 29 | 30 |
| N1 | 351 | 29 | 30 |
| B3 | 351 | 28 | 29 |
| O5 | 20 | 7 | 1 |
| RE4-I | 331 | 26 | 24 |
| O4 | 94 | 15 | 18 |

B0使用不同质量格式，不能计成零通过。O5 的 Q128 审计完整321/360，O4 332/360；两主场景 O5 60/60完整。这说明积分复评、KKT和合法性为不同维度。

n100强阳性O5 30张：

- 22次ftol、3次xtol、5次单次nfev上限。  
- 23次KKT失败中18次 optimizer.success 为真。  
- 失败投影梯度 min1.369e-6、median3.735e-5、p90 1.366e-4、max2.344e-3；规范阈值1e-6。  
- Q64/Q128最大缩放矩差1.408e-9，最大规范梯度差4.101e-7；0次精修触发。  
- 总调用median165.5、max212（cap300）；wall median11.45s,max14.74s（cap30s）。  
- 已发现近最优候选 b 跨度median3.849e-7、max1.739e-5。该跨度不是精确数值误差界、置信区间或全局保证。  
- 两主场景合计10个真值起点诊断未见实质目标/b变化；不能由此认证所有图。  
- n300主条件主要26次ftol，29/30 KKT失败，报告未见总预算耗尽。

S2c 原有线性/平移盒QP/非线性 b MSE：B1 n100 .662880/.296632/.289077；n300 .783050/.158828/.152921；O5 n100 .064651/.064651/.070450；n300 .026063/.026063/.023241。RE3很大部分线性风险下降已经来自盒约束；O5在这些阳性样本的线性解不需平移盒调整。不能把该结果推广为理论MSE界。

### 1.4 经验矩边界证据

重新汇总 F2\_historical\_feasibility.csv：240历史图33次必要条件违反全部在均匀背景；均匀null n100 14/20、n300 17/20，均匀阳性2/20、0/20；其他160张均无该必要条件违反。均匀阳性每个n另有13/20的有限精确匹配上界低于生成真b=1。

解释：均匀null总体 A\_m=u^m。分别无偏的经验 A 与 u，非线性组合满足 E\[Ahat-u\_hat^m\]\<=0（m\>1,Jensen）。在非退化情况下严格小于。该推导不决定违反概率，但解释边界困难。严格禁止用经验均值/A推导的精确匹配范围限制完整GMM参数盒。

### 1.5 假设与可证伪条件

H-R1：停止规则与规范KKT不一致是主要可修复因素；若联合精修后仍有大量失败，需检查积分/精度/局部几何而非放宽阈值。 H-R2：加权白化后的几何、残差非零曲率、边界及数值消减可能放大规范梯度，须通过逐图对照区分。 H-R3：在同一固定W、同一Q128目标下，通用最终精修能降低Q和KKT残差；该目标改善不必然降低真实b误差。 H-R4：多数旧主场景解已靠近某个合理驻点，精修后b变化较小；若明显变化，则旧统计结果仅代表近似数值规则，需更新解释。 H-R5：N1、B3的历史统计优势和数值稳定性不会因通用修复而被抹消；若复杂加权方法无法在资源下可靠实现，应另行预注册简单估计路线。 H-R6：修复可在新的独立Oracle样本、包括边界和弱识别场景中复现，而非仅对旧52个主失败定制。

## 2\. 保持不变的生成模型、统计目标及信息权限

n\>=3，K=C(n−1,2)，Z\_e~~Bern(pi)，pi=b/K。U\_i iid N(0,v)，rho\_ij=sigma(alpha+U\_i+U\_j)，D\_ij\|U~~Bern(rho\_ij)。Z独立于U、D；G\_ij为D与所有覆盖该对的Z的OR。 a\_n=(n−1)E rho\_ij，E N3=nb/3。a=5仅生成条件，不是估计约束。 theta=(c,v,b)=(alpha+log(n−1),tau²,b)，有限盒 Theta=\[−8,5\]×\[0,6.25\]×\[0,min(4,K)\]。原B0的零背景闭包单独保留，新方法不新增闭包。

九维矩 X=(mu,f2,t,f3,A10,A30,C05,C10,C20)，S=diag(7,70,5,1000,1,1,5,5,5)。RE3=(mu,f2,t)，RE4=(mu,f2,t,f3)，EXT3=(mu,A10,C10)，EXT5=(mu,A10,A30,t,C10)。标记 m 使用现有半进位、分母n−1/n−3。g(theta)=E\_theta X，J为(c,v,b)方向解析Jacobian。沿用修正的一维背景 min(512,2Q) 规则和v=0 Gaussian heat derivative。

设选定子矩阵尺度 S\_p，x\_s=S\_p^-1 X，g\_s=S\_p^-1g，r=x\_s−g\_s，J\_s=∂g\_s/∂theta。 规范目标（所有阶段报告相同单位）： ${}$ \\boxed{Q\_W(\\theta)=r(\\theta)^T W r(\\theta),\\qquad W=W^T\\succ0.}\\tag{1} ${}$ I方法 W=I；Oracle-W使用原S1独立CAL R500对应的冻结标准化协方差逆，严格核对场景、子矩阵、尺度、哈希。不得重估EVAL协方差；不得为了数值稳定改为不同W或隐性ridge并仍称相同目标。实际 FGMM 的工作W依赖pilot，尚未执行；本阶段只在给定固定W下修复通用求解器。

OBSERVE/ESTIMATE 接口不得接受目标真值、场景、H/U/D/N3、rho。ORACLE模块单独传入冻结权重，不能通过权重诊断再传入真值起点。EVAL只在输出冻结后连接真值。所有新鲜图使用独立随机角色与旧S1/S2和CAL分离。历史重跑使用原存档G、X、W，不把同一图重复计为独立数据。

## 3\. 理论一：规范目标、白化、坐标缩放与数值一致性

### 3.1 等价白化而非改变统计目标

令 R 为满足 R^T R=W 的因子（不必为对称平方根）。若 W=LL^T 为Cholesky，取R=L^T。定义 ${}$ z=Rr,\\qquad B=RJ\_s. ${}$ 则 ${}$ Q\_W=\|z\|^2,\\quad \\nabla\_\\theta Q\_W=-2B^Tz=-2J\_s^TWr.\\tag{2} ${}$ SciPy least\_squares 可传入 residual=-z, jac=B；其 cost=Q\_W/2。必须在记录时换回规范Q、梯度，不混淆1/2因子。

若原工作协方差 C=LL^T 且 W=C^-1，R=L^-1 也满足R^TR=W；三角求解可避免额外显式求逆，数值路径可能更稳定。若已有冻结W，首选直接因子化该W；仅在验证因子表示同一规范目标（目标/梯度差在误差容忍内）后，才允许用协方差因子等价计算。不得将谱截断、ridge或改变小特征值伪装成等价白化。

保存三条计算：

- canonical r^TWr 与 \-2J\_s^TWr；  
- factor \|\|Rr\|\|² 与 \-2(RJ\_s)^T(Rr)；  
- 指定压力点用更高精度点积/独立高精度参考（仅使用冻结矩及梯度，必要时再独立积分）。 三者有差异时区分线性代数舍入和总体矩求积误差。高精度点积不能修复输入J或g本身的积分误差。

### 3.2 正标量缩放及参数坐标变换

任意固定s\>0： ${}$ \\arg\\min\_{\\Theta}Q=\\arg\\min\_{\\Theta}Q/s. ${}$ 令P=diag(p\_c,p\_v,p\_b)≻0，theta=theta\_ref+P y。变换后的边界为P^-1(l−theta\_ref),P^-1(u−theta\_ref)。 ${}$ \\bar f(y)=-Rr(\\theta)/\\sqrt{s},\\quad \\bar J(y)=RJ\_s(\\theta)P/\\sqrt{s},\\quad \\nabla\_y(Q/s)=P^T\\nabla\_\\theta Q/s.\\tag{3} ${}$ 这是等价坐标/目标尺度变换。优化器内部使用的P与s可以由观测矩、公开盒、冻结W和初始点的J决定，但必须在一次求解内固定或作为明确的数值路径；最终规范梯度必须映射回theta，并使用原固定参数尺度和原KKT容忍。不能用s把未通过的规范梯度变小后宣称解决。

主修复不改变规范目标或KKT尺度。先使用原公共P=I及s=1；可预注册数值对照P列均衡： p\_j=clip(1/max(\|\|B\[:,j\]\|\|,eps),p\_min,p\_max)，再除以几何平均或使用公开尺度上限；s可取max(1,\|\|W\|\|\_2)等正标量。具体规则先技术测试冻结，不按真实b风险选择。由于ftol/xtol/gtol定义不同，缩放并不保证使迭代更好。

### 3.3 数值病态的诊断层次

W的条件数反映矩空间的各向异性；真正局部参数几何还取决于B=RJ\_s。 ${}$ H\_{GN}=2B^TB,\\qquad \\kappa\_2(H\_{GN})=\\kappa\_2(B)^2 ${}$ 仅在B满列秩时成立。若秩亏，记录奇异/弱方向，不以有限数代替无限条件数。若某些边界活跃，至少报告自由方向B\_F及关键锥方向；仅看B整体条件数不能解释所有边界问题。

完整Hessian： ${}$ \\boxed{H\_Q=2J\_s^TWJ\_s-2\\sum\_i(Wr)*i\\nabla^2 g*{s,i}.}\\tag{4} ${}$ 因此 H\_GN 正定并不保证 H\_Q 正定，尤其过识别模型残差通常不为零。S2r需同时诊断残差曲率项。通过规范梯度的独立中心差分（内部）和合法单侧差分（边界）计算小型Hessian；对称化之前记录反对称误差、差分步长、阶数敏感性。Hessian只为诊断，主算法不依赖未验证的二阶导数。

记录 W谱、B奇异谱、B\_F谱、未白化J\_s谱、规范梯度范数、\|\|z\|\|、H\_GN和可用H\_Q的最小特征值。不能把条件数大、相关性或相关系数当作已经证明的因果机制。

## 4\. 理论二：约束KKT、投影梯度与原容忍的一致性

### 4.1 参数盒上的精确一阶条件

设 l\<=theta\<=u，固定Oracle坐标应作为等式约束（从自由变量剔除），不与临时搜索面混淆。定义外法锥 N\_Theta(x)={n:n^T(y−x)\<=0,∀y∈Theta}。 ${}$ 0\\in\\nabla Q(x)+N\_\\Theta(x) \\Longleftrightarrow \\nabla Q(x)^T(y-x)\\ge0,\\quad\\forall y\\in\\Theta.\\tag{5} ${}$ 逐坐标：内部梯度0；下界梯度\>=0；上界梯度\<=0；固定坐标不限梯度符号。此为局部最优的必要条件，不是全局/二阶充分条件。

对正对角D定义 ${}$ M\_D(x)=x-\\Pi\_\\Theta(x-D\\nabla Q(x)).\\tag{6} ${}$ 盒投影逐坐标clip。由投影最优性或逐坐标讨论可知M\_D=0当且仅当(5)。一般非对角预条件器不能直接与欧氏clip混用，需要相应度量投影。本研究保持原S2 D=diag(parameter\_scales²)=I、parameter\_scales=(1,1,1)，规范残差 ${}$ \\epsilon\_{\\rm KKT}=\|M\_D(x)/p\_{\\rm canonical}\|\_\\infty,\\quad tol=10^{-6}. ${}$ boundary\_atol=1e-8保留；活跃标签用于辅助，规范映射不依赖标签误判。检查有限性、可行性、固定坐标一致性。只有真正固定Oracle坐标的梯度可屏蔽，临时b=0或固定b剖面候选进入全问题比较时必须检查所有原自由坐标。

### 4.2 为什么 ftol/xtol/gtol 不等价于规范KKT

当前SciPy TRF求解cost=Q/2，ftol关心相对cost下降且模型一致性，xtol关心步长，gtol使用与边界距离有关的梯度缩放。任何一个成功停止不等于原规范投影梯度\<=1e-6。以安装环境实际SciPy版本为准核对行为；不能假定当前网页版本与运行版本完全相同。

一维局部二次模型 Q(x+d)=Q(x)+g d+0.5 h d²，h\>0，Newton步−g/h，下降g²/(2h)。h大时即便规范g未达tol，目标变化和步长仍可能很小。这是合理的机制假设，不说明所有旧输出远离最优。 同时，TRF内部scale、cost的1/2与原KKT尺度不同。原代码选择Q128审计包装点时 optimizer\_success 可能为包装默认值；诊断必须匹配原Q64来源/实际精修来源，不能将包装字段当作新优化终止事实。

### 4.3 边界附近的有限阈值

例如x\_j距下界1e-8，梯度强烈为正，则M\_j可能仅为该距离；映射可很小而原始梯度非零。这符合距离型投影残差，但不能简单说当前参数正好位于边界或统计量精确为0。 因此同时保存 exact\_zero、near\_zero、distance\_to\_bound、gradient\_sign、映射、active\_mask。将候选坐标精确吸附到边界仅作为显式面优化候选，必须在相同目标上比较并重新优化其他自由方向。禁止在最终结果上无条件将小b截为0。

### 4.4 投影下降方向的数学保障

令 t\>0，y=Pi\_Theta(x−t∇Q(x))，d=y−x。投影的变分不等式取可行点x： ${}$ \\nabla Q(x)^Td\\le-\|d\|^2/t.\\tag{7} ${}$ 因此当d≠0时为下降方向。若∇Q在包含线段的区域L-Lipschitz， ${}$ Q(x+d)\\le Q(x)-\[1/t-L/2\]\|d\|^2.\\tag{8} ${}$ 当0\<t\<2/L时充分下降。L未知，可做有限回溯；实际接受使用同一规范目标，不用真实误差。正对角度量也可用对应加权范数推导，但本协议主后备采用欧氏投影与固定公共尺度，避免实现混乱。有限预算下不承诺一定收敛；回溯失败必须记录。

## 5\. 理论三：KKT失败的实际参数误差有多大？

### 5.1 无约束局部强凸误差界（条件性定理）

设x*为同一凸邻域内的内部驻点，并假设在连接x与x*的区域中 H\_Q\>=gamma I，gamma\>0。由积分中值/强单调性： ${}$ (\\nabla Q(x)-\\nabla Q(x^*))^T(x-x^*)\\ge\\gamma\|x-x^*\|^2. ${}$ 由于∇Q(x*)=0，Cauchy-Schwarz给出 ${}$ \\boxed{\|x-x^*\|\\le\|\\nabla Q(x)\|/\\gamma.}\\tag{9} ${}$ 特别地 \|b−b{opt}\|\<=该界。这里 b\**{opt} 是同一数值目标的局部最优参数，不是生成真b。只有局部Hessian估计、Gauss-Newton特征值或有限网格无负值，均不能证明邻域强凸性；在未获得解析/验证型下界前，只能报告条件性/启发式误差诊断，不能称认证误差上界。

### 5.2 约束边界的可解释误差关系

对一般边界最优，不能直接使用内部梯度为0的式(9)。定义 y=Pi\_Theta(x−t∇Q(x))。投影给出 ${}$ n\_y=(x-y)/t-\\nabla Q(x)\\in N\_\\Theta(y). ${}$ 所以 ${}$ e\_y=\\nabla Q(y)+n\_y=(x-y)/t+\\nabla Q(y)-\\nabla Q(x)\\in \\nabla Q(y)+N\_\\Theta(y). ${}$ 若在包含x,y,x*的凸邻域（与盒相交）内∇Q L-Lipschitz且gamma-强单调，法锥单调性给出 ${}$ \\gamma\|y-x^*\|^2 \\le e\_y^T(y-x^*)\\le\|e\_y\|\|y-x^*\|. ${}$ 故 ${}$ \\boxed{\|x-x^\*\|\\le \[1+(1/t+L)/\\gamma\]\|x-y\|.}\\tag{10} ${}$ t=1时映射与规范M一致；可在公开尺度坐标使用等价公式。该界同时需要gamma与L且可能较松，不能直接从一次KKT残差给出可靠参数误差。若Hessian非正定、弱识别或区域未验证，返回 not\_certified。

### 5.3 局部目标差及参数误差

若Q在同一凸邻域gamma-强凸、x*为该约束集合内最优，变分不等式得到 ${}$ Q(x)-Q(x^*)\\ge\\frac\\gamma2\|x-x^*\|^2.\\tag{11} ${}$ 如果仅有高预算参考x\_ref而非认证最优，Q(x)−Q(x\_ref)不是Q(x)−Q(x*)的上界，不能代入(11)声称严格误差上界。保存参考差与位移，称经验数值差。

当内部、满秩且残差曲率可忽略，局部GN步≈(B^TB)^-1 B^Tz，利用SVD给出计算稳定的校正尺度；若真实Hessian有负特征值，则至少说明二阶条件可能有问题。受约束局部最小的二阶必要条件是沿关键锥内允许方向非负，不是要求全部方向Hessian正定。活跃约束严格互补时可辅助检查自由子空间；弱互补时需考虑可能释放的方向。

### 5.4 目标参数方向的Schur曲率与有效数值敏感性

将局部Hessian写成参数eta=(c,v)和b的块矩阵： ${}$ H=\\begin{pmatrix}H\_{\\eta\\eta}\&H\_{\\eta b}\\H\_{b\\eta}\&H\_{bb}\\end{pmatrix}. ${}$ 在内部、H\_etaeta正定且局部 nuisance 解 eta(b) 光滑时，由∇eta Q=0隐函数： ${}$ d\\eta/db=-H\_{\\eta\\eta}^{-1}H\_{\\eta b}, \\qquad \\boxed{Q\_{\\rm prof}''(b)=H\_{bb}-H\_{b\\eta}H\_{\\eta\\eta}^{-1}H\_{\\eta b}.}\\tag{12} ${}$ 在局部二次模型内，把非零梯度g=(g\_eta,g\_b)消去eta后，b校正为 ${}$ d\_b=-\\frac{g\_b-H\_{b\\eta}H\_{\\eta\\eta}^{-1}g\_\\eta} {H\_{bb}-H\_{b\\eta}H\_{\\eta\\eta}^{-1}H\_{\\eta b}}.\\tag{13} ${}$ 只有分母正且远离0时才使用；边界、奇异或多分支改用联合约束子问题。此为局部目标曲率，不是统计有效信息的严格估计；在GN近似中它与白化Jacobian消去nuisance后的Schur结构相关。记录 b 方向建议校正与实际精修位移的对应关系。禁止显式求逆或除近零；用稳定线性求解/SVD。

## 6\. 理论四：积分误差、梯度误差与数值停止的可区分性

### 6.1 固定W下求积误差传播

设低阶与高阶（或理想总体）标准化矩/梯度之差为 Δg,ΔJ，定义高阶r\_H、J\_H和低阶r\_L=r\_H−Δg、J\_L=J\_H+ΔJ（Δg=g\_L−g\_H，ΔJ=J\_L−J\_H）。则 ${}$ \\nabla Q\_L-\\nabla Q\_H \=-2{\\Delta J^T W r\_H-J\_H^TW\\Delta g-\\Delta J^TW\\Delta g}. ${}$ 用R^TR=W可得较贴近加权尺度的界： ${}$ \|\\nabla Q\_L-\\nabla Q\_H\|\_2 \\le2(\|R\\Delta J\|\_2\|Rr\_H\|\_2+ \|RJ\_H\|\_2\|R\\Delta g\|\_2+ \|R\\Delta J\|\_2\|R\\Delta g\|\_2).\\tag{14} ${}$ 目标差满足 ${}$ \|Q\_L-Q\_H\|\\le2\|Rr\_H\|\|R\\Delta g\|+\|R\\Delta g\|^2.\\tag{15} ${}$ 因此不能只看未白化矩差。协方差的高精度方向可能放大很小的积分误差。

盒投影非扩张，对同一x、D： ${}$ \|M\_D^{(L)}(x)-M\_D^{(H)}(x)\|\_2\\le\|D(\\nabla Q\_L-\\nabla Q\_H)\|\_2.\\tag{16} ${}$ D对角时也可直接逐坐标给∞范数界。若理想梯度有经过验证的误差上界δ，则规范KKT残差相差至多相应δ；但Q64/128的差不是无限阶误差的认证上界，不能声称已经证明理想积分的KKT。

### 6.2 统一积分阶数与明确审计

原Q64→Q128复评规则、scaled moment tolerance1e-5、gradient difference tolerance1e-5仍保留。绝对KKT阈值为1e-6，比原积分梯度变化阈值更严格。新增的机制诊断（非替换原门槛）：在最终点记录规范梯度差相对于1e-6的大小，及(14)实际界；指定压力点额外Q256对照（需评估成本），必要时自适应独立积分用于少量标量/小维参考。

主要生产目标仍为Q128近似定义下的统一规范目标。若额外高阶精修被预先允许，则整个比较池须在同一阶数复评，不把不同阶数目标差当作下降；注明额外预算/阶段。默认S2r只在Q128精修，Q256只用于独立诊断。若Q128/256差已可能影响KKT分类，报告integration\_uncertain，不能把Q128通过当成理想总体精确驻点。不得默认每图使用昂贵Q256。

### 6.3 KKT失败分层（按数值证据，不按真值）

标签可多选：

- termination\_mismatch：内部成功或单次限额，但规范KKT失败。  
- budget\_fragmented：总预算未耗尽且候选未获联合精修。  
- boundary\_mismatch：近界/面候选全梯度不满足，释放或联合面求解后明显改善。  
- integration\_sensitive：同点Q64/128/256或独立参考的梯度差影响分类。  
- cancellation\_sensitive：规范与因子/高精度点积明显不同。  
- weak\_direction：B或自由子空间严重病态、Schur方向弱。  
- curvature\_sensitive：完整Hessian与GN差明显、局部模型预测失准。  
- alternative\_basin\_found：同目标下独立参考找到实质更低Q。  
- unresolved：证据不足。

不能由白化条件数大、ftol或旧候选跨度单独确定原因。用预先规定的对照实验检验哪个机制改变了实际KKT和参数位移。

## 7\. 理论五：稳定的联合精修算法

### 7.1 选择原则

先研究最小改动的KKT驱动TRF精修；同时设计一个数学上透明的三维盒约束Gauss-Newton备选。两者都优化同一规范Q128目标，不改变统计权重、矩或参数盒。不得在每张评价图上根据真值选择哪个算法。通过技术测试和无真值的数值质量指标先冻结一个通用规则，再运行历史主验证。

方法定义：

- OLD：原冻结0.7.1数值输出，只读基线。  
- R-TRF：原公共搜索，预留最终精修，若KKT未满足则从Q128最优候选继续TRF；关闭ftol/xtol（如果运行SciPy支持None），保留明确gtol与有限nfev；内部gtol并非最终接受依据。若停滞/边界仍未满足，保留原点或更低Q合法点并报告。可用原始或明确固定等价缩放。  
- R-HYBRID：同一搜索及审计后，使用以下三维盒GN/LM信赖域校正；失败时用投影下降回溯作为保底。若主TRF已通过，不额外运行。可作为统一R-TRF之后的确定性补充而非统计新候选。  
- REF：独立高预算数值参考，仅预定小样本，不能作为部署输出。采用另一个通用求解路线（例如固定目标的全维L-BFGS-B/受约束信赖域、多初值+面比较），同一Q128、W、盒；必要时更高阶审计单列。即使REF更低Q且KKT通过，也不声称全球最优。

R1后基于人工已知解、边界、确定性总体矩测试及不使用真值损失的技术压力点冻结R-TRF或R-HYBRID主规则。不能用R2历史b MAE选择算法。如果R2失败，应记录并新版本重新冻结，R2后续比较标注开发迭代，必须保持R5未使用。

### 7.2 盒约束线性化的稳定求解

在x处，r(x+d)≈r−J\_s d，白化残差 z=Rr，B=RJ\_s。定义公共数值尺度P≻0，d=P h。采用矩形信赖域： ${}$ \\mathcal D\_\\Delta={d:l-x\\le d\\le u-x,\\ \|P^{-1}d\|*\\infty\\le\\Delta}. ${}$ 固定坐标d\_j=0。局部子问题： ${}$ \\boxed{\\min*{d\\in\\mathcal D\_\\Delta}\|z-Bd\|^2+\\lambda\|P^{-1}d\|^2,\\quad \\lambda\\ge0.}\\tag{17} ${}$ 这里的λ为数值路径的阻尼，不是更改原统计模型或目标的参数正则；最终评价仍为未加λ的Q\_W。

通过增广最小二乘： ${}$ \\tilde B=\\begin{bmatrix}BP\\\\sqrt\\lambda I\\end{bmatrix}, \\qquad \\tilde z=\\begin{bmatrix}z\\0\\end{bmatrix}, \\qquad \\min\_h\|\\tilde z-\\tilde B h\|^2. ${}$ h盒由原参数盒及信赖域交集给出。禁止直接构造并求逆(B^TB)，因条件数平方放大。对内部无约束，若BP=U diag(s\_i)V^T， ${}$ h\_\\lambda=V\\operatorname{diag}(s\_i/(s\_i^2+\\lambda))U^Tz ${}$ (λ=0时只对确定非零奇异值取倒数)。有边界时不能简单clip该无约束解；需要完整联合盒约束子问题。

维数仅3，可使用稳定 QR/SVD/可靠有界线性最小二乘，或独立枚举每个非固定变量的lower/free/upper三种状态，至多27个面：

1. 固定面变量，移项形成自由变量增广LS。  
2. 求自由变量最小二乘；检查其处在该面相对盒内。  
3. 检查增广二次目标的完整KKT（自由=0、上下符号），保留所有合法候选。  
4. 选二次目标最小者。λ\>0且P可逆时严格凸，精确算术中KKT充分且解唯一；λ=0秩亏时不能仅因一个伪逆解越界而断言该面不可行，需用可靠bounded LS/正阻尼回退。有限数值容忍必须验证子问题质量。  
5. S2原线性QP诊断可作为独立小维参考；若其使用法方程或特定rank条件，不默认它对极端病态主路径稳定。

### 7.3 预测下降与真实下降

采用未加阻尼的GN模型作为规范预测： ${}$ \\operatorname{pred}=Q(x)-\|z-Bd\|^2 \=2z^TBd-\|Bd\|^2. ${}$ 因为d=0可行，若(17)精确最小化， ${}$ \|z-Bd\|^2+\\lambda\|P^{-1}d\|^2\\le Q(x), ${}$ 于是 pred\>=lambda\|\|P^-1d\|\|²\>=0。若d≠0且λ\>0，则正下降。若数值子问题违反该不等式超过舍入容忍，记录subproblem\_failure，重新稳定求解或后备投影方向。

同一Q128计算 ${}$ \\operatorname{ared}=Q(x)-Q(x+d),\\qquad \\rho=\\operatorname{ared}/\\operatorname{pred}. ${}$ 建议冻结的初始策略（R1可在不看真实风险条件下调整）：

- 初始Delta=.25（在固定P尺度），上限2、下限1e-8；λ初始0，若秩不稳/子问题失败则λ=1e-8 max(1,\|\|BP\|\|²)，按因子10增大；成功且模型一致可按因子缩小，保留全轨迹。  
- pred\>数值误差底限、ared\>=0且rho\>=.1才接受；rho\<.1缩小Delta×.25；rho\>.75且触及信赖边界时扩大×2（不超上限）。其他情况保持。  
- 若pred太小、差值消减或连续2次拒绝，尝试规范梯度投影回溯（式7），在实际规范目标上检查Armijo。每次候选试算计入总体预算。没有可信下降且KKT失败则标记stagnation，不将其包装成成功。  
- 每次接受后重算完整规范梯度、KKT、边界。失败不能选择性排除。  
- 只接受可行、有限、同目标未恶化（数值舍入容忍明确）的步；保留最小Q合法点及其质量。若目标差在浮点解析极限内而参数变化/KKT改善不确定，记录numerical\_floor。不得以真实b是否更准决定接受。

这些策略受到标准信赖域/约束最小二乘理论启发，但未证明此有限预算实现满足全局收敛定理的所有条件。这里不宣称全局收敛、超线性收敛或必然降低统计误差。

### 7.4 投影后备与二阶检查

设d=Pi(x−t∇Q(x))−x，使用Q(x+d)\<=Q(x)+sigma∇Q(x)^T d（例如sigma=1e-4）接受。t初始由公开固定尺度或1/max(1,2\|\|B\|\|²)给出，回溯×.5，最多6次且受剩余预算限制。若d=0但KKT未满足，应检查浮点精度/尺度，不能直接成功。

对最终候选报告一阶状态和局部二阶诊断分开。若有明确负曲率的可行关键方向，作为可能鞍点/非最小点警报，允许按冻结规则进行通用候选搜索（无真值）。有限的方向检查、Hessian差分和多初值不能证明全局最优；global\_certified始终false。

## 8\. 新求解流程、候选管理与预算

### 8.1 现有实现的具体缺口

stage4\_s2\_solver.py 原逻辑：

- PopulationBudget保留64/300调用与6/30秒供audit；search cap236，search deadline24秒。  
- quota(jobs)=min(max\_nfev,max(2,remaining//jobs))，最多6个公共/观测导出初值、3面、6个固定b剖面。初始约15次nfev，可能过度分散。  
- Q128重新评估近优候选，仅矩差/梯度差/重要排序反转触发精修；绝对KKT失败不是触发条件。  
- 最终候选在tie\_tolerance=1e-10内按公开中心距离选，可能是尚未充分精修点；包装审计来源需继承原停止记录。  
- 诊断只用未白化J\_s的奇异值作弱识别主标记。  
- 原所有这些字段需保留；新版本增加诊断与精修，不改写历史。

### 8.2 分阶段预算（建议冻结初始方案）

全预算 T=30s,C=300：

| 阶段 | 调用上限 | 时间目标上限 | 作用 |
| :---- | ----: | ----: | ----- |
| 粗搜索+公共起点+必要面/剖面 | 165 | 15s | 保持候选覆盖 |
| Q128近候选复评 | 45 | 5s | 统一目标与排序 |
| 最终联合精修 | 75 | 8s | KKT/积分/排序触发 |
| 最终复核与记录 | 15 | 2s | KKT/候选/状态 |
| 合计300和30秒。各阶段上限在R1依据技术成本统一冻结，可调整为等价固定比例，但不得按图真值或效果调。搜索阶段提前结束时，未用的调用/时间可按预定规则转入最终精修；不得侵犯最终复核预留。每次完整population evaluation含fun/J共享精确浮点cache；记录缓存命中、实际Q、独立标量根次数与资源。被deadline打断的评估也应有记录，不将未完成调用隐藏。墙钟检查为合作式，单次昂贵积分可能越界，必须报告实际超时；若需要硬截止应另实现进程级机制，不把合作式deadline宣传为硬实时。 |  |  |  |

缩短预算用相同预先冻结比例及固定取整：

- pilot 12s/120次；  
- refit 15s/180次。 预留最终审计的最小额度，预算不足则明确不认证。不能把完整30s/300的结果冒充实际两步可用。两步总预算的跨阶段转移仍遵守旧S2协议；S2r允许的只是在单个数值阶段内部调整，不能用校准缓存节省的时间给某图加码。公共网格预构建、冷启动、统计提取、进程RSS等另计。

### 8.3 候选选择与最终精修的确定规则

1. 观测数据和公共网格导出最多6个去重初值（继承原公开初值与顺序，任何新排序规则预冻结）；搜索所有预算允许的主分支及必要边界。精确均值/A可行域只用于EXT3精确根候选，不限制完整GMM。  
2. 在Q64筛出原定义的近优候选及必须复评的最优/边界代表；保留所有粗搜索状态。  
3. Q128复评候选，记录来源的原优化终止状态、规范Q、梯度、KKT、候选差及共同阶数排序。若预算导致候选未复评，明确审计不完整。  
4. 绝对KKT未通过、原求积/排序触发、明确边界释放检查任一成立，则在剩余预算内启动最终联合精修。优先当前最低Q候选；若数值等价但参数分离，按冻结规则再精修最多1个其他代表。对于Oracle固定背景约束，始终保持真正固定坐标。  
5. 只有规范目标不恶化的可行点进入最终池。先确定共同Q128最小目标及tie集；tie\_tolerance仍用原值1e-10。对于近等价且KKT都满足的候选，保留原公开中心tie-break；若tie集存在未满足KKT者，先执行有限联合精修，不能仅删除未满足者制造成功。最终选择仍按统一公开目标/tie规则；若选中点KKT失败则报告失败；另报告是否存在同等Q的已通过候选。任何改变tie规则需要预注册与单列机制对照。  
6. 最终对选中点重新核算规范KKT、求积、合法性、资源及真实候选状态。保留合法近似解与认证状态分别；合法输出不等于数值成功。若没有合法Q128点，沿用原状态/回退政策，不把Q64点无审计地升级。  
7. 保存所有轨迹、停止理由、精修前后目标/参数/梯度及失败。不得以真实风险为反馈。

### 8.4 伪代码

```
solve_s2r_fixed_objective(G_or_X, moment_set, W, public_config, budget):
    # W固定，不接收目标真值
    candidates = public_search_and_faces(..., allocated_search)
    audited = reevaluate_at_Q128(candidates, frozen_W, audit_budget)
    best = canonical_select(audited)
    if best is absent:
        return explicit_failure_and_saved_candidates
    reason = original_quadrature_or_rank_trigger OR canonical_KKT_fail(best)
    if reason and budget.available_for_polish():
        polished = generic_constrained_polish(best, frozen_W, Q128, remaining)
        audited.extend(polished.legal_accepted_candidates)
    # 真实固定坐标才屏蔽；临时面仍检查全自由变量
    selected = canonical_select(audited)
    return final_audit(selected, all_candidates, all_resources, provenance)


generic_constrained_polish(x, W, Q128, budget):
    while budget.remaining() and not canonical_KKT_ok(x):
        d = bounded_augmented_GN_LS(x, W, trust_box, damping)
        pred = model_reduction_without_damping(d)
        y = x + d
        if reliable_pred_and_actual_decrease(y):
            x = y
        else:
            shrink_or_projected_backtracking()
        record_every_trial()
    return best_legal_point_and_quality
```

具体TRF主修复可复用可信SciPy实现；独立GN/投影路线用于机制比较或确定性后备。不要一次性实现多个复杂求解器然后按历史b风险选择。

## 9\. 理论六：数值修复与统计风险的可量化关系

### 9.1 同图同目标修复位移

对每张图保存旧b\_o、新b\_r、同目标参考b\_ref、生成真b0（仅EVAL）。定义Δb=b\_r−b\_o、旧误差e\_o=b\_o−b0、新误差e\_r=e\_o+Δb。则 ${}$ \\big\|\|e\_r\|-\|e\_o\|\\big\|\\le\|\\Delta b\|, ${}$ ${}$ e\_r^2-e\_o^2=2e\_o\\Delta b+(\\Delta b)^2.\\tag{18} ${}$ 对同一完整样本平均： ${}$ \|\\mathrm{MAE}\_r-\\mathrm{MAE}\_o\|\\le\\overline{\|\\Delta b\|}, ${}$ ${}$ \|\\mathrm{MSE}\_r-\\mathrm{MSE}\_o\| \\le2\\sqrt{\\mathrm{MSE}\_o\\ \\overline{(\\Delta b)^2}}+\\overline{(\\Delta b)^2}.\\tag{19} ${}$ 这些是无需统计独立性或局部凸性的有限样本确定性不等式。若新旧均在b∈\[0,B\]且生成真b0也在该盒，则还有 \|e\_r²−e\_o²\|\<=2B\|Δb\|。建议程序独立复核这些恒等式，防止配对ID错位。背景a,c,v,tau也保存位移与风险，a由统一高阶总体公式计算。

注意：旧/新对不同W或不同矩集合的结果仍可算风险差，但不能将其解释成同目标数值修复。若缺失输出，用完整计划分母和公共损失范围敏感性，不直接在共同成功子集使用式19宣称总体改善。

### 9.2 数值目标下降不保证统计误差下降

优化器最小化Q\_W，而非\|b−b0\|，故 ${}$ Q\_W(\\theta\_r)\\le Q\_W(\\theta\_o)\\ \\not\\Rightarrow  
\|b\_r-b\_0\|\\le\|b\_o-b\_0\|. ${}$ 这恰是本轮关键判断。应分别报告：

- 数值成功：规范KKT、同目标Q、积分一致性、预算、参考差、候选状态；  
- 统计信号：b MAE/MSE、bias、背景误差、null输出分布；  
- 数值敏感性：Δb/Δtheta、梯度降低与预测校正、式18–19的风险上界。 若数值质量提高但真实误差变差，要解释为更准确优化了未必有限样本最优的估计目标，不能回退到旧较准结果只为了提高研究指标。

### 9.3 相对于旧统计优势的保护性门槛

主要比较新O5 vs 新B1，并同时报告历史B0；不能只对旧B1比较而使基线修复不足。对同一方法另比较旧输出 vs 修复输出。建议：

- 新O5在两个强阳性历史主场景仍达到原S2c筛查（至少一处MAE下降\>=10%且配对描述性95%差区间上端\<0；另一处比值\>1.10需解释）。  
- 研究保护阈值：每主场景修复后O5相对旧O5的MAE增加\>.03或\>10%视为实质警报；MSE增加\>10%或明显尾部变化同样报告。阈值是开发决策非数学定理。若KKT通过而风险变差，不自动否定求解器技术修复，但暂停复杂统计路线并解释。  
- 报告Δb的median,p90,p99,max、绝对均值、RMS；建议median\<=1e-3且p90\<=.01为“小数值位移”经验分类，不作为选择算法或删除图条件。  
- 不把历史配对CI说成独立确认；新R5使用独立图但Oracle权重固定，仍非S2e。

## 10\. R0：只读证据复算与根因诊断（不新增模拟/拟合）

冻结基线commit与源hash，恢复原S2归档（使用仓库restore工具），验证旧manifest、图G/H哈希、原X/W/尺度、旧输出、候选来源、CAL/EVAL种子隔离。若归档不能读取，明确缺失；不能从报告表格伪造逐图记录。

覆盖360张历史图的全部主拟合，重点O5/O4：

- 按原输入和共同Q128重新计算规范Q、梯度、映射；先使用保存矩/J/W独立线性代数复算，不需重新优化。  
- 记录真实选中候选的Q64起点/停止原因，Q128审计包装信息，原optimizer.status/success/nfev、ftol/xtol、资源余量。  
- 白化W、J、B、自由子空间谱及(12–13)的可用GN Schur诊断。检查norm梯度和尺度、near boundary距、实际活动坐标。  
- 按场景与方法统计失败比例、梯度超阈倍数、KKT与谱/边界/停止原因的关联；不以相关性证明因果。  
- 对预定每场景前3图、另各主条件按rep固定的前5图（可重叠，去重），独立计算选中点高阶/差分Hessian、误差传播(14–16)；Q256若资源不足保留not\_run。也可按数值失败类型预先规则取压力点（不按真实误差），单列非随机样本。此部分为有限新数值评价，不是拟合/模拟。  
- 输出 cause\_matrix.csv：scenario/graph\_hash/method, old Q/KKT, source status, W/B/J spectrum, distance\_to\_bounds, curvature/quad/cancellation, available\_budget, cause tags。  
- 输出原S2报告中的MAE、MSE、null分布、S2b必要条件分布复算。若与历史报告不一致，先定位单位/样本/哈希，不启动修复。

R0结论仅确认记录与机制假设，不用此阶段的真值损失选择优化器。

## 11\. R1：数学与软件验证（无新增性能样本）

### 11.1 必须通过的独立测试

A. 代数：随机SPD W、已知J/r验证式1–3，因子方向、Q/2、梯度变换；用独立差分验证规范目标梯度；高条件W验证舍入诊断。纯标量缩放后的真最优点不变、规范KKT不变。负例：非正定W拒绝、非对角D欧氏clip拒绝、固定坐标与临时面区分。 B. 几何：盒内点、上下边、同时v=b=0、c上/下界、b上界、Oracle固定c/v、近边界未吸附；KKT映射与独立变分不等式/逐坐标符号一致。 C. 二次/LS：构造已知解析最优的满秩线性残差，含不同尺度、非对角W、无约束解越界的联合盒问题；用独立高精度穷举面/可靠bounded LS验证式17解与KKT。明确测试无约束clip错误的例子；λ=0秩亏、多解时保持警告，不伪造唯一性。 D. 非线性：已知局部解的小型残差函数、非零拟合残差、高曲率/弱方向、可能多极值、真实鞍点、边界；用独立目标差与梯度复算。构造ftol/xtol停止但规范KKT失败的确定性例子，验证新流程一定尝试精修或明确budget/stagnation。 E. 接受规则：正pred、负ared、rho异常、浮点零下降、试步越界、非有限输出、梯度异常、callback/timeout、预算不足、缓存重复。对同一Q验证接受步不增加目标（舍入容忍另记），保留失败轨迹。 F. 求积：人工population callback在Q64与Q128返回预设矩/梯度差和排序变化；分别测试绝对KKT单独触发、原求积单独触发、二者均触发及均不触发。用实际总体矩测试n100/300, a2/5/9,v0/.25/2.25/6.25,b0/.1/1/4的事前选定角点和主锚点。保留原321个验证，任何真值可达性差异记录。 G. 误差界：人工强凸二次模型已知gamma,L，验证式9–11的内部/盒边界情况；人工近奇异/非凸模型返回not\_certified；不要将GN曲率当真实gamma。式12–13对显式二次块和有限差分剖面验证。 H. 数值误差：人工扰动r,J验证式14–16；式18–19对随机配对输出、边界及缺失敏感性验证。故意置换graph\_hash必须拒绝配对。 I. 候选：同目标近tie、多根、未通过候选、Q128包装继承来源、仅临时固定面KKT成功但全问题失败；不得按true b或risk筛选。保留global\_certified=false。 J. 预算：30/300、12/120、15/180及极小预算，模拟冷缓存、慢单次调用、失败/timeout、时间超限、Q128审计保留、统计提取和公共网格成本。总数去重规则可复算。 K. 信息隔离：同一G配不同H/U/N3/真实参数元数据，实际graph-only完整固定计划输出一致（除资源时间等非确定元数据）；拒绝真值参数；不依赖场景label选求解器/停止；Oracle权重入口明确标注，不可冒充graph-only。 L. 归档与回归：旧760项全量回归（若版本新增测试如实报告数量），旧321项数学验证、S2b四主锚点可达性；新测试通过并记录警告。依赖/环境错误与数学失败区分。

建议验证容忍：独立线性代数混合误差1e-10（极端尺度按归一化误差）、梯度混合误差1e-6、规范KKT1e-6保持；不可用同一实现互证代替独立参考。R1技术配置冻结后不得根据R2历史风险修改。记录SciPy/NumPy/BLAS版本、随机seed、机器与线程。

### 11.2 小型技术比较（不作为统计样本）

使用人工固定目标和无随机噪声的总体矩输入；建议从原312点中预选四主锚点及每n四个均匀/高v/b角点、四个离网格点，共最多20参数点。对RE3、EXT3、EXT5及存在冻结Oracle W的指定主点验证R-TRF/R-HYBRID。总体矩输入为公开技术点，不能当实际估计器真值起点；运行前确定所有点。可用人工构造SPD W作为数值压力（不宣称人口协方差）。 技术比较只根据合法输出、规范目标、KKT、参考差、资源选择固定主路径。输出预注册amendment、冻结源hash/配置、通过与未验证项。 Gate R1：核心数学、独立梯度、KKT触发、可行性、真值隔离和回归全部通过；任何实质代数/权限错误停止。资源压力失败不能隐藏；如决定不支持某场景需事前限定适用范围。

## 12\. R2：60张历史主图的修复与机制实验

### 12.1 主矩阵与配对

使用原S2c强异质阳性 n100/n300各30张（a=5,tau=1.5,b=1）。同图同冻结W、公共参数盒、同预算。旧所有输出只读。统一新求解器重跑 B1、N1、B3、O5、RE4-I、O4；B0沿用旧结果。60×6=360次新主拟合；每场景前5图为技术smoke前缀，之后按固定数量完成，不因效果扩张。所有失败保留。

对O5/O4另做精修机制诊断，按每场景前5图（共10图）预定：

- R-TRF alone与冻结主路径比较（若主即R-TRF则替代对照为GN/投影路线），同W同Q、同完整预算。不得用每图风险选择主输出。  
- 旧候选作为起点的“只精修”诊断：从存档旧Q128点出发使用最多剩余原预算或统一固定子预算，两种口径分开。不是新部署起点；用于判断旧点距驻点的实际差。  
- REF高预算参考：同Q128,W,盒，最多120s/1000次完整调用；使用独立公开多起点/面算法，不传入真实初始化；记录无全局认证。每个n前5图、O5/O4共20次参考拟合。额外资源与主流程分开。  
- 可选预先指定Q256同点审计，不用其结果事后调整主Q。若高阶显示梯度分类不稳，暂停并提出新积分验证计划。 不运行完整FGMM或bank。

### 12.2 评价

主要数值终点：每方法计划分母上的联合质量通过=合法Q128输出、规范KKT\<=1e-6、审计完整、无严重积分冲突、预算合规。另单列合法、KKT、审计、预算、回退，避免复合指标掩盖原因。报告KKT通过/失败的配对转移，旧失败→新通过、旧通过→新失败；失败数值类别和所有分母。 目标变化：Q128\_new−Q128\_old（同目标），Δb/Δc/Δv/Δa，实际轨迹、预测下降、候选排序变化、参考差；保持式18–19。 统计终点：B1、N1、B3、O5等 b MAE/MSE、bias及配对95%描述性区间，整图bootstrap2000；对新旧方法共同重抽同一图索引，记录conditional on frozen CAL/source。另报告a,c,v,tau。所有合法近似输出含KKT失败计入风险；缺失用公开参数盒最优/最坏损失敏感性。

Gate R2（建议冻结）：

- O5主60张至少57/60联合质量通过（95%），每n至少27/30（90%）；O4作为通用性机制对照，至少54/60、每n至少27/30；若O4失败，先解释通用求解缺陷，不能称全目标修复。  
- B1/N1/B3不出现实质数值退步，建议各至少57/60联合质量通过。每个方法报告相对旧KKT/审计变化。  
- 同一目标无系统性Q恶化；少量舍入或tie变化须解释。目标Q恶化\>max(1e-10,1e-8\*max(1,\|Q\_old\|))为警报（阈值只用于诊断，不改变原tie），记录参考差和真实候选。  
- 同时检查第9.3节统计保护阈值。若数值通过但统计优势消失，属于统计目标问题，不进入原FGMM大规模开发。  
- 若未达数值门槛，停止R3–R5，不通过重复提高预算或降低KKT容忍强行批准。允许形成新版本有限开发计划，保留R2失败。

## 13\. R3：完整12场景历史复核

仅R2技术门槛通过且没有未解释的统计严重退步后执行。复用已完成60主图结果，不重复计数；其余10场景×30图=300图×6方法=1800次新增主拟合，最终360图×6=2160次新主拟合。B0旧结果保持。 统一n100/300,tau0/.5/1.5,b0/1,a5。全部180原N3=0图保留；不按KKT或真实潜态过滤。每场景统计原Q128审计、KKT、预算、目标、位移、b/a/v/c/tau风险及同图配对差。特别注意均匀null经验矩不可行和v=0、b=0的联合边界；不把合法边界驻点误判失败。 对其余场景可在前2图做独立高预算参考（O5各场景2图，最多20次；仅技术诊断）；不为降低真实损失追加真值起点。

Gate R3：

- O5 360图联合质量至少342/360，每场景至少27/30；O4同样目标，若不足则保留限制并暂停通用数值可靠性声明。  
- B1/N1/B3不得产生系统性新警告，建议各\>=95%整体、\>=90%各场景。  
- 强异质null报告平均b、P(b\>.1)、近零/精确零、bias、MSE和分位数；相对旧修复风险或B1，MAE增加\>.05或超阈概率增加\>5个百分点为警报；不是检测Type I error。  
- 均匀/弱异质场景MAE比\>1.2或背景a MAE增加\>.3为警报；基线接近0时优先绝对差。不能声称普适优势。  
- 若某组没有达到门槛，区分边界、积分、预算和真实弱识别，不自动为达到全域阈值调整统计目标。报告不确定性和具体限制。  
- 所有门槛为开发技术决策，不是理论保证；本阶段历史重复不用于独立统计确认。

## 14\. R4：实际FGMM阶段预算与计算资源压力

目标：检验修复在未来真实两步估计的数值预算内是否可运行。仍不建bank、不运行完整S2d。 固定样本：12历史场景每个前5图，共60图。对同一EXT5-I目标执行pilot预算12s/120次，对同一EXT5 Oracle固定W执行refit预算15s/180次。refit起点使用该实际短预算pilot（仅观测X）并保留公开候选规则；Oracle权重只作为固定目标，明确不是graph-only FGMM。两阶段共120次主诊断。若pilot无合法输出，保留失败/预定回退，不用真值替代起点。 比较原完整预算的同目标输出（R2/R3可复用）和短预算输出。报告阶段KKT、复评、合法性、实际超时、总体矩次数、缓存、候选覆盖、统计位移及误差。可在相同样本的RE3/EXT3报告完整预算资源作为简单方法参考。 另做冷启动/热缓存/公共网格摊销技术试验（固定3张图/规模，重复3次仅资源重复，非新增统计单位）。确保记录时间/调用/进程RSS范围。真实未来校准3秒是否足够是S2d独立问题，R4不能证明。 建议Gate R4：短预算pilot和Oracle refit各\>=95%整体联合质量（57/60）、每场景至少4/5（小样本粗门槛），报告宽不确定性。若达不到，不能宣称当前30秒两步pipeline可部署。可考虑减少不必要多初值、共享已计算矩、提高选定矩计算效率；不得事后扩大预算冒充通过。另需实测直接R64校准、实际pilot协方差失配才可批准S2d。

## 15\. R5：小规模独立 Oracle 数值验证（非S2e）

仅R1–R4满足预定条件后执行一次。冻结主求解器、预算、方法、参考W、配置、源hash及生成seed角色；不得在R5观察结果后更换算法并仍称独立。新GEN-IID同法则： n∈{100,300},a=5,tau∈{0,.5,1.5},b∈{0,1},每条件10张=120张新图。固定完整数量，按先主强阳性再其余的公开排序，实际顺序偏差记录。R5不依照历史风险选择样本。 运行 B1,N1,B3,O5，必要时RE4-I/O4作为通用机制对照（建议全部6方法，720主拟合）。B0原算法可选同图运行作为额外历史实现对照；必须预注册是否执行，不影响主分母。O5/O4沿用相同生成参数对应的原独立CAL R500冻结W，因此评价对新G独立、但条件于既有CAL；不新建协方差bank，不称真实Σ。新图不提供真实参数起点，所有图包括实现N3=0的阳性图。 随机建议master=20261203093，namespace 'stage4\_s2r\_fresh\_oracle\_eval'，scenario stable hash,rep。检查与所有原CAL/EVAL/DEV角色的seed冲突和内容哈希重复；冲突按冻结规则重新派生或停止，不隐式改seed。保存原始G/H/X、生成参数、seed/hash、方法全状态。 主要终点是数值质量，O5联合通过\>=114/120，每场景\>=9/10；其他方法相同目标或明确机制限制。统计风险为支持性：强阳性新O5、N1、B3 vs新B1的MAE/MSE、描述性整图配对95%区间、null估计诊断和背景误差。10图/场景不足以稳健确认风险优势，不因区间宽就追加样本或宣称失败；也不能把偶然正结果当独立S2e。若新图KKT质量明显差，说明修复不具可迁移数值可靠性，应保留失败。 R5结束提交单独准入报告：仅建议是否开展S2d；不自动生成DEV、bank或EVAL2。若R5无法完成，必须标明未执行/预算原因，不能用R2/R3历史重跑替代。

## 16\. S2d 准备工作：必须修复的工程缺口（只实现和测试，暂不大规模执行）

当前 stage4\_s2\_estimators.py 的 fit\_ext5:

- pilot40%时间/调用；refit50%时间、60%调用；余10%时间校准观测；  
- pipeline\_stage\_wall\_cap\_exceeded 未填充，但DEV读取缺失值默认False。  
- cold public\_start\_grid在单次求解budget前构建，必须区分单次冷调用与预热研究成本。  
- D2 independent direct R64对照、D6再次刷新、D7 R32/64/128和网格敏感性未实现/运行；bank构建可能全网格而非按需。

必须新增真实可复算资源字段： pilot\_wall\_seconds, pilot\_time\_limit, pilot\_calls, pilot\_call\_limit calibration\_original\_wall, calibration\_current\_lookup\_wall, calibration\_limit refit\_wall\_seconds, refit\_time\_limit, refit\_calls, refit\_call\_limit distinct\_executed\_stage\_calls, pipeline\_wall, pipeline\_limit stage\_wall\_cap\_exceeded\_measured, stage\_wall\_overage\_seconds measurement\_scope, unexecuted\_stage\_status, cache\_hit, grid\_build\_wall/calls

aggregate必须来自实际子阶段记录；缺失为unknown，不是false。缓存原生成耗时与当前lookup耗时分开，不重复计入；完整pipeline wall包括实际当前计算/IO/观测/网格。合作式deadline越界保留严格\>0及报告容忍（例如0.1s），不得改成硬实时成功。FALLBACK输出仍单列原估计质量；不能用KKT失败触发真值选择或默默把所有结果回退到RE3。 D2/D6/D7按原协议实现独立比较的接口、seed隔离、资源记录和轻量mock/fixture测试。D6第二次刷新是新固定W目标，不跨W比较目标下降。D7敏感性只能在DEV预定子集执行，不事后择R或插值范围。可将完整实现留待获准S2d前，但必须在准入审查中列清，不把mock测试当真实性能。 实际graph-only权重仍与同G pilot误差相关；独立模拟seed不消除自适应偏差。S2r不能解决或证明H3，S2d原D1–D7仍须验证。 若复杂N2未能通过技术/资源门槛，建议另行设计简单路线：N1与B3以原B1为公平对照，统一新独立数据、参数目标与门槛；不可事后在同一确认样本上将原N2主终点替换成N1/B3。

## 17\. 统计评价、完整分母及预注册要求

### 17.1 共同方法

整图是独立模拟统计单位，同一图各方法配对。历史图重跑不是新图。bootstrap次数不是独立样本数，冻结CAL共享不确定性不在条件CI内。保留真实N3=0但生成b\>0图；实现强度3N3/n和生成b误差分开。对R2/R3历史研究使用描述性95%整图配对bootstrap2000（可重用原保存索引，若新索引事前冻结）；R5独立小样本仍描述性，正式S2e的97.5%和多重比较规则不在此执行。 所有方法记录planned/defined/failed/not\_run/legal/KKT/audit/budget/fallback，完整pipeline包含回退。缺失输出在公开b∈\[0,B\]下：绝对损失范围\[0,max(\|b0\|,\|B−b0\|)\]，平方损失对应平方；计算方法差的最好/最坏端点，不只报共同成功子集。旧B0不同schema记NA。 建议保存风险分布而非单平均：mean/median/p90/p99/max,bias,MAE,MSE,RMSE、绝对差及比值；近零\<=1e-8、精确0、b\>.1、活跃边界、背景a/c/v/tau。 对于资源：wall、CPU、评估次数、Q阶数、缓存、public-grid成本、candidate次数、GN子问题次数、失败；原本无进程树权限时明确当前进程RSS，不夸大。

### 17.2 研究判定树

- R1失败：数学/实现问题，暂停；不生成新图。  
- R2数值失败：定位求解器、尺度、积分、边界/弱识别；不进入全场景扩张。  
- R2数值通过但统计信号消失：修复揭示旧近似规则的风险与目标风险不同；不得回退只为更好MAE，重新研究统计目标。  
- R3失败：定位非主场景与通用性；不能宣布全域可靠。  
- R4失败：复杂两步预算不可用，保留简单方法或重新预注册工程预算；不自动扩大实验。  
- R5失败：新图机制不稳定；不能把历史重复成功当确认。  
- R1–R5支持：仅准入建议，提交S2d开发诊断计划、独立bank资源估计和未完成项；需另行批准。  
- 即使S2d/E成功，也未完成逐边rho与超边后验恢复。后续S5必须单独验证，不能跳跃结论。

## 18\. 建议代码结构与接口

保留原S2求解器作为可调用或可恢复基线。优先最小化修改既有数值模块；如新增路径，建议： src/ihr/stage4\_s2r\_math.py src/ihr/stage4\_s2r\_polish.py src/ihr/stage4\_s2r\_solver.py src/ihr/stage4\_s2r\_diagnostics.py src/ihr/stage4\_s2r\_experiments.py tests/test\_stage4\_s2r\_math.py tests/test\_stage4\_s2r\_polish.py tests/test\_stage4\_s2r\_solver.py tests/test\_stage4\_s2r\_budget.py tests/test\_stage4\_s2r\_isolation.py configs/stage4/s2r\_r0\_audit.yaml configs/stage4/s2r\_r1\_validation.yaml configs/stage4/s2r\_r2\_primary.yaml configs/stage4/s2r\_r3\_full\_history.yaml configs/stage4/s2r\_r4\_budget.yaml configs/stage4/s2r\_r5\_fresh\_oracle.yaml reports/stage4/s2r/preregistration.md reports/stage4/s2r/theory\_audit.md reports/stage4/s2r/development\_report.md reports/stage4/s2r/gate\_decision.json

接口（伪代码）： canonical\_objective\_gradient(x\_s, g\_s, J\_s, W) whiten\_fixed\_weight(W, optional\_frozen\_covariance) canonical\_box\_kkt(theta, grad, bounds, genuinely\_fixed, canonical\_config) whitened\_geometry(J\_s, W, active\_set, optional\_Hessian) solve\_box\_damped\_ls(z, B, theta, bounds, scale, radius, damping) projected\_backtracking(theta, canonical\_gradient, objective\_callback, budget) polish\_fixed\_Q128(theta, observed, W, public\_config, shared\_budget) final\_candidate\_audit(candidates, canonical\_config, shared\_budget) solve\_s2r\_fixed\_weight(observed, moment\_set, W, public\_config, start\_grid, budget) diagnose\_saved\_fit(old\_record, frozen\_population, frozen\_weight) compare\_same\_graph\_fixed\_target(old, new, ref, eval\_labels\_separate) fit\_ext3\_s2r(G, public\_config) fit\_ext5\_s2r(G, public\_config, frozen\_bank) run\_s2r\_stage(config, prior\_gate\_manifest)

主solver只接收公开输入和冻结W，Oracle/EVAL接口分离。不得通过文件名、路径、seed角色或scenario标签泄漏真实条件。生成器、模拟和评价脚本单独。禁止在同一S2归档路径覆盖结果；新run ID绑定源/config/seed/权重哈希。旧manifest与研究源保持原字节；记录新旧差异、失败版本及修改原因。

## 19\. 输出文件与图表（禁止伪造未执行阶段）

- source\_freeze.json、preregistration.md：版本、Git commit、所有源码/配置SHA256、环境、数值阈值、预算、随机命名空间、授权阶段。  
- r0\_cause\_matrix.csv：图/方法、旧候选来源、停止原因、资源余量、KKT、谱/曲率、误差传播、原因标签。  
- mathematical\_checks.json/csv：测试名称、独立参考、容忍、误差、通过、失败、未验证及日志；全量回归原始输出。  
- candidate\_rows.json.gz：所有起点、面、Q64/Q128/额外诊断阶数、Q、J/r/W或hash、固定/临时约束、KKT、来源、排序与tie。  
- polish\_trace.json.gz：迭代、theta、W hash、order、radius、lambda、pred、ared、rho、step、subproblem KKT/rank、accept/reject、norm、calls、wall、stop\_reason。  
- fit\_rows.csv：graph\_hash,method,stage,information\_regime,source/config/weight\_hash,old/new theta,b/a/c/v/tau,legal,Q,KKT,quad,resources,active/fallback/status。  
- numerical\_delta.csv：同目标 old/new/ref Q差、参数位移、KKT转移、风险差（truth仅EVAL）、式18–19核对。  
- paired\_risk.csv：全部计划分母、定义/失败、bias/MAE/MSE/RMSE、CI、缺失敏感性、null/边界、背景误差。  
- budget\_rows.csv：完整与短预算配对、冷/热、pilot/refit资源、未完成状态；模拟/观察/网格成本范围明确。  
- gate\_decision.json：逐门槛的实际数值、supported/failed/uncertain/not\_run、原因、未授权阶段、是否建议S2d；不只输出布尔。  
- artifact\_manifest.json：所有输出文件SHA256、旧文件保留核对、原图/CAL和研究源引用；失败原始输出同样归档。

图表建议： F1 KKT超阈倍数与内部停止原因（分方法/n/场景）； F2 白化谱、自由方向曲率、积分/点积误差与KKT（相关不是因果）； F3 精修轨迹：同目标Q、映射、信赖域和实际位移； F4 旧→新质量转移及参考差； F5 Δb与旧误差/新误差差、MAE/MSE位移界； F6 完整历史12场景数值质量与风险，强异质、均匀及弱异质全部保留； F7 短预算与完整预算、调用/墙钟/审计状态； F8 独立Oracle验证分母和质量、支持性风险； F9 null/边界和背景风险。 图由实际闭合结果生成，明确旧历史、历史修复、新Oracle、人工测试，不生成没有数据的F4/FGMM性能图。不把条件CI或近最优跨度称为全局置信区间。

## 20\. 执行顺序、工作安排及最终交付

工作包1：R0恢复原证据、固定源与配置；只读复算、原因分类。交付R0审计。 工作包2：R1理论实现、独立测试、回归和有限技术压力；冻结一个通用数值算法，交付理论核查与预注册。 工作包3：R2原60主图完整配对修复、固定小参考对照；交付数值质量和统计信号保留报告；Gate R2失败则终止。 工作包4：R3全部历史场景复核、R4短预算与资源；只在前门槛通过后执行。 工作包5：R5固定新Oracle图的一次数值验证；提交正式S2r准入报告。 工作包6：仅在另行获准时进入原S2d。准备修复资源字段和缺失诊断，不自动运行600 DEV、全bank或EVAL2。 时间采用阶段完成与预算驱动，不承诺固定日程；先R0–R2，按资源和门槛决定后续。历史主样本、人工测试、额外参考和新随机样本分别计数。不得为了补齐计划而在失败后自动执行更大矩阵。

交付报告必须回答H-R1–H-R6，列出支持、不支持、不确定或未验证；明确数值修复的真实收益、是否存在积分/病态/边界限制、哪些统计优势保留、是否满足两步预算、是否应继续复杂FGMM或转向更简单路线。若研究失败，保留失败，不制造成功故事。

## 21\. 理论来源、核验范围与科学真实性

1. 原IHR S2协议及2026-12-03冻结代码/报告（第1节链接）；为本研究直接依据。  
2. SciPy least\_squares documentation：[https\://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least\_squares.html](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) 。核对TRF成本、ftol、xtol、gtol、success的定义。执行时记录实际安装版本并核对相应文档。  
3. Porcelli, M. (2013). On the convergence of an inexact Gauss–Newton trust-region method for nonlinear least-squares problems with simple bounds. Optimization Letters 7, 447–465. [https\://doi.org/10.1007/s11590-011-0430-z](https://doi.org/10.1007/s11590-011-0430-z) 。作为有界GN信赖域理论背景；本文未逐条验证其收敛假设，不引用为本实现收敛证明。  
4. Fröhlich et al., Fides: Reliable trust-region optimization for parameter estimation of ordinary differential equation models (2022). [https\://pmc.ncbi.nlm.nih.gov/articles/PMC9312381/](https://pmc.ncbi.nlm.nih.gov/articles/PMC9312381/) 。作为参数优化、边界缩放和信赖域策略的参考，不意味着ODE结论直接适用于本模型。  
5. Hansen (1982), Large Sample Properties of Generalized Method of Moments Estimators. [https\://larspeterhansen.org/lph\_research/large-sample-properties-of-generalized-method-of-moments-estimators/](https://larspeterhansen.org/lph_research/large-sample-properties-of-generalized-method-of-moments-estimators/) 。沿用S2 GMM背景，单图有限样本不直接套用iid渐近分布。

本协议的投影最优性、局部强凸误差界、GN/SVD、信赖域及Schur补均为一般已有数学工具；此处给出对IHR固定目标的明确适用条件、诊断与验证安排。新增公式(1)–(19)经过代数推导与逻辑核对，尚未实际运行独立数值测试，需R1验证。本文提出的预算比例、阈值、参考样本数、主路径选择规则均为拟预注册的工程/研究决策，不是既有实验事实或普适最优设置。当前未修改GitHub、未运行S2r实验、未验证新图结果，也未建立科学原创性或实际超边重建成功。

# END OF S2r PROTOCOL