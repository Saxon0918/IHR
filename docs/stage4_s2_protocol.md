# IHR Stage 4 — S2 Research and Implementation Protocol

# 从局部统计信息到可部署超图生成参数估计：有限矩几何、剖面反演及稳健两步 GMM

版本：S2-protocol 1.0（研究设计，待预注册、待执行） 证据基线：Saxon0918/IHR main，commit 1a06e7a6bd2640249bbddd2d089c8e8d0d924397，研究版本0.6.0，发布0.6.1，2026-12-03。 目标：为开发模型提供可逐项执行的数学、代码和实验协议。不是新实验报告，也不是论文定稿。

## 0\. 范围、研究目标与执行边界

核心研究问题：从一张无噪声二元投影图 G，能否在未知二元背景参数和未知三元强度的条件下，可靠利用 S1 已独立验证的互补统计信息估计真实生成参数？需要区分信息本身不足、反演多解、经验矩不可行、协方差失配、随机 pilot 与目标图相关、优化失败和边界约束。

仅研究原 GEN-IID 混合二元/三元 Logistic-Gaussian OR 投影。保留 RE3 基准；只开发 EXT3-C10 与 EXT5-C10 两种新矩估计器。RE4、固定权重及 Oracle 均为必要机制对照，不算新的主候选。CF-COV 不作为默认权重。暂不扩展节点规模、超边阶数、真实数据、量子、GNN，不运行 S3 条件检验、S4 失配、S5 具体超边恢复、S6 最终确认。

首次执行仅 S2a 数学与数值审计、S2b 矩映射几何及总体反演、S2c 有限 Oracle 非线性诊断。通过预先规定的门槛后，可执行 S2d 小规模 graph-only 开发；输出报告、冻结两个方法及其配置后，再决定是否独立 S2e 内部留出验证。不得自动进入 S3–S6。S2e 是同一指定模型内独立验证，不是最终跨模型或真实网络确认。

禁止事项：

- 不允许待估计图的真实 b、alpha、tau、真实超边数量 N3、潜在 U 或 D 进入 graph-only API。模拟真值仅用于生成独立校准图、Oracle 诊断和评价。  
- 不得从真实场景标签选择初始化、权重、方法、参数范围、网格或重启策略。公开 n 与预注册范围可用；真实 a\_n=5 不能输入估计器作为已知约束。  
- 不得因评价结果更换 m、收缩系数或候选方法。保留失败、警告、边界、近似解及未执行状态。  
- 不得把 GMM 残差小等同于真实参数正确；不把优化器 success 等同于全局最优；不把网格没有发现多解等同于全局单射证明。  
- 不把局部 Oracle 方差、完整数据方差下界或加权真实质量占比当成未知参数 MAE 或超边 F1。  
- 不覆盖 S0/S1 的历史结果，不重新解释失败以通过门槛。

## 1\. 最新 S1 证据、问题和待验证假设

基线证据固定在上述 commit：

- [https\://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/development\_report.md](https://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/development_report.md)  
- [https\://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/gate\_decision.json](https://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/gate_decision.json)  
- [https\://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/analysis/2b222c09192126c7/primary\_comparisons.csv](https://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/analysis/2b222c09192126c7/primary_comparisons.csv)  
- [https\://github.com/Saxon0918/IHR/tree/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/analysis/2b222c09192126c7](https://github.com/Saxon0918/IHR/tree/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/reports/stage4/s1/analysis/2b222c09192126c7)  
- [https\://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/src/ihr/stage4\_s1\_diagnostics.py](https://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/src/ihr/stage4_s1_diagnostics.py)  
- [https\://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/docs/stage4\_s1\_protocol.md](https://github.com/Saxon0918/IHR/blob/1a06e7a6bd2640249bbddd2d089c8e8d0d924397/docs/stage4_s1_protocol.md)

S1 已完成 a–e（O4未排程），报告569项发布测试通过；新生成19,300潜在网络单位，其中14,000 IID生成背景/图单位、5,300条件层图；新可部署非线性估计器0。S1主要结论是局部 Oracle 对比改善，而非实际未知参数估计成功。

### 1.1 真实信息优势及其适用边界

n100/300，tau=1.5，a\_n=5，b=1，RAW R500，独立 E200：

| 集合 | n100 Var | n300 Var |
| :---- | ----: | ----: |
| RE3 | .59575497 | .42113739 |
| RE4 | .12904440 | .07832072 |
| ABS3 | .09904746 | .04420163 |
| EXT3-C10 | .06083266 | .02319673 |
| EXT5-C05 | .07091795 | .01949571 |
| EXT5-C10 | .05950385 | .02248657 |
| EXT5-C20 | .08302063 | .03378018 |
| NEST-A | .09792221 | .03762311 |
| NEST-C | .06257655 | .02393459 |
| NEST-AC | .05981020 | .02304511 |

预注册 EXT5/RE3 方差比 .0998797/.0533949，97.5%配对区间\[.06851,.15302\]、\[.03042,.11192\]，只条件于冻结校准权重。EXT3仅比EXT5高2.23%/3.16%方差，说明三矩可能已经捕获大部分强异质信息。n300 C05数值更低是探索性结果，不能替换预注册C10。

阳性场景 RAW R500 方差比：

| n,tau | EXT3/RE3 | EXT5/RE3 |
| :---- | ----: | ----: |
| 100,0 | 1.42456 | 1.00007 |
| 300,0 | 1.10582 | 1.04557 |
| 100,.5 | .85235 | .83076 |
| 300,.5 | .97324 | .87412 |
| 100,1.5 | .10211 | .09988 |
| 300,1.5 | .05508 | .05339 |

均匀 n100 EXT3退步42.46%，所以不能直接普遍部署 EXT3。RE4本身也有信息，历史失败不能解释为三星矩无用；可能是高方差方向和错误权重造成反演失败。S2必须保留相同权重框架下的 RE3/RE4对照，区分新增统计信息与优化器/权重收益。

### 1.2 协方差与边界证据

S0 42条阳性信息5条超过完整数据上界；S1主R500 RAW/CF各60条无违反。CF/RAW独立方差比在两个强异质主场景约1.0217/.9984，未获普遍优势；n300均匀约.9697仅是小的探索性收益。普通对角收缩lambda=.5仍可违反总体理论上界；工作协方差不得称真实Sigma。

强异质 EXT5-C10 固定 b0=0 对比用于真实 b=1，解析偏差−.49077/−.44661，MSE .29187/.20561；锚定真实 b=1 的 MSE .05964/.02241。n300 null EXT5-C20信息由历史561429降为本轮约47664，且C20方差从lambda3=0到1增长约9.21倍。零点优势不能全域外推。

S1 small perturbation alpha±.1、tau±.1 仅是解析单坐标分析，不是实际 pilot 联合误差。强异质 O0 的 b MAE .4034/.3334；已知真实 alpha,tau但沿用固定缩放目标的 O3 MAE .8924/.9635。真实背景参数已知不等于单图节点效应已知，不等于所用固定加权目标有效。

S1e 的 MSE 三项及交叉项显示线性与拟合残差强负交叉；曲率项并非唯一主因。近零阈值b\<=1e-8的 null O0计数13/30、11/30，而严格0仅5/30、3/30。新算法必须区分数值零、实际约束活跃、误报与检测。

### 1.3 待验证假设

H1：EXT3/EXT5具有足够稳定的有限矩反演区域；可通过消元与剖面定位多根和不可行，而不是盲目多初值。 H2：在真参数权重的 Oracle 非线性目标下，EXT5仍能改善实际 b 误差；若不能，则局部信息未充分转化，优先研究约束/非线性，而非协方差。 H3：使用统一公开参数域、图观测矩驱动的 pilot 和独立模拟权重，可保留 Oracle 局部优势的一部分；pilot误差和权重失配必须分别量化。 H4：使用方差坐标v、固定权重投影及剖面诊断能更可靠识别零边界和弱识别，不保证自动消除偏差。 H5：EXT5相较EXT3在弱/均匀背景更稳健；S2只在指定模型内部验证。 H6：若两种方法仍不能改善实际 b MAE/MSE或对null造成明显恶化，则停止结构恢复扩张，按证据回查模型几何、信息量和有限样本决策。

## 2\. 统一模型、参数坐标、统计量及权限

令 n\>=3，K\_n=C(n−1,2)，M\_3=C(n,3)，pi=b/K\_n，q=1−pi。U\_i iid N(0,tau²)，条件于 U： ${}$ D\_{ij}\\sim Bern(\\rho\_{ij}),\\quad \\rho\_{ij}=\\sigma(\\alpha+U\_i+U\_j). ${}$ 三元 Z\_e iid Bern(pi)，独立于 U,D；G\_a=1\[D\_a+sum\_{e superset a}Z\_e\>0\]。b 是每节点期望三元参与次数，E N3=nb/3，不是投影平均高阶普通度。固定生成参数 alpha,tau；GEN-IID的 a\_n=(n−1)E rho=5 在抽取U前校准，不能逐图调整alpha。

统一推断坐标： ${}$ c=\\alpha+\\log(n-1),\\quad v=\\tau^2,\\quad \\theta=(c,v,b). ${}$ 主要公共有限参数盒沿用历史：c∈\[-8,5\]，v∈\[0,6.25\]，b∈\[0,min(4,K\_n)\]。历史参数域的精确零二元背景 alpha=-infty 单独作为可选的闭包面；在该面v不可识别，只估b，不随意赋予v真值。若历史 RE3 使用该面，公平对照同时报告共同有限盒重跑与原始历史实现。公共范围是研究约束而非数学自然全域；任何触及上界、c盒、闭包面均明确报告。扩展域c∈\[-10,6\],tau\<=3,b\<=6仅作为预先指定的开发敏感性，不以评价结果修改主域。

九维矩 X=(mu,f2,t,f3,A10,A30,C05,C10,C20)。mu=2M/n，f\_k=n^-1 sum\_i(d\_i)*k，t=3T/n。A,C 下标为标记比例，沿用原S1半进位与n−1、n−3分母。 ${}$ \\widehat A\_m=n^{-1}\\sum\_i{\\binom{n-1-d\_i}m\\over\\binom{n-1}m},\\quad \\widehat C\_m={3\\over n}\\sum*{e\\in\\mathcal C\_3(G)}{\\binom{n-3-L\_e}m\\over\\binom{n-3}m}. ${}$ EXT3=(mu,A10,C10)；EXT5=(mu,A10,A30,t,C10)；RE3=(mu,f2,t)；RE4=(mu,f2,t,f3)。 总体矩 g(theta)=E\_theta X，J=∂g/∂theta^T。固定数值尺度 S=diag(7,70,5,1000,1,1,5,5,5)，各方法取相应子块。令 X\_s=S^-1 X，g\_s=S^-1 g，J\_s=S^-1 J，Sigma\_s=S^-1 Sigma S^-1。必须记录坐标和尺度，避免在同一公式中混用不同单位。内部v\>0，J\_v=J\_tau/(2sqrt(v))；v=0使用独立解析/稳定单侧导数而不是J\_tau=0。J\_c=J\_alpha。具体v=0推导见第5节。

权限：

- OBSERVE: graph-only统计量。  
- ESTIMATE: graph,public\_config,bank,seed，仅这些可用；不得接收真值/场景对象。  
- SIM-CAL: 按公开bank参数或由pilot得到的模拟参数生成独立模拟图；可知这些模拟参数及模拟N3，不可读目标H。  
- ORACLE: 单列诊断接口，可用真实生成参数，绝不能混入实际估计主表。  
- EVAL: 运行估计器后连接真值与标签计算误差；冻结前不得把评价真值反馈给算法。

## 3\. 理论一：有限矩可行域与精确参数消元

### 3.1 投影均值的精确关系

定义 ${}$ h\_{\\alpha,v}(z)=E\_{Z'}\\sigma(\\alpha+\\sqrt v(z+Z')),\\quad s(\\alpha,v)=E\_Z\[1-h\_{\\alpha,v}(Z)\]. ${}$ Z,Z'独立标准正态；s为总体二元缺边率。令投影缺边率u=1−mu/(n−1)，则 ${}$ \\boxed{u=s(\\alpha,v)q^{n-2}.} ${}$ 给定 b、v 和目标均值 mu，若0\<u\<1且q\>0： ${}$ s\_\*=u/q^{n-2}. ${}$ 对有限alpha，s严格递减，因为s\_alpha=−E sigma'(alpha+sqrt(v)(Z+Z'))\<0，且alpha→−infty时s→1，alpha→+infty时s→0。若s\_*∈(0,1)，alpha唯一。若s\_等于1，仅零背景闭包；s\_\>1无解；s\_*\=0为饱和背景极限或完整图退化，需单列。有限公共盒仍需检查该根是否位于盒内。

因此在精确匹配均值的分支上： ${}$ q\\ge u^{1/(n-2)},\\qquad \\boxed{b\\le K\_n\[1-u^{1/(n-2)}\].} ${}$ 数值使用−K\_n expm1(log u/(n−2))，避免消减误差。此界只用于总体矩或强制精确均值的候选根；不能把样本均值当成真实均值给实际 b 构造严格概率上界。EXT5的完整加权优化不强制精确匹配mu，不能用该不等式非法截断其搜索域。

### 3.2 有界缺边矩的必要不等式

令Y=1−h(Z)∈\[0,1\]，B\_m=m(n−2)−C(m,2)。S0已经验证： ${}$ A\_m=q^{B\_m} E Y^m. ${}$ 由 Jensen 及Y^m\<=Y（m\>=1）： ${}$ s^m\\le EY^m\\le s. ${}$ 代入投影均值消元： ${}$ \\boxed{u^m q^{-\\binom m2}\\le A\_m\\le u q^{B\_m-(n-2)}.} ${}$ 当m\>1、q\>0、u\>0、A\_m\>0时，左侧推出： ${}$ q\\ge (u^m/A\_m)^{1/\\binom m2}. ${}$ 右侧若B\_m\>n−2，也推出q≥(A\_m/u)^{1/\[B\_m−(n−2)\]}。结合第3.1节可缩小精确根 b 搜索区间。必须用log形式计算，对等号、零值、m=1、n小、完整图分别处理。若A\_m\<u^m，则没有任何合法总体参数能同时精确匹配这两矩。对经验矩出现这种现象，正常解释之一是有限图统计波动，而不是必然实现错误。

当v=0，Y为常数，Jensen左边取等号： ${}$ A\_m=u^m q^{-\\binom m2}. ${}$ 这给出均匀背景的精确解析双矩反演： ${}$ b=K\_n\\left\[1-\\exp\\left{{m\\log u-\\log A\_m\\over\\binom m2}\\right}\\right\]. ${}$ 再由s=u/q^{n−2}得到alpha=log((1−s)/s)。检验其他矩是否也匹配；非法b或s意味着样本矩不在均匀子模型精确可行域，不能强行裁剪再称精确根。m较小或A\_m接近u^m时存在消减误差；使用log1p/expm1。

### 3.3 两个缺边矩带来的额外约束

EXT5包含m1\<m2。令r=m2/m1\>1，Lyapunov/Jensen： ${}$ E Y^{m\_2}\\ge (E Y^{m\_1})^r. ${}$ 又因Y∈\[0,1\]，E Y^{m2}\<=E Y^{m1}。故 ${}$ \\boxed{ A\_{m\_1}^{r} q^{-m\_2(m\_2-m\_1)/2} \\le A\_{m\_2}\\le A\_{m\_1}q^{B\_{m\_2}-B\_{m\_1}}. } ${}$ 这给出与均值约束互补的可行域条件。均匀背景左侧等号；异质有限alpha且v\>0时通常严格（Y非退化）。必要不等式并非充分条件，不能据此证明任意满足约束的矩一定来自Logistic-Gaussian模型。

S2a以小图完整枚举与求积验证；S2b统计经验矩对这些总体必要条件的违反频率与真实估计误差关系。仅将违反作为“无精确总体矩匹配”诊断，不剔除评价图，不直接作为显著性检验。

### 3.4 更稳定的参数坐标

对有限alpha，定义a=(n−1)(1−s)，则对固定v，alpha↔a一一对应。a∈(0,n−1)，alpha可用单调一维根求得。使用(a,v,b)构建直观模拟bank，最终求解可以使用(c,v,b)。转换导数： ${}$ a\_c=-(n-1)s\_\\alpha\>0,\\qquad \\left.\\frac{\\partial \\alpha}{\\partial v}\\right\|*a=-s\_v/s*\\alpha. ${}$ 所有bank节点若不在主有限盒，记录为不合法或专门边界节点；禁止把bank范围误当成合法参数域。a=0闭包下v不可辨识。

## 4\. 理论二：EXT3 剖面反演与全局可辨识性

### 4.1 解析消元不是强行要求全局单调

设目标经验矩为x=(x\_mu,x\_A,x\_C)。给定b,v，在精确均值分支先求alpha=alpha(b,v;x\_mu)。定义 ${}$ F\_A(b,v)=A\_m(\\alpha(b,v),v,b)-x\_A,\\quad F\_C(b,v)=C\_m(\\alpha(b,v),v,b)-x\_C. ${}$ 搜索所有F\_A=F\_C=0的合法分支。对于固定b，可以扫描v区间、寻找符号变化及切触零点、括区间求根，再沿b跟踪各v分支，最终检查F\_C。必须保留多分支及边界根；若F\_A不单调则不能仅使用一个初值。均匀解析解可作为单独分支及初始化；若有零背景闭包解，单独记录v不识别。

给定均值固定，任意参数x∈{v,b}： ${}$ \\frac{\\partial\\alpha}{\\partial x}=-\\frac{\\mu\_x}{\\mu\_\\alpha}, \\quad \\widetilde g\_x=g\_x-g\_\\alpha\\frac{\\mu\_x}{\\mu\_\\alpha}. ${}$ 对g=A,C得到消元后二乘二Jacobian。若沿F\_A=0局部有\\tilde A\_v≠0，则 ${}$ \\frac{dv}{db}=-\\frac{\\widetilde A\_b}{\\widetilde A\_v},\\qquad \\boxed{ \\frac{d C}{db}\\bigg\|*{\\mu,A} \=\\widetilde C\_b-\\widetilde C\_v\\frac{\\widetilde A\_b}{\\widetilde A\_v}. } ${}$ EXT3原Jacobian（列alpha,v,b）满足： ${}$ \\det J\_3=\\mu*\\alpha\\big(\\widetilde A\_v\\widetilde C\_b-\\widetilde A\_b\\widetilde C\_v\\big). ${}$ 故若mu\_alpha\>0、tilde A\_v不为0，沿分支C的响应趋零即为局部弱识别的重要机制。若在整个相关连通分支上导数严格同号，则该分支上至多一个C目标根；不能由有限网格无变号推断严格全域单调或整个参数盒唯一。多条分支之间仍可有多个解。遇到tilde A\_v接近0，转为二维搜索，不除小量。

### 4.2 矩映射距离与近碰撞

不能只用未缩放det J比较不同网络。需同时计算：

- 固定公开尺度下的J\_s奇异值、条件数、右奇异向量（记录c,v,b列单位）。  
- 真实或公开参考协方差白化后的J奇异值（Oracle/模拟诊断）。  
- 目标方向局部有效信息、剖面dC/db。  
- 参数相隔较远但矩几乎一致的近碰撞。

定义公共参考正定W0（固定尺度单位阵或预先指定bank权重）： ${}$ d\_W(\\theta,\\theta')=\|W\_0^{1/2}\[g\_s(\\theta)-g\_s(\\theta')\]\|. ${}$ 针对\|b−b'\|≥delta\_b∈{.1,.25,.5}搜索小距离对；报告最小搜索距离、候选对、网格分辨率、细化状态。此量可用于识别潜在矩混淆，但小均值距离不能证明整个图分布相同；同样有限搜索找不到碰撞不能证明全局可辨识。不同候选的原矩尺度不可直接比，优先用同一场景协方差归一化诊断和相同公开参数间隔。

### 4.3 外部加权三角形的响应可能饱和甚至反转

每个真实三元贡献： ${}$ C\_m^{true}=b q^{F\_m}E\[H\_0^m\],\\quad F\_m=3m(n-3)-3\\binom m2 ${}$ 固定alpha,v下H0与b无关。对内部b： ${}$ \\partial\_b C\_m^{true}=q^{F\_m}E\[H\_0^m\] \\left\[1-\\frac{b F\_m}{K\_n q}\\right\]. ${}$ 故真实质量项在b\*=K\_n/(F\_m+1)处达到内部峰值（F\_m\>0）。m约为.1(n−3)时，F\_m/K\_n随n趋于约.57，峰值约1.75；m约.2时约1.08，峰值约.93。m=0为单调线性b。精确峰值依n、m而变；在公共b∈\[0,4\]内可能存在峰。C\_m总矩还包含虚假质量项，且联合反演时alpha、v变化，因此不能由此宣称总矩必然非单调。此推导提示为何C20在b=1附近可能损失辨识力，以及C10在较大b仍可能出现响应压缩、多解或边界。

S2b必须绘制固定背景及固定mu,A剖面上的C10响应，并用解析梯度定位变号，不能假定更高加权比例总是更好。不增加新的m参数扫描。

## 5\. 理论三：方差坐标、边界与局部有限样本风险

### 5.1 为什么使用v而不是tau

对标准正态Z及光滑有限矩函数F(U)（U= sqrt(v) Z），Gaussian heat identity： ${}$ \\frac{d}{dv}E F(\\sqrt v Z)=\\frac12 E\[\\Delta\_U F(\\sqrt v Z)\]. ${}$ 若F及导数满足可交换积分条件，v=0的右导数为(1/2)ΔF(0)。对于固定有限n的图事件概率，F为有限多个Logistic概率的乘积/和，导数有界，条件成立。每个统计矩可写成有限图概率加权和；无需真的枚举大图。对单一二元平均概率p=E sigma(alpha+sqrt(2v)Z)，有 ${}$ \\partial\_v p=E\\sigma''(\\alpha+\\sqrt{2v}Z),\\quad \\partial\_{v+} p\|\_0=\\sigma''(\\alpha). ${}$ 因此v=0不是“背景方差方向导数为零”的同义词。tau参数在0的导数必然为0，但v方向仍可能可识别。对S0全部A,C公式可直接在其有限维Gaussian积分内部应用同样的Laplacian法或用经验证的稳定单侧Richardson求导。不能把除以tau的小量方法用于精确0；接近0时对照单侧和解析极限。梯度校验必须包括v=0、b=0及二者同时为0。

### 5.2 约束最小距离的局部切锥

对固定权重W≻0、残差epsilon=X\_s−g\_s(theta\*)，线性化目标 ${}$ Q\_{lin}(d)=\|\\epsilon-J\_s d\|*W^2,\\qquad H=J\_s^TWJ\_s. ${}$ 若H正定，无约束解d0=H^-1 J\_s^T W epsilon。近边界一阶允许方向构成切锥T。例如真实b=0时d\_b\>=0，真实v=0时d\_v\>=0；其他公共活跃边界类似。完成平方： ${}$ \\boxed{d\_T=\\arg\\min*{d\\in T}(d-d\_0)^TH(d-d\_0).} ${}$ 此为局部线性化问题的精确解，并非实际非线性目标的全局分布定理。若只有b下界活跃，d0\_b\<0时，令e\_b为目标坐标向量： ${}$ d\_T=d\_0-H^{-1}e\_b,\\frac{e\_b^Td\_0}{e\_b^TH^{-1}e\_b}. ${}$ 这说明b被设为0时背景参数也会改变，不能只对b裁剪并保持背景参数不变。若真实b\*\>0但有限样本d0\_b\<-b\*，可以使用局部平移盒约束d\_b\>=−b\*，相应将分子改为d0\_b+b\*；联合v/c边界通过小型QP求解。此平移盒不是严格切锥，分别标注。

对于单目标裁剪且理想误差d0\_b\~N(0,sigma²)，真实b=0时E max(0,d0\_b)=sigma/sqrt(2pi)，MSE=sigma²/2。此仅为正态近似例子；真实图统计可能偏斜和重尾，不能套作实际零偏差校正公式。重要的是：非负约束可减少零点MSE同时产生正偏，完整数据单位响应方差下界不适用于这种有偏裁剪估计。

S2c计算每张Oracle评价图的线性无约束解、平移盒/切锥解、非线性拟合解。比较方差、MSE、活跃集合和KKT残差，分离局部随机误差与约束效果。不用真实参数的局部诊断解作为部署算法。

### 5.3 KKT及近最优集合

固定权重目标Q(theta)=r^TW r，r=X\_s−g\_s(theta)： ${}$ \\nabla Q=-2J\_s^TWr. ${}$ 在有限盒内部梯度应近0；下界处最小化的一阶必要条件是梯度\>=0，上界\<=0。建议使用投影梯度映射theta−Pi\_Theta(theta−D\_grad∇Q)及明确的参数尺度、目标尺度、绝对/相对容忍。边界不能只用优化器默认status；必须比较精确b=0、v=0、联合边界以及实际激活的盒面。零二元背景闭包单独比较；如未验证朝alpha有限方向的一阶性质，标注不可全局认证。弱识别时不强行求逆。

定义固定目标近最优集合： ${}$ \\mathcal P\_\\delta={b:\\min\_{c,v}Q(c,v,b)\\le Q\_{best}+\\delta}. ${}$ 记录数值容忍delta\_num与统计诊断delta\_stat（例如以模拟目标波动为尺度）。前者用于找近重复根；后者仅是敏感性集合，不能称置信区间，除非有独立校准。网格近似的集合必须标注离散精度和未覆盖分支，不把min/max之间所有点默认可行。

## 6\. 理论四：未知参数下的协方差加权与 pilot 误差

### 6.1 固定权重 GMM

对于p个矩，W正定： ${}$ \\widehat\\theta\_W=\\arg\\min\_{\\theta\\in\\Theta}\[X\_s-g\_s(\\theta)\]^TW\[X\_s-g\_s(\\theta)\]. ${}$ 局部线性化误差： ${}$ \\widehat\\theta-\\theta^*\\approx A\_W\\epsilon,\\quad A\_W=(J\_s^TWJ\_s)^{-1}J\_s^TW. ${}$ 固定W下真实局部方差为 ${}$ V\_W=A\_W\\Sigma\_s A\_W^T. ${}$ 若J满列秩、Sigma\_s正定，W*\=Sigma\_s^-1给出最优线性无偏（局部单位响应）对比。在该固定J的模型下，A\_W J\_s=I，所以令A\*=A\_{W\*}，有 ${}$ A\_W\\Sigma\_s A\_W^T-A\_*\\Sigma\_s A\_*^T \=(A\_W-A\_*)\\Sigma\_s(A\_W-A\_*)^T\\succeq0, ${}$ 因交叉项由(A\_W−A\*)J\_s=0消失。这是局部固定权重矩阵的最优性，不证明非线性GMM有限样本MSE最优。

对于p=3且J可逆，A\_W=J^-1，与W无关；EXT3唯一合法精确根也与W无关。然而无精确根、多根、边界或弱识别时，权重会影响选出的非线性解。EXT3不能因为恰好识别就忽略统计尺度与优化诊断。

### 6.2 可操作的协方差失配界

设工作协方差S0≻0，真实Sigma≻0，均在同一标准化坐标。若存在0\<=epsilon\<1： ${}$ (1-\\epsilon)\\Sigma\\preceq S\_0\\preceq(1+\\epsilon)\\Sigma, ${}$ 对满足w^TJ\_eta=0、w^Tj\_b=1的可行集合，记w0最小化w^TS0w，w*最小化w^TSigma w，则 ${}$ \\boxed{ 1\\le\\frac{w\_0^T\\Sigma w\_0}{w\_*^T\\Sigma w\_*}\\le\\frac{1+\\epsilon}{1-\\epsilon}. } ${}$ 证明：用左不等式界定w0真实方差，利用w0的S0最优性，再用右不等式界定w*的S0方差。更一般若l Sigma\<=S0\<=u Sigma，比例上界u/l。该界只对固定J及可行集合成立，不控制错误锚点造成的J失配或非线性bias。若Sigma近奇异、epsilon\>=1，必须报告界失效而不是截断epsilon。

模拟中用独立高质量参考协方差（不是声称真实总体）计算广义特征值min/max，以及固定真实J下的方差比；再单独改变J、g锚点。因参考协方差也是估计量，所得界仅为相对于参考的诊断。不能用该Oracle量调实际目标图的权重。

### 6.3 同图 pilot 的相关性：不能把固定权重结果直接套用

若theta0由同一张图估计，w=w(theta0)与epsilon相关，即使独立模拟校准随机数，也不意味着w与目标图独立。 ${}$ L=b\_0+w(\\theta\_0)^T\[X\_s-g\_s(\\theta\_0)\]. ${}$ 在每个固定theta0满足w^TJ\_eta=0、w^Tj\_b=1时，对真实theta*逐图Taylor： ${}$ L-b^*\=w(\\theta\_0)^T\\epsilon+w(\\theta\_0)^TR(\\theta^\*,\\theta\_0). ${}$ 第一项一般不再均值0，第二项为曲率误差。即使E epsilon=0，也有 ${}$ E\[w(\\theta\_0)^T\\epsilon\]=\\sum\_j Cov(w\_j(\\theta\_0),\\epsilon\_j). ${}$ 这给出一个关键的额外偏差来源：数据自适应权重与单图矩噪声相关。独立生成bank只解决校准模拟泄漏，不能消除这类同图适应偏差。

在光滑内部区域，若w可微且theta0−theta\*=delta较小， ${}$ w(\\theta\_0)=w\_\*+D\_w\\delta+O(\|\\delta\|^2). ${}$ 因此新增项约epsilon^T D\_w delta，与pilot误差和矩误差联合分布有关。S2d需在每张图保存真实Oracle诊断（仅评价阶段）以及实际pilot、权重、epsilon，估计上述均值与交叉项。不能将该近似推广到v=0、b=0、秩切换、多根、离散bank单元边界。

独立节点划分或随机删边不是默认解：普通图内子图共享潜在事件，且诱导子图的投影边可能来自区外节点三元事件；删边改变OR模型。不能把这些子图当独立同分布估计单位。S2主方法仍使用整个图。

### 6.4 二步GMM优先于连续更新权重

主方法固定S0=Sigma\_hat(theta0)，完整求解Q0；第二步可选刷新一次权重后求解新的固定目标。不要把不同权重下目标值直接比较作为下降证据。

连续更新目标Q(theta)=r^T W(theta) r的梯度为： ${}$ \\partial\_j Q=-2J\_{s,j}^T W r+r^T(\\partial\_j W)r. ${}$ 若W=Sigma^-1，则W\_j=−W Sigma\_j W。仅更新W并忽略第二项不能称为对该连续目标求得正确梯度；而且高方差区域可能通过改变权重降低残差惩罚。S2不默认采用连续更新GMM或高斯伪似然。若以后比较logdet项，必须说明近似分布及目标改变，不能称与固定权重GMM等价。

### 6.5 受控 Gauss-Newton 校正

在同一固定W下，当前theta\_k，解小型受约束信赖域子问题： ${}$ d\_k=\\arg\\min\_{\\theta\_k+d\\in\\Theta,\|D\_\\theta d\|\\le\\Delta\_k} \|r\_k-J\_k d\|\_W^2. ${}$ 候选theta\_k+d；比较真实Q下降与线性预测下降，使用预先规定的接受率/半径策略（例如ratio\>0.1接受，\>0.75且触及半径则扩大，\<0.1缩小）；预测下降非正则不接受。检查边界/KKT。此算法是固定目标局部数值求解机制，不保证全局最优。采用已有可信least\_squares/TRF作为主实现时，信赖域子问题仅诊断或同目标数值对照。不得把更多迭代次数当作新统计信息。若w只更新b，必须同时重新剖面或更新背景；单独更新b不是完整GMM。

## 7\. 两个主要估计器、必要对照和统一求解机制

### 7.1 EXT3-PROFILE

输入G、公开配置。计算三矩；按第3–4节先分析精确根（有限盒与可选闭包面）。如果存在合法根，将所有发现的根及残差保存。多个根的主选择规则预先固定：优先共同固定尺度目标最小；在数值等价阈值内，以与固定公开初始中心距离最小为确定性 tie-break（例如中心(c=0,v=1,b=.5)、参数尺度(1,1,1)），仍标记多根/弱识别。该规则是任意但公开的工程决策，不能称统计最优。若同根目标不同数值精度，统一Q128复评后判断。

无精确根、剖面失效或不充分时，最小化固定尺度全三矩目标W=I（不是强制精确mu）。以精确分支/最近总体网格/历史公开多初值作为候选，完整约束优化并审计b/v边界。主目标与根搜索的近似可行域分开。输出估计值、全剖面/简化剖面、近最优b跨度、边界和状态。

### 7.2 EXT5-FGMM

主流程：

1. 计算五矩。用公开总体矩粗网格最近邻候选和EXT3合法候选（不依真值），在同一固定尺度W=I下求解EXT5 pilot theta0。主pilot为EXT5固定尺度解，不在评价后从RE3/EXT3/EXT5挑最佳。  
2. 在theta0处取得独立模拟RAW工作协方差（第8节）；若校准数值秩不足，按固定回退规则处理。  
3. 冻结W0，使用相同求解器、公开初始点及pilot完整最小化五矩目标。  
4. 主结果只使用一次权重刷新即两步估计。可选“再刷新一次”仅在开发阶段作为诊断，不能评价后择优。  
5. 输出所有候选、迭代、固定目标值、协方差条件、J奇异值、边界及资源。若无合法解，标记失败；允许确定性回退到pilot但单列回退原因，并将其误差计入完整pipeline。

### 7.3 必要比较

B0：原 graph-only MOM-RE3（保留其历史实现）。 B1：RE3同一新坐标/求解器/公共盒/固定尺度目标，用于隔离优化收益。RE3唯一根时权重不变；仅在边界/不可行时比较权重。 B2：RE4同一新求解器，固定尺度与两步RAW权重作为机制对照；不作为主候选，不进行完整优化超参扫描。 B3：EXT5固定尺度 pilot自身，区分矩收益与协方差收益。 N1：EXT3-PROFILE。 N2：EXT5-FGMM。 O1：同一新矩同一求解器，真实theta处独立校准RAW协方差固定权重的非线性拟合（Oracle权重，不给求解器真实初始化）；与N2使用相同公开多初值。 O2：在O1基础上允许真值附近起点，仅少量诊断，明确为优化可达性Oracle，不与部署混排。 O3：S1真实theta处冻结线性对比，作为局部Oracle诊断。 上述O1–O3为S2新的Oracle层级，避免与S1e同名O0–O4混淆；代码名称使用S2-ORACLE-W、S2-ORACLE-START、S2-ORACLE-LIN。

如预算允许，在固定背景真实c,v的受限非线性目标中比较固定缩放与真实协方差权重，解释S1e O3反常。O4已知完整rho的S1诊断暂不自动执行，因它改变目标和条件分布。需要时独立设计，不用作主通过依据。

## 8\. 独立模拟协方差bank、数值稳定与资源

S1显示R50–100后强异质独立对比方差相对稳定；但这仅在已知参数处验证，不能直接假设未知pilot下同样成立。为避免每个目标图大量生成模拟网络，建议先研究可复用bank。

### 8.1 预先固定bank参数网格

n∈{100,300}；a∈{2,5,9}，v∈{0,.25,2.25,6.25}，b∈{0,3/n,15/n,.25,1,4}（排序去重），每n最多72节点，总最多144节点。a为模拟bank参数而非目标图已知a。b网格在稀有事件附近更细。每节点先R64独立CAL图；最多9216张bank图，先在开发实际访问的单元按需构建，不因结果好坏选节点。预注册公共插值/回退规则。确认前锁定bank算法、seed、预算、允许按需节点及版本；不能根据确认真值或误差更新节点。共享bank使评价图风险条件于bank；需额外独立bank重复评估训练波动。

bank在固定公开a,v,b处求alpha并生成GEN-IID。估计完整九维原单位RAW协方差，用同一尺度取子块；避免各方法重新采样造成不必要噪声。保存每个节点的真实模拟参数、矩、N3、种子、哈希、cov、谱及source hash。允许CF-COV作为开发辅助，不作为默认。前缀R32/64/128作为预先指定敏感性；R128只在有限指定关键节点或整个访问单元统一追加，不基于确认表现选用。

### 8.2 插值与失配

对于pilot在bank合法单元内，以a,v,b做非负多线性插值： ${}$ S\_{bank}(\\theta\_0)=\\sum\_l\\omega\_l S\_l,\\quad\\omega\_l\\ge0,\\quad \\sum\_l\\omega\_l=1. ${}$ 若各S\_l正定，则插值正定；不保证它等于真实Sigma(theta0)，也不保证完整数据信息上界。bank坐标和目标矩尺度固定，不跨n插值。若存在非法角点、缺失节点、pilot超出bank范围或近边界的结构退化，不能简单截到最近网格然后宣称正确权重。主回退：在pilot真实合法坐标处生成独立R64模拟图（SIM-CAL，仅由pilot决定），种子由目标G哈希、版本及固定role产生；相同G返回同一结果。若预算不足，用固定尺度W=I回退并标记。零背景闭包/完全图/全空图等单独状态。

校准节点的工作矩阵优先RAW；若数值正定/秩阈值不满足，依次使用事前固定的弱ridge（如epsilon=1e-8乘标准化平均对角值）及固定尺度W=I；不能测试多个ridge后按评价真值选最优。另保留lambda=.2对角收缩的机制比较（不主选）。记录原矩阵与工作矩阵、所有警告。真实总体信息上界只对准确Sigma/J成立；工作矩阵的违反是诊断而非必须硬截断。

### 8.3 校准比较的独立性与参考

开发场景中对选定代表性pilot比较bank插值、直接模拟R64/R128及独立R500参考。固定真实J和固定pilot J分开，评估相对谱失配、目标对比真实/参考方差、权重方向变化。参考R500仅SIM/ORACLE诊断，不能输入实际pipeline。选代表点规则预注册：真实场景的公开网格中心（Oracle校准对照），另取开发序列固定前5张图的pilot及其邻域，不按误差挑选。

### 8.4 积分与优化预算

C\_m总体积分的主工作复杂度约O(Q^4)，不能在每个图每次迭代盲目Q128。预先核对现有 \_population\_vector 是否每次都计算全部9矩；可按方法只求所需矩及梯度，缓存同参数同Q结果（浮点键不随意量化导致目标不连续）。使用Q32或64开发粗网格，正式候选目标默认Q64，并在Q128复评所有近最优候选与KKT。若Q64/128排序或参数差超容忍，升阶求解并标记；不能用Q32最终定论。以白化/目标尺度评估求积误差，而非仅看绝对矩差。建议\|g\_Q128−g\_Q64\|\_scaled\<=1e-5，目标与梯度误差相对停止阈值有余量；实际阈值在S2a冻结。数值梯度/J可用高阶有限差分/独立参考对照，不以同一实现自证。

公共每图预算建议：首轮每方法30s/最多300总体矩调用（按实际机器S2a资源预注册可调整）；同目标近似优化停止后不追加有利图专属预算。记录墙钟、CPU、矩/梯度调用数、缓存命中、模拟数、bank一次性成本及摊销成本；并行内存明确当前进程或进程树。资源限制保留，不能静默筛掉。

## 9\. 有限样本识别诊断与不确定性（不启动S3）

当前单图不能把节点当作iid样本，不能直接采用普通GMM卡方、Wald或J-test临界值。S2先给出可解释的剖面与有限样本不确定性诊断。

对于固定候选theta和预先独立校准的工作矩阵W\_theta，定义T\_theta(G)=\|\|X\_s(G)−g\_s(theta)\|\|*{W\_theta}²。另在该候选下独立模拟B张图，保证W\_theta和任何选择规则在目标图与参照图之前确定。若目标图确实来自theta，T\_theta(Gobs)与参照统计量可交换，因此 ${}$ p*\\theta=\\frac{1+\\sum\_{r=1}^B1\[T\_\\theta(G\_r)\\ge T\_\\theta(Gobs)\]}{B+1} ${}$ 为保守的有限样本点假设Monte Carlo p值。无需假设正态或渐近卡方。其效力来自同分布及校准独立，不是S0条件度序列检验。对于复合参数集合，可定义C={theta:p\_theta\>delta}并投影到b，若逐点检验在真实theta有效，则包含真实theta的概率\>=1−delta；连续域的精确集合难计算，离散网格只对包含的参数点有该保证，不能保证网格间覆盖，不应把离散b区间宣传为精确置信区间。

此为可选S2a小图数学核查及S2d有限机制示例（最多n100/300各2张预定开发图、B199、极少数候选点），不开展正式S3检测功效、不把它设为主估计器门槛。若使用同图pilot选候选、权重或检验统计量，需对每张参照图完整重复选择流程或证明独立冻结，不得直接套可交换性。所有计算预算不足则明确未执行。

## 10\. S2a：数学、代码及数值验证

首先冻结原commit、源文件hash和补充协议。继承S1修正：分层无偏cov仍PSD、尾层b专属、右导数均值噪声校正；保持logmissing稳定。不得改旧结果。

必要独立验证：

1. 小n3–5，常数/离散U直接枚举潜在状态（n5视预算），对mu,A,C、可行域不等式和均匀等式交叉验证；Jensen界为数学证明，数值测试不能代替证明。  
2. 给定mu,b,v的alpha单调根；测试alpha盒、零背景闭包、q=0、u=0/1、m=1及极小概率；均匀解析反演精度。  
3. 固定mu及A的消元导数、Jacobian行列式恒等式、剖面梯度，用独立有限差分对照；近奇异方向返回状态。  
4. 真质量C\_m导数、峰值及有限n常数；与S0真质量积分及差分验证。  
5. v=0 Gaussian右导数、v\>0链式转换；尤其b=v=0；Q32/64/128、梯度和目标重排。  
6. GMM权重最优性恒等式、协方差失配不等式，用小型随机正定矩阵及准确J验证；构造错误W示例；近秩亏状态。  
7. 线性切锥单边界闭式解与独立小型QP；联合边界KKT；检查投影梯度符号和尺度；无需真实图。  
8. 使用已知多根或不可能矩的人工例子检查搜索报告；不能只用唯一根测试；全局最优标志默认为false。  
9. bank凸插值、合法域回退、固定种子与可复现性，目标真值污染测试：同一G配不同H、不同真实theta元数据，graph-only输出必须相同。Graph-only接口拒绝true\_b、true\_N3、rho、U、scenario等输入。模拟参数与目标真值用类型区分。  
10. S1旧569项测试与新增测试全量执行，保存日志/失败/修复与版本；如果历史环境不支持依赖，区分依赖失败和数学失败。 建议精确小图缩放误差\<=1e-10、独立梯度混合误差\<=1e-6（边界/极端点需解释绝对相对误差），数值投影KKT阈值按缩放固定。失败先修复，不启动后续。

## 11\. S2b：总体矩几何及可行域研究（无新大规模随机图）

目的：确定信息优势可否通过全域非线性反演使用，先从无随机误差的总体矩开始。

主要参数网格（两个n）：a∈{2,5,9}、tau∈{0,.5,1,1.5,2,2.5}、b∈{0,.03,.1,.25,.5,1,2,4}。a固定为总体参数时求alpha；跳过有限盒外点并记录。公共c盒边界、零背景面及b/v角点另外覆盖。粗网格Q32/64，近碰撞/变号细化Q128。每个点计算g,J、必要不等式、消元导数、奇异谱；不对所有点运行大量随机图。

G1：将总体g作为观测，不使用真参数初始化，尝试RE3/EXT3/EXT5反演。报告真实根是否找到、返回根数量、参数误差（例如b绝对误差1e-5量级，结合求积容忍）、近碰撞和数值失败。总体矩反演通过只是程序及确定性映射检查，非统计性能。 G2：对a=5、tau=0/.5/1.5、b=0/.1/1/2，画EXT3的精确mu,A剖面：分支、C响应、dC/db变号、不可行区；检查均匀等式/闭包端点。 G3：按第4.2节搜索近碰撞和J退化区域，记录是否能通过EXT5额外A30/t消除EXT3的歧义。 G4：复用S1存档评价矩（明确为历史诊断，不作为S2留出）统计必要条件违反、剖面不可行、近边界比例；不需要再次拟合全部19,300网络。每核心条件固定前20张即可初步验证。不得用S1实际效果筛图。 G5：n100/300代表性场景的极值/数值压力测试（b2/4、tau2.5、a2/9），固定公开边界；不是主要性能对照。

若发现总体真值附近存在明显多解或矩近碰撞，先报告并定位区域。不一定否定全部研究，但必须明确不保证统一点估计；不能掩盖多根继续宣称全域唯一。若在强异质主区域真实根不可找到或存在广泛相隔b\>=.25且数值等价的根，暂停该候选进入部署，检查EXT5能否区分。

## 12\. S2c：Oracle 非线性反演与机制分离

目标：判断已知高质量权重时，新矩的非线性参数估计能否利用局部优势。

仅复用S1冻结EVAL前30张/条件（不计为新独立验证），核心条件 n100/300×tau{0,.5,1.5}×b{0,1}=12，共360张；资源紧张先强异质四条件及均匀阳性两条件（180张），再补剩余。保持同一图同一目标及公开求解预算。

- RE3历史/共同求解器、EXT3固定尺度、EXT5固定尺度、EXT5真实theta校准RAW固定权重（取S1 R500相应子矩阵，严格标注Oracle）、RE4同权重机制对照。  
- 在相同真实theta处计算线性Oracle对比、全参数无约束线性解、平移盒局部QP解，比较真实非线性解。使用真实theta仅用于构造诊断，不传入部署。  
- 真值起点Oracle只对事前指定前5张/主场景，用于区分优化可达性和统计误差；即使真值起点目标更低，也不自动证明真实参数是全局最优。  
- 对固定真实背景参数的受限三矩/五矩目标，比较固定缩放与准确参考协方差权重，核实S1e O3问题（每强异质主场景前10张）。  
- 记录 b、a、v、tau、c误差，拟合残差、Jacobian谱、边界/KKT、候选目标差和实际MSE。固定估计权重条件下的线性误差分解：对一般p\>=3且J满秩，A\_WJ=I，

$$
\delta=A_W\epsilon-A_W R_T-A_W r_{\mathrm{fit}}
$$

&nbsp;

仍是精确代数恒等式（A\_W在真实theta、固定W处定义）。同时保存交叉项、不能将平方直接解释为独立方差。对于不同W的比较必须标注，退化时不求逆。

- 用同一对照图评估 Oracle非线性相对线性优势损失：V、MSE、bias、RMSE，约束投影带来的差异，真实根可达性。真实参数处线性对比不是实际估计下界。

C阶段通过建议：至少一个强异质阳性场景中，EXT5 Oracle非线性相对共同RE3实际b MSE或MAE有明确方向的改善，且另一场景没有无法解释的严重退步；同时报告完整点估计与配对不确定性（样本30仅机制探索，不能据此正式确认）。若局部优势完全消失，优先回查几何、约束、权重/目标失配与优化；不能仅扩大规模。

## 13\. S2d：graph-only pilot、协方差失配及有限开发

只有S2a–c达到开发门槛才执行。新随机角色DEV，与S1及S2e完全不同。主开发矩阵：n∈{100,300}，a=5，tau∈{0,.5,1.5}，b∈{0,1}，每场景40张（480张）；另强异质b∈{.1,.5,2}每场景20张（120张）。先运行每条件前5张smoke，但不作为独立重复，按预先数量完成，不基于效果扩张。

主方法N1/N2、B0/B1/B3全运行；B2仅核心正场景前20张作为机制对照。bank预算按第8节；额外直接pilot校准与Oracle风险诊断限制在预定前10张/强异质主场景。保留原始G/H、X、pilot、bank节点/权重、最终估计、状态。所有方法在同图上比较；开发可决定是否保留两候选进入独立验证，但不能按S2e结果再调整。若某候选在开发失败，冻结失败证据并解释，不反复添加变体。任何修改新source hash和新开发记录。

重点机制实验： D1：比较真实pilot误差分布(c,v,b,a\_n)，包括联合误差、边界、近根；RE3、EXT3、EXT5固定尺度的pilot对照仅诊断。真实参数在评价阶段连接，实际估计器不知道。 D2：固定同一图和求解器，比较EXT5固定尺度、真实Oracle权重、实际pilot bank权重、实际pilot直接R64权重（限定子集）；区分矩收益、权重收益、bank插值损失与pilot失配。 D3：使用固定真实J检查第6.2节广义特征值界；再用实际pilot J,g计算响应/曲率。保存同图自适应项w^T epsilon的经验均值与w^T R的均值，明确二者有交叉依赖。对权重状态切换分层，不假定Taylor全域有效。 D4：固定真实theta的Oracle线性、平移盒QP、非线性拟合，以及实际graph-only估计；对各真实b统计负值、近零、边界、截断偏差。正式null检测尚未启动，报告b\>公开阈值概率仅作估计诊断。 D5：同一固定目标的多初值与剖面一致性、最终KKT、近最优b跨度、积分阶数误差、运行成本。必要时增加“真实附近初值”Oracle但禁止用其修补部署输出。 D6：两步GMM再刷新一次作为受控开发敏感性（限主场景前10图）；不得根据同图真值挑步数，不将不同W目标差作全局单调性证据。 D7：在两个n强异质主场景前10图对R32/64/128、bank节点间距及单元边界做有限诊断；不能在评价后重选R/m。对均匀背景特别检查v≈0的数值稳定及EXT3退步。若开发发现EXT3仅强异质有益，不设计第三个根据真tau切换的模型。

## 14\. S2e：冻结 graph-only pipeline 的独立内部验证

S2d完成并单独审查后，才运行。冻结候选数最多2、所有方法/参数/seed/bank/初始化、主终点、公共域与失败回退。冻结代码、配置、校准bank及结果hash。主EVAL2与DEV、S1、bank随机命名空间隔离；不使用其真值选择方法、阈值、停止预算。独立图应为相同GEN-IID法则，不能把各方法、bootstrap或重复bank视为新增独立图。

建议核心矩阵：n100/300 × tau0/.5/1.5 × b0/1，每条件100图（1200图）；优先强异质4场景及均匀/弱异质阳性4场景，余场景按固定数量完成。边界子矩阵强异质b∈{3/n,.1,.5}（重复点去重）每条件60图。若资源不允许，预注册降至固定数量或暂停，不能依据主结果选择继续/停止。n、a生成设定固定，实际估计不使用真a。另预先指定少量未在S2d网格中的a=3/7,tau=1,b=.25或2作为插值泛化探索，每n20图，不替代主终点、不称模型失配。独立确认前不得查看评价真值。

主对比：N2 EXT5-FGMM vs B1同求解器RE3，强异质b=1的两个n；B0历史RE3并列。主要风险为b MAE，次要为MSE/RMSE；两个主场景使用共享整图配对bootstrap 2000次，97.5%双侧区间（Bonferroni两个主终点），绝对MAE差与比值均报告。N1及B3、B2等为次要机制比较。若开发放弃N2，则不能把N1事后替换为原主要成功；需新预注册与独立验证。

null：报告mean b、MAE(等于mean b)、RMSE、median、p90、P(b\>0.1)、P(b\<=1e-8)、精确零与活跃边界/KKT。阈值.1是估计风险诊断而不是显著性检验或真实高阶存在判据。 低阳性：报告bias、MAE、RMSE、近零率、估计分位数、lambda3=nb/3、真实N3为0比例。保留N3=0的阳性生成图，它们是统计任务的一部分；不可将真实有事件图筛出成为主数据。可按N3=0/正分层作为辅助。真实b不是每张图的实现强度3N3/n，两种目标误差分开报告。 均匀/弱异质：报告N1/N2相对B1的误差差，任何明显退步均保留。不能使用真实tau作为gate切换方法。 背景：a、c、v、tau的bias/MAE/RMSE；零背景面或v不可辨识时标记未定义，不用填0；若后续影响rho估计，先报告总体a、参数风险，不把Oracle节点效应作为部署输出。 失败：所有计划图的状态，失败率、回退率、有限结果覆盖率；主方法预先定义合法回退（EXT5-\>pilot-\>共同RE3若前者无合法结果，EXT3-\>共同RE3），完整pipeline含回退计入风险；仍无合法结果时报告失败及按公共b范围的最坏/最好损失敏感性，不只对共同成功子集宣称改善。共同成功子集仅辅助，必须报告分母。 独立bank不确定性：关键两场景预先指定一套额外独立bank种子，对同一固定评价图比较实际风险，条件于bank的主CI不包含bank随机性；重复bank属于相关配对而非新图。若预算不足，明确不确定性。若完整方法在不同bank中效果冲突，不作普适结论。

## 15\. 关键评价指标与阶段门槛

这些是建议的、事前冻结的研究开发阈值，不是数学保证或已有结果。所有修改需先于相应确认数据生成并保留历史。

Gate A 数学与软件：第10节核心数学/数值/权限验证通过；任意实质错误、真值泄漏、严重积分不一致即暂停。 Gate B 几何：主强异质区域的总体矩可用合法根复现；报告全部多根/近碰撞、剖面失效、均匀和零边界。若无法找到真值根或分离目标，先修复/限制可辨识区域。网格搜索不能宣称全局认证。 Gate C Oracle转化：第12节有实际非线性改善证据或有明确定量机制解释；若两主场景均未改善，不能跳过直接进入大规模graph-only验证。 Gate D 可部署性：开发中无泄漏、可重复、有效权重/回退、错误原因清楚；建议至少95%图有合法输出且无严重持续KKT或求积矛盾；失败率及优化状态单独报。若预算不足或新算法主要依赖回退，先停止。 Gate E 独立性能：

- N2 vs B1两强异质主场景至少一处b MAE点估计下降\>=20%，配对97.5%区间的MAE差上端\<0；另一处不能明显退步（建议MAE比\>1.10为警报，结合区间解释）。同时与B0比较，不允许收益仅来自弱化基线。  
- MSE/RMSE同向为支持；若MAE改善但大误差尾部导致MSE显著恶化，不能宣称整体通过。  
- null的b MAE相较B1增加超过0.05，或P(b\>0.1)增加超过5个百分点，列安全性/误报风险警报；优先报告配对区间和绝对量。可设非劣效界为上端\<=相应界，但若样本不足区间宽则判不确定而非通过。低阳性另检查近零偏差。  
- 均匀/弱异质场景MAE比\>1.2警报，基线接近0时用绝对差避免比值爆炸。不得声称普适改善。背景a MAE严重恶化（建议增加\>0.3平均度为警报）需要分析，即使b改善。  
- 失败/回退与资源成本必须完整；无合法输出的最坏损失敏感性不支持时不通过。建议主要支持不仅出现在共同成功子集。  
- S2e的CI条件于冻结bank和实现，不能声称全面独立论文确认。主门槛未满足则停止扩张，优先修复原因；探索性结果不得替换主终点。

结论分类：A/B失败→数学/几何修复；C失败→局部信息转化问题；C支持D失败→pilot/权重/工程问题；D通过E不支持→有限样本实际风险不足，可能需要重新设计估计决策或更强观测，不增加矩以寻找有利结果；E支持且null及背景风险可接受→建议单独S3研究条件检验与之后S5结构恢复。即使E通过也不得自动启动。参数估计成功不是具体超边恢复成功。

## 16\. 实验输出、代码接口与实施顺序

建议新增路径（按现有架构可调整，必须记录理由）： src/ihr/stage4\_s2\_geometry.py src/ihr/stage4\_s2\_population.py src/ihr/stage4\_s2\_solver.py src/ihr/stage4\_s2\_bank.py src/ihr/stage4\_s2\_estimators.py src/ihr/stage4\_s2\_diagnostics.py src/ihr/stage4\_s2\_experiments.py tests/test\_stage4\_s2\_geometry.py tests/test\_stage4\_s2\_population.py tests/test\_stage4\_s2\_solver.py tests/test\_stage4\_s2\_bank.py tests/test\_stage4\_s2\_isolation.py configs/stage4/s2a\_validation.yaml configs/stage4/s2b\_geometry.yaml configs/stage4/s2c\_oracle.yaml configs/stage4/s2d\_development.yaml configs/stage4/s2e\_holdout.yaml reports/stage4/s2/preregistration.md reports/stage4/s2/theory\_audit.md reports/stage4/s2/development\_report.md reports/stage4/s2/gate\_decision.json

接口伪代码： population\_selected\_moments(n, theta\_c\_v\_b, moment\_set, Q, jacobian=True) solve\_alpha\_given\_projected\_mean(n, mu, v, b, public\_bounds) absence\_feasibility\_bounds(n, mu, A\_by\_m) profile\_ext3\_exact\_roots(observed\_moments, public\_config) profile\_fixed\_objective(observed\_moments, frozen\_weight, public\_config) solve\_box\_minimum\_distance(observed\_moments, weight, starts, public\_config) solve\_local\_constrained\_quadratic(J, W, residual, box\_or\_cone) build\_or\_lookup\_calibration\_node(n, public\_sim\_theta, cal\_seed, config) lookup\_pilot\_covariance(pilot, n, bank, public\_config, graph\_hash) fit\_ext3(graph, public\_config, rng) fit\_ext5(graph, public\_config, frozen\_bank, rng) diagnose\_oracle\_nonlinear(graph, true\_theta, independent\_reference, public\_config) evaluate\_frozen\_pipeline(graph\_records, frozen\_public\_config, bank, oracle\_labels\_separate)

主估计接口不接受真值对象；ORACLE和EVAL分模块。发布前增加同G不同潜态H的严格输出一致性测试，确保实际估计不依赖truth hash。模拟bank seed依赖公开参数/固定role而非真值场景名。主评价seed使用固定 master、stable scenario hash、role、replicate；校准/开发/评价明确隔离。旧结果原字节保存；新run ID绑定源码/配置/seed，manifest列逐文件SHA256，原始G/H/X/拟合和权重记录可复现。失败不可覆盖。

结果文件建议：

- geometry\_grid.csv：n,c,v,b,a,moment\_set,Q,values,J,scaled\_singular\_values,feasibility\_status,profile\_derivative,root\_count,root\_spread,near\_collision\_id,solve\_status。  
- profile\_branches.json.gz：各b网格、v/alpha根、残差、目标/响应、边界、近最优集合、细化状态。  
- bank\_nodes.json/npz：公开模拟theta、seed/hash、样本量、X/N3、raw/working covariance、谱、节点成本；工作矩阵性质标签。  
- pilot\_rows.csv：graph\_hash,method,pilot\_c/v/b/a,pilot\_status,starts,near\_root\_spread。  
- fit\_rows.csv：graph\_hash,method,role,estimate,weights\_hash,calibration\_hash,anchor,pilot,objective,KKT,quadrature\_delta,iterations,wall,bank\_calls,status,boundary,weak\_id,fallback。  
- oracle\_diagnostics.csv：固定true anchor、线性/切锥/非线性解、误差分解交叉项、失配谱、pilot自适应项（仅EVAL/ORACLE）。  
- paired\_risk.csv：scenario,method,baseline,planned/defined/failed,R,MAE,RMSE,bias,paired\_difference,ratio,CI,near\_zero,false\_positive\_diagnostic,background\_error。  
- 全部预注册、数值验证、资源/归档与测试日志；若因时间跳过，记录planned/not\_run及理由。

图表： F1 参数→矩映射、剖面分支、近碰撞与J最小奇异值； F2 总体反演误差及边界； F3 Oracle线性、QP、非线性与graph-only风险分解； F4 pilot误差和权重失配谱； F5 主要独立b MAE、RMSE、配对CI及回退； F6 null/小阳性分布、近零率与偏差； F7 背景参数误差与目标残差； F8 资源、bank校准样本数和插值敏感性。 统一区分历史、DEV、EVAL2、ORACLE；不只画强异质成功条件。

执行顺序：

1. 固定版本及协议；S2a数学和回归。  
2. S2b总体几何及历史有限诊断；Gate B判断。  
3. S2c Oracle非线性反演；Gate C判断，提交报告。  
4. 若A–C通过，小规模S2d开发，冻结主方法和所有规则；提交Gate D。  
5. 单独授权S2e独立评价，不在同一评价数据上迭代修复；Gate E。  
6. 汇报H1–H6支持/不支持/不确定/未验证、每阶段实际样本数和失败、下一步建议。S3–S6禁止自动执行。

## 17\. 研究路线与后续结构恢复的关系

本阶段主要目标是总体参数theta估计，不是单条超边恢复。即使b准确，也只得到均匀三元先验pi=b/K\_n及背景随机效应总体分布；实际单图每个节点的U仍未知。后续从总体theta到结构后验还要处理 ${}$ P(Z,D,U\\mid G,\\widehat\\theta) ${}$ 中的背景不确定性、投影非唯一性以及候选之间共享普通边的耦合。不能把总体平均rho直接当成每条边的真实rho，也不能把先验概率准确等同于超边AP/F1准确。未来S5需要独立研究边际后验、节点效应积分与参数不确定性传播，比较Oracle theta、估计theta和真实rho对照。S2不实现这些扩展；先确保真实可部署的参数估计获益。

## 18\. 文献定位及研究真实性

基础文献（本轮检索核对入口；尚非全文系统综述，不能证明本研究原创性）：

1. Hansen, L. P. (1982). Large Sample Properties of Generalized Method of Moments Estimators. Econometrica 50(4), 1029–1054. [https\://larspeterhansen.org/lph\_research/large-sample-properties-of-generalized-method-of-moments-estimators/](https://larspeterhansen.org/lph_research/large-sample-properties-of-generalized-method-of-moments-estimators/)  
2. Stock, J. H., Wright, J. H. (2000). GMM with Weak Identification. Econometrica 68(5), 1055–1096. [https\://doi.org/10.1111/1468-0262.00151](https://doi.org/10.1111/1468-0262.00151)  
3. Chandrasekhar, A. G., Jackson, M. O. (2025). A Network Formation Model Based on Subgraphs. Review of Economic Studies 92(6), 3741–3787. [https\://academic.oup.com/restud/article-abstract/92/6/3741/8045881](https://academic.oup.com/restud/article-abstract/92/6/3741/8045881) ; [https\://arxiv.org/abs/1611.07658](https://arxiv.org/abs/1611.07658)  
4. Young, J.-G., Petri, G., Peixoto, T. P. (2021). Hypergraph Reconstruction from Network Data. [https\://doi.org/10.1038/s42005-021-00637-w](https://doi.org/10.1038/s42005-021-00637-w)  
5. Wang & Kleinberg (2024). From Graphs to Hypergraphs: Hypergraph Projection and its Reconstruction. [https\://arxiv.org/abs/2401.08519](https://arxiv.org/abs/2401.08519)  
6. Bresler et al. (2025). Partial and Exact Recovery of a Random Hypergraph from its Graph Projection. [https\://proceedings.mlr.press/v291/bresler25a.html](https://proceedings.mlr.press/v291/bresler25a.html)  
7. Louis (1982). Finding the Observed Information Matrix When Using the EM Algorithm. [https\://doi.org/10.1111/j.2517-6161.1982.tb01203.x](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x)

条目1–3为S2的直接基础；其余继承之前协议。GMM最优权重、弱识别、切锥、Gaussian heat identity及Schur代数均是已有一般数学工具，不宣称原创。针对本模型的精确缺边矩可行域、均匀闭式反演、消元剖面、真实加权质量峰值、协方差失配及同图pilot误差机制，是本协议待核验的具体应用推导。其理论正确性、有限样本效益、论文原创性是不同问题。

本协议没有执行新代码或S2实验，没有保证下一轮改善。研究价值取决于能否从S1的明确局部信息证据建立可靠graph-only估计；若结果否定该路线，应保留并解释，而非追求预定成功。

# END OF S2 PROTOCOL