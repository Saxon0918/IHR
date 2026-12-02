# IHR Stage 4 — S1 Research and Implementation Protocol

# 有限样本信息验证、潜在事件协方差分解与零边界统计研究

版本：S1-protocol 1.0（待执行、待预注册） 基准：IHR 0.5.0，main commit 153f57c4f598a8fd2764d5a821a38b858adc1ec8 仓库：[https\://github.com/Saxon0918/IHR](https://github.com/Saxon0918/IHR) 性质：供开发大模型进行数学核验、最小代码开发、独立模拟及阶段决策的执行协议。 本协议补充而不覆盖 Stage4 原协议。S0 已通过；S1 尚未执行。不得将本文推导、建议阈值或预期效果写为已有实验结果。

---

## 0\. 研究目标及禁止事项

核心问题不是“如何让某个模型指标更好”，而是“单张静态投影图中，哪些统计量能够可靠分离二元背景与三元生成机制，所声称的统计信息是否真实，以及这些信息能否支持下一步可部署估计”。

本阶段仅研究独立二元 Logistic-Gaussian 随机效应与独立均匀三元超边的无噪声 OR 投影（GEN-IID）。保持 n=100/300 为主体，不扩展到大规模真实数据、四元以上、量子、GNN。GEN-CAL 等失配属于之后 S4，不得用其验证 IID 公式。

首次执行本文件只到 S1a 数学审计、S1b 独立协方差、S1c 固定对比验证与 S1d 边界诊断；如通过可按本文件明确门槛进行有限 S1e 历史估计器误差分析。不得自动启动 S2 新非线性 GMM 性能矩阵、S3 大规模条件检验、S5 结构重建或 S6 确认。先输出阶段报告与授权建议。

严格禁止：

- 使用目标图真实参数、节点效应、真实超边数量或真实标签作为普通估计器的输入。  
- 将独立模拟校准中的真值合法使用与实际目标图真值泄漏混为一谈。  
- 把同一校准样本上的最小方差视作独立评价方差。  
- 将超出理论上限的信息量通过截断、ridge 或 PSD 投影强行修成正确值，再宣称验证通过。  
- 仅增加节点规模、随机种子、矩数量以寻找有利结果。  
- 根据评价集选择 m、协方差收缩强度、统计量集合、优化初值或改变成功标准。  
- 将局部信息、加权质量占比、条件检验拒绝率分别解释为参数准确率、超边 Precision 或真实高阶存在证明。  
- 覆盖 Stage1–4 历史文件或删除失败结果。

## 1\. S0 已有证据、问题与假设

固定提交证据（阅读实际文件，不依据本文件数字盲目开发）：

- [https\://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/development\_report.md](https://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/development_report.md)  
- [https\://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/information\_summary.csv](https://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/information_summary.csv)  
- [https\://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/mass\_summary.csv](https://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/mass_summary.csv)  
- [https\://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/theory\_audit.md](https://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/theory_audit.md)  
- [https\://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/gate\_decision.json](https://github.com/Saxon0918/IHR/blob/153f57c4f598a8fd2764d5a821a38b858adc1ec8/reports/stage4/gate_decision.json)

S0 仓库报告484项测试通过；13个独立离散参考设置，最大概率误差1.071e-12；Gaussian Q64–128缩放矩差最大1.462e-12，梯度差最大1.506e-10；复用260张历史图（200 IID、60 CAL），每条件20图。新独立性能图0、新拟合 Stage4 估计器0、S1–S6未执行。这里引用仓库结果，不代表本协议作者再次运行全部测试。

### 1.1 背景抑制成立，但真实质量损失明显

GEN-IID、tau=1.5、b=1，历史跨图质量总和统计：

| n | m | 真实质量保留 | false/true 质量比 |
| :---- | ----: | ----: | ----: |
| 100 | 0 | 1 | 8.7259 |
| 100 | 5 | .4011 | 1.9763 |
| 100 | 10 | .1901 | .6249 |
| 100 | 19 | .0631 | .1303 |
| 300 | 0 | 1 | 6.9333 |
| 300 | 15 | .4135 | .5965 |
| 300 | 30 | .2049 | .1405 |
| 300 | 59 | .0664 | .02720 |

n300、m30 加权真实质量占比约87.68%，但仅保留20.49%真实质量；m59 占比约97.35%，仅保留6.64%。这些不是离散超边预测准确率。均匀背景下 n300、m30 加权占比仅从64.46%到65.47%。说明该机制针对异质背景，不能预设普遍优势。

### 1.2 局部信息很有希望，但具体倍数不可靠

| 统计集合 | n100 强异质 b=1 的 I/I\_RE3 | n300 强异质 b=1 |
| :---- | ----: | ----: |
| RE4 | 4.062 | 8.775 |
| ABS3 | 4.283 | 9.562 |
| EXT3-C10 | 3.892 | 23.100 |
| EXT5-C05 | 4.330 | 23.909 |
| EXT5-C10 | 4.352 | 30.404 |
| EXT5-C20 | 5.972 | 20.756 |

n300 EXT5-C10 历史200次整图配对 bootstrap 比值2.5%–97.5%分位为\[5.204,166.617\]。它们是描述性分位数，不是独立确认区间。真实协方差并未已知；仅总体参数和导数为 Oracle。

n300 强异质 null：RE3 信息1.4074，EXT5-C20 信息561428.996（约398922倍）。C20历史均值.001040，SD .000602；5维标准化协方差最小特征值约2.29e-9、条件数约3.13e8，9维整体数值秩8。需要区分真实敏感性、病态方向及尾部样本不足。

### 1.3 本次审查新增的理论警报

在 n300,b=1，完整潜在数据的信息上限100.002245。S0的42条 IID 阳性信息记录中有5条超过：

| tau | 集合 | 经验信息 |
| ----: | :---- | ----: |
| 0 | EXT3-C10 | 138.4365 |
| 0 | EXT5-C05 | 133.0103 |
| 0 | EXT5-C10 | 141.7864 |
| 0 | EXT5-C20 | 132.6416 |
| 1.5 | EXT5-C10 | 114.9111 |

这不是证明原理论不成立，也不是证明样本协方差代码必然错误；真实协方差必须满足上界，而有限样本插件估计不保证满足。S1 必须独立检查这个问题。

### 1.4 研究假设（均待验证）

H1：历史强异质信息高估部分来自协方差逆及同样本优化，独立固定对比的方差收益仍可能存在。 H2：真实三元数量随机性是阳性方差不可去除的一部分；显式分解可提供更可靠的协方差诊断。 H3：零边界高信息包含真实的局部可分辨性，但从零点向阳性移动时方差与分布迅速变化，不能用零点方差预测一般阳性风险。 H4：缺边矩改善背景信息、加权三角形改善高阶分离；必须通过嵌套消融与独立评价验证，不能只比较非嵌套集合。 H5：若高阶信号的局部线性收益稳定，但实际参数反演仍差，则优先处理非线性、边界与模型失配；若独立收益本身不成立，停止复杂化估计器。

## 2\. 统一模型、参数和数据权限

节点 V={0,...,n-1}；U\_i iid N(0,tau²)，条件于 U： ${}$ D\_{ij}\\sim Bern(\\rho\_{ij}),\\quad \\rho\_{ij}=\\sigma(\\alpha+U\_i+U\_j). ${}$ 所有 D 条件独立。三元候选数 M\_3=C(n,3)，K\_n=C(n-1,2)， ${}$ Z\_e\\sim Bern(\\pi),\\quad \\pi=b/K\_n,\\quad q=1-\\pi,\\quad G\_a=1\[D\_a+\\sum\_{e\\supset a}Z\_e\>0\]. ${}$ Z 独立于 U,D。b 是每节点期望三元参与数，E N\_3=nb/3，N\_3=sum\_e Z\_e。n\>=3，0\<=b\<=K\_n。

GEN-IID: 先固定 tau 与目标总体平均二元度 a\_n=5，通过 (n-1)E rho=a\_n 求 alpha；再抽取每张网络的 U。严禁逐图重新校准 alpha 作为 IID。对 b 扫描保持同一 alpha,tau；求偏导时 alpha,tau,b 是独立坐标，不把 a\_n 固定约束误作 nuisance 导数。内部可用 c=alpha+log(n-1)，tau=0 时使用 v=tau² 单侧导数。v 与 lognormal 权重方差不同。

观测九维向量（沿用 S0 顺序）： ${}$ X=(\\mu,f\_2,t,f\_3,A\_{10},A\_{30},C\_{05},C\_{10},C\_{20})^T. ${}$ 下标10/30/05/20表示标记比例百分数而非固定 m；A 按 n-1、C 按 n-3 半进位取整。n100 A=(10,30)、C=(5,10,19)；n300 A=(30,90)、C=(15,30,59)。mu=2M/n，f\_k=n^{-1}sum\_i(d\_i)*k，t=3T/n。 ${}$ \\widehat A\_m=\\frac1n\\sum\_i\\frac{\\binom{n-1-d\_i}{m}}{\\binom{n-1}m},\\quad \\widehat C\_m=\\frac3n\\sum*{e\\in\\mathcal C\_3(G)}\\frac{\\binom{n-3-L\_e}m}{\\binom{n-3}m}. ${}$ 定义总体矩 g(theta)=E X，J=∂g/∂theta^T，Sigma=Cov(X)。固定行尺度 D\_s=diag(7,70,5,1000,1,1,5,5,5)，标准化 X\_s=D\_s^{-1}X。所有谱检验使用明确的同一坐标；最终 b 方差返回原始参数单位。

三个权限层：

1. Graph-only: 只允许 G、public\_config、rng；不得传入目标真值。  
2. SIM-CAL: 独立生成模拟图，可用已知模拟 theta、N3、U、D 和 Z 进行协方差及导数核验；输出冻结统计权重，不接触独立评价图真值。  
3. EVAL/ORACLE: 评价或明确的机制诊断，可用目标真值；输出标注 Oracle，不能当成部署性能。

S1 固定真值参数处的局部对比属于 Oracle 诊断；不是在真实未知图上估计 b 的完整方法。

## 3\. 理论一：完整潜在信息上限与缺失信息分解

### 3.1 完整数据 score

对固定背景、0\<b\<K\_n： ${}$ N\_3\\sim Bin(M\_3,\\pi),\\qquad S\_b=\\partial\_b\\log P(Z\|b)=\\frac{N\_3-nb/3}{bq}. ${}$ ${}$ I\_c=E\[S\_b^2\]=\\frac{n}{3bq},\\qquad B^*\=\\frac{3N\_3}{n},\\quad E B^*\=b,\\quad V\_c=Var(B^\*)=\\frac{3bq}{n}=\\frac1{I\_c}. ${}$

因为 U,D 的分布不含 b，完整 score 只依赖 N3。对固定图统计 X，可交换有限潜态关于 b 的求导与期望（X在固定n有界）： ${}$ j\_b=\\partial\_b E X=Cov(X,S\_b),\\qquad Cov(X,B^\*)=V\_c j\_b. ${}$

于是联合协方差的 Schur 补给出： ${}$ \\boxed{\\Sigma-V\_c j\_bj\_b^T\\succeq0.} ${}$ 对任意满足 w^T j\_b=1 的固定对比，有 Var(w^T X)\>=V\_c。加入 nuisance 正交约束只会缩小可行集合，故真实局部矩信息 I\_b^mom\<=I\_c。

这不是任意有偏或非线性估计器的 MSE 下界；不适用于 b=0 或 b=K\_n 的常规 score 公式。对 tau=0 的单侧 nuisance 方向仍可检验 b 内部点的单位响应不等式，不把所有参数当作正则内部点。

### 3.2 观测完整图的更强解释

Fisher 恒等式（内部 b）： ${}$ S\_b^{obs}(G)=E\[S\_b\|G\] \=\\frac{E\[N\_3\|G\]-nb/3}{bq}. ${}$ 全方差： ${}$ I\_{obs}=Var(E\[S\_b\|G\])=I\_c-E\[Var(S\_b\|G)\]. ${}$ 因此 ${}$ 0\\le I\_b^{mom}\\le j\_b^T\\Sigma^{-1}j\_b\\le I\_{obs}\\le I\_c ${}$ （Sigma正定、有关对比可辨识；已知 nuisance 的中间量；I\_obs 是背景已知参数但 U,D,Z 未观测的图分布信息）。等号要求相应充分信息或 score 能被统计线性组合表达；不预设成立。I\_c 与 I\_obs 差值量化投影造成的 b 信息损失。不要把完整图 Fisher 信息与对单条真实超边的恢复概率混为一谈。

有限小图可精确枚举 P(G)、P(G,N3) 验证上述链；不要求 n100/300 求完整图后验。文献基础：Louis (1982) 缺失信息与观测信息；本文专门代入独立 Bernoulli 三元生成模型。一般恒等式不是原创。

### 3.3 可执行上界审核

对每个内部 b 场景、每个统计集合：

- I\_c、I\_hat、I\_hat/I\_c、预测 SD=sqrt(1/I\_hat)、完整数据 SD=sqrt(V\_c)。  
- raw covariance 的最小特征值、数值秩、条件数。  
- H\_s=D\_s^{-1}(Sigma\_hat \- V\_c j\_b j\_b^T)D\_s^{-1}。  
- min eig(H\_s)及 relative\_negative=max(0,-min\_eig)/max(\|\|Sigma\_hat\_s\|\|\_2, tiny)。  
- 另检查无 nuisance 的 I\_known=j\_b^T Sigma\_hat^{-1} j\_b；它也是完整上界的必要检查，比仅看调整后 I 更敏感。  
- 用独立整图重抽样显示估计波动；不要要求每次有限样本估计严格满足理论，也不删除违反记录。

必须同时报告最小特征值及其尺度、校准规模、独立方差与抽样不确定性。PSD投影或截断只能单列工作近似，不能作为数学验证通过的证据。

## 4\. 理论二：潜在三元数量分解——有理论依据的协方差改进

### 4.1 精确线性分解

令 ${}$ R=X-g(\\theta)-j\_b(B^*\-b). ${}$ 由上节恒等式： ${}$ E R=0,\\quad Cov(R,B^*)=0,\\quad \\boxed{\\Sigma=Cov(R)+V\_c j\_bj\_b^T.} ${}$ 这是当前内部 b 模型下精确恒等式，不要求正态、线性条件均值或独立 R,B\*。它将不可避免的完整三元数量线性随机性与剩余结构/背景波动分开。

固定 w，若 w^T j\_b=1： ${}$ Var(w^T X)=V\_c+Var(w^T R). ${}$ 故在理论最优对比中，真实事件数量波动 V\_c 是公共项；优化能够减少的是剩余方差，而不能消除 V\_c。

注意：Cov(R) 可能奇异；若存在零剩余方差方向，按秩与可行约束处理；不声称 R 与 B\* 独立。该分解不是图内可观察的控制变量，目标图 N3 未知。

### 4.2 模拟协方差估计器 CF-COV

独立模拟训练集含 (X\_r,N3\_r)，在固定真实模拟参数下使用已审核的解析 j\_b： ${}$ R'\_r=X\_r-j\_b B^\**r,\\qquad \\widehat\\Sigma*{CF}=\\widehat{Cov}(R')+V\_cj\_bj\_b^T. ${}$ 不需要真实 g 即可计算中心化样本协方差。固定准确 J 且样本 iid 时，以R-1作分母，该估计器对 Sigma 无偏。它按构造满足完整数据 PSD 必要条件，不能把构造性质当作独立证据。对 j\_b 精度、生成模型正确性及独立评价必须另测。

它是否比 raw sample covariance 方差更小并未得到一般证明；可能增加某些矩阵元素噪声，必须对照。禁止从目标图提取真实 N3。未来可在 pilot 参数下生成模拟潜在超图得到 CF-COV，但本阶段仅以 Oracle 模拟比较，pilot 失配及两步估计风险留 S2。

如果要正则化剩余协方差，使用 ${}$ S\_{R,\\lambda}=(1-\\lambda)S\_R+\\lambda,diag(S\_R)+\\epsilon I ${}$ 于标准化坐标，再加标准化 V\_c j\_bj\_b^T。此工作矩阵通常有偏，单独命名 CF-SHRINK。raw、raw shrinkage、CF、CF shrinkage 都必须记录，不能将正则化后的矩阵当作真实协方差。

### 4.3 把信息优势转换为剩余误差改善

对固定局部对比定义： ${}$ V\_{excess}=Var(w^T X)-V\_c,\\quad \\eta\_{eff}=V\_c/Var(w^T X)\\in(0,1\]. ${}$ V\_excess 可用模拟残差 w^T R 的样本方差直接估计；效率用独立评价方差估计时可能偶然大于1，需报告不确定性，不截断伪装。主要报告绝对方差及剩余方差差异；当 RE3 的剩余方差接近0时不计算不稳定比值。不要将这两个量叫做实际非线性估计器风险。

## 5\. 理论三：精确的零点单侧 score 与独立插入验证

b=0 时常规完整数据 score 奇异，因为在 null 下 N3 恒0，不能用 N3/(bq) 公式。然而普通图在有限 alpha、tau 的 Logistic 背景下对所有简单图具有正概率，投影后的 b 方向右导数可以直接推导。

### 5.1 单三元插入的分布

固定 U，纯二元图 D 的独立边概率 rho\_a∈(0,1)。记 P0(G\|U)；令 D^e=D OR clique(e)。若 G 不包含候选三角形 e，P\_e(G\|U)=0。若 G 包含 e，则内部三条二元边可为任意状态，外部边分布不变： ${}$ \\frac{P\_e(G\|U)}{P\_0(G\|U)} \=\\frac{1\[e\\in\\mathcal C\_3(G)\]}{\\prod\_{a\\subset e,\|a\|=2}\\rho\_a}. ${}$ 因为每个 Z\_e 的概率为 b/K\_n，有限候选独立 Bernoulli 的乘积对 b 的右导数在0处只有单次插入贡献： ${}$ \\partial\_{b+}P\_b(G\|U)\|*0 \=\\frac1{K\_n}\\sum\_e\[P\_e(G\|U)-P\_0(G\|U)\]. ${}$ 所以条件于 U 的观测图 null score 为 ${}$ \\boxed{S*{0,U}(G)=\\frac1{K\_n}\\left\[\\sum\_{e\\in\\mathcal C\_3(G)}\\prod\_{a\\subset e}\\rho\_a^{-1}-M\_3\\right\].} ${}$ E\_0\[S\_{0,U}\|U\]=0。若 U 未观测，真正的边际 null score 是 E\_0\[S\_{0,U}(G)\|G\]，不能将真实 U 输入 graph-only 方法。

对固定统计 X： ${}$ j\_b(0)=Cov\_0(X,S\_{0,U})=\\frac{M\_3}{K\_n}E\_{U,D,e}\[X(D^e)-X(D)\] \=\\frac n3 E\[X(D^e)-X(D)\] ${}$ 其中 e 在全部 M3 三元组均匀独立抽取。插入时保留 D，原有边只 OR，不重新采样背景。

这给出独立的有限差分以外的导数核验，以及不需要稀有正 b 网络才能观察信号的配对 Monte Carlo。它不是基于观测图的估计器，属于模拟诊断。

### 5.2 null score 的条件二阶矩（新的上界）

定义 Y\_e=1\[e是三角形\]/prod\_{a⊂e}rho\_a。固定 U 时 E Y\_e=1。二元边独立，两个不同三角形若不共享边（可共享一个节点）则条件独立；若恰共享一条边 a，E Y\_eY\_f=1/rho\_a；相同 e 的 E Y\_e²=1/prod rho\_a。故 ${}$ \\boxed{ I\_{0,U}=\\frac1{K\_n^2}\\left\[\\sum\_e\\left(\\frac1{\\prod\_{a\\subset e}\\rho\_a}-1\\right)+ (n-2)(n-3)\\sum\_a(\\rho\_a^{-1}-1)\\right\]. } ${}$ 第二项使用有序不同三角形对数：每对节点 a 在 n-2 个三元组内，选择有序不同第三节点 (n-2)(n-3)。第一项为 e=f，不重复。条件均值零，所以 Var\_0(S\_{0,U})=E\_U I\_{0,U}。未知 U 的边际 score 方差不超过该值。于是 null 右方向也有有限上界： ${}$ \\boxed{\\Sigma\_0-j\_b(0)j\_b(0)^T/E\_U I\_{0,U}\\succeq0} ${}$ 若上界正、有限且背景全支持。该边界上界是对单侧单位响应线性对比的 Cauchy–Schwarz 关系，不是双侧正则 Cramer–Rao 定理。对于 alpha=-∞、+∞ 等退化支持，不能使用逆 rho 公式；分别核验概率多项式。

### 5.3 Gaussian 背景下 null 上界的解析计算

在 logistic 模型 rho^{-1}=1+exp(-alpha-U\_i-U\_j)。设 ${}$ A=e^{-\\alpha},\\quad v=\\tau^2. ${}$ E(rho^{-1}-1)=A exp(v)。三角形三条边的乘积展开：

- 一条指数项：3 A exp(v)。  
- 任意两条相邻边：中心效应系数2，其余各1，平方和6；共3 A² exp(3v)。  
- 三条边：三个节点系数均2，平方和12；A³ exp(6v)。 因此

$$
\boxed{
I_{0,U}^{upper}=\frac{ M_3[3A e^v+3A^2 e^{3v}+A^3 e^{6v}]+
\binom n2(n-2)(n-3)A e^v}{K_n^2}.
}
$$

&nbsp;

这里 upper=E\_U I\_{0,U}，是观察 U 与 G 时 b=0 的右 score 方差，通常大于只观察 G 的信息，尤其在强异质下可非常松。不能将其直接当成真实可用信息，也不能用其巨大值解释全部历史异常。用 log-sum-exp 计算，输出 log\_bound，避免溢出。先 n3/4 精确验证，tau=0 应退化到同质公式。所有新增公式需独立复核；本文件未运行该验证。

### 5.4 所有内部 b 的强制插入导数

对独立 Z，固定候选 e，抽取除 e 外的所有 Z 与 D，令 G^- 为不含 e 的投影，G^+=G^- OR clique(e)。Bernoulli 期望对共同 pi 的导数是所有坐标条件差之和。因此 ${}$ \\boxed{j\_b(b)=\\frac n3 E\[X(G^+)-X(G^-)\]} ${}$ 其中 e 均匀抽取；该式包括 b=0 右导数。不能简单在已包含 e 的 G 上插入再平均（会有 q 因子）；若直接抽取完整 Z，必须先删除 e 的贡献并保留其他超边对同一普通边的覆盖，不能直接删除 e 的三条普通边。实现可用覆盖计数或重新投影。

此导数用共同潜变量减少配对差的方差，是否降低全部分量方差需经验验证；一次背景抽取中多个 e 的差值相关，按整图 cluster 平均后计算标准误。S1a 以精确小图检查；S1b 抽样核验关键参数点。

## 6\. 理论四：零边界不是普通线性反演——按 N3 分层

### 6.1 为什么零点方差会迅速变化

定义 K=N3，p\_k(b)=Bin(M3,b/K\_n) 的质量；条件于 K=k，Z 是全部 M3 候选中的均匀 k 子集，与背景独立。若 alpha,tau,n 固定，则条件分布 X\|K=k 不依赖 b。

记 ${}$ \\mu\_k=E\[X\|K=k\],\\quad V\_k=Cov(X\|K=k). ${}$ 全期望/全协方差： ${}$ g(b)=\\sum\_{k=0}^{M\_3}p\_k(b)\\mu\_k, ${}$ ${}$ \\boxed{\\Sigma(b)=\\sum\_k p\_k(b)V\_k+\\sum\_k p\_k(b)(\\mu\_k-g)(\\mu\_k-g)^T.} ${}$ 第一项为相同事件数量内的网络结构/背景波动，第二项为不同事件数量带来的波动。这比第4节线性分解更完整，二者不矛盾。

令 c=M3/K\_n=n/3。在0右侧 p0'=−c,p1'=c,pk'=0(k\>=2)，因此 ${}$ j\_b(0)=c(\\mu\_1-\\mu\_0), ${}$ ${}$ \\boxed{\\Sigma'\_+(0)=c\\left\[V\_1-V\_0+(\\mu\_1-\\mu\_0)(\\mu\_1-\\mu\_0)^T\\right\].} ${}$ 导数的第一项可能为负，不能预设每个矩方差单调增加。第二项半正定且包含事件数量混合引起的额外波动。这就是解释 C20 在 b=0 低方差但 b\>0 可能迅速变大的具体数学机制。

注意：有限 n 下右导数精确；一阶近似只在足够小的 b（尤其 c b 小）下有意义。n 增加时同一个 b 代表更大事件期望，不能直接跨 n 比较零点邻域。

### 6.2 分层模拟方案 STRAT-COV

用固定 n、alpha,tau 生成各 k 条件下独立背景和均匀 k 个不同三元组。抽取应均匀不放回；禁止用固定 k 个相互独立抽取后简单去重而改变 k。可采用组合 rank/unrank 与均匀无放回整数抽样；小 n 与完整候选枚举核对。

优先使用期望事件数 lambda3=nb/3 作为边界横轴： ${}$ \\lambda\_3\\in{0,.1,.25,.5,1,2,5},\\quad b=3\\lambda\_3/n. ${}$ 另外保留原协议 b=.1,.25,.5,1 的固定强度点用于与历史连接，不需要为高 lambda3 使用大量固定 k 分层。

对 lambda3\<=5，用精确 Binomial survival function 选共同 k\_max，使所有目标尾概率 P(K\>k\_max)\<=1e-6；必须记录实际尾质量。可从0..k\_max 条件模拟，每层先100图，预算允许按独立 pilot 固定增加关键 k；同一分层库可复用计算多个 b，但不能当作独立 b 重复。

若仅保留 k\<=k\_max 并归一化权重，得到的是截断混合的矩，不是严格完整总体矩；固定 n 的高阶矩上界可能很大，尾概率小本身不保证矩误差小。优先增加尾层（K\>k\_max 条件分布，按精确条件二项采样 K）使混合完整，或显式记录截断与尾矩界并用直接 IID 模拟交叉检查。不得默默丢弃尾部。

有限分层样本估计： ${}$ \\hat g=\\sum\_k p\_k\\hat\\mu\_k,\\quad \\hat\\Sigma\_{plug}=\\sum\_k p\_k\\hat V\_k+\\sum\_k p\_k(\\hat\\mu\_k-\\hat g)(\\hat\\mu\_k-\\hat g)^T. ${}$ 独立各层、R\_k\>=2、样本均值与无偏协方差时，第二项对总体 between covariance 的额外均值噪声为 sum p\_k(1-p\_k)V\_k/R\_k；可据此构造 ${}$ \\boxed{\\hat\\Sigma\_{corr}=\\hat\\Sigma\_{plug}-\\sum\_k\\frac{p\_k(1-p\_k)}{R\_k}\\hat V\_k.} ${}$ 完整分层下它对 Sigma 无偏，但有限样本可能非PSD。原样保留，若不正定不能做主逆信息；plug-in 与 correction 都须报告。对带尾层方案将尾层作为一个额外分组，用相同公式。若分层均值由同背景配对跨 k 生成，校正须包含跨层协方差，不套独立公式；主分层库保持独立，配对插入只作导数核验。

### 6.3 边界检测不可逾越的限制

固定背景，P\_b=p0 P0+(1-p0)Q，p0=(1-b/K\_n)^{M3}。任意水平 delta 检验： ${}$ Power(b)\\le 1-(1-\\delta)p\_0. ${}$ 例如 n300,b=.01，E N3=1，约36.8%没有三元事件，level .05 最大功效约65.1%。因此不得用 null score 或 I(0) 声称能够检测任意小 b。S1 只报告该上界及候选固定统计的分布重叠，不把它当作实际条件检验功效。正式 S3 另行授权。

### 6.4 局部对比的实际邻域

在 theta0=(alpha,tau,b0) 冻结 w，使 w^T j\_b=1，w^T J\_eta=0，定义线性预测 ${}$ L(G)=b\_0+w^T(X-g(\\theta\_0)). ${}$ 在相同背景、不同 b 时，精确均值偏差为 ${}$ Bias\_b(L)=b\_0-b+w^T\[g(\\alpha,\\tau,b)-g(\\theta\_0)\]. ${}$ Var\_b(L)=w^T Sigma(b)w，MSE=Var+Bias²。利用解析 g 和独立 covariance 测试 b0=0 和 b0=1 的局部线性对比能适用多宽的 b 邻域。若有约束版本 max(0,L) 或 clip 到公开上限，应单列，经验评估其偏差与风险，不能继续套线性单位响应下界。对背景扰动 alpha±.1、tau±.1（tau合法）也记录真实非线性偏差；仅在开发选定的关键条件执行，不扩大矩阵。

## 7\. 理论五：局部信息的独立验证及统计量筛选

### 7.1 固定对比，而非重复样本内最优化

令 J=\[J\_eta,j\_b\]。约束 w^T J\_eta=0,w^T j\_b=1。用 Cholesky/SVD 实现 ${}$ r=j\_b-J\_\\eta(J\_\\eta^T S^{-1}J\_\\eta)^{-1}J\_\\eta^T S^{-1}j\_b,\\qquad w=\\frac{S^{-1}r}{r^T S^{-1}r}. ${}$ S 为校准工作协方差。主 raw 信息必须使用正定且数值满秩矩阵；病态状态保留，不能静默 pseudoinverse。主诊断既保留固定尺度 rcond=1e-10，也报告尺度不变的相关矩阵谱辅助理解。tau=0 使用 v 右导数。

校准冻结 w 后，独立评价 X'*r： ${}$ V*{cal}=w^T S\_{cal}w,\\qquad V\_{eval}=Var\_{eval}(w^T X'),\\qquad I\_{validated}=1/V\_{eval}. ${}$ V\_eval 是冻结对比在评价分布的方差估计，不一定等于该统计集合的最优真实方差；其倒数仅为实际对比信息估计。条件于校准数据，w固定，独立评价方差无偏；倒数通常有偏。不要将 1/V\_eval 直接称为无偏信息估计。报告 optimism=V\_eval/V\_cal，paired risk ratio=V\_eval(new)/V\_eval(RE3)，绝对方差差及 paired graph bootstrap 区间。

说明：对正定随机 S，逆矩阵的算子凸性及样本内最小化通常产生乐观风险；不能假定图统计服从正态并直接套 Wishart/Hartlap 修正作为真实结论。三矩恰好识别、满秩时 w 唯一，权重矩阵不能改变对比；额外矩才带来同样本选择风险。

### 7.2 统计集合（固定比例，不增加高阶矩）

沿用 S0 的7组： RE3=(mu,f2,t)；RE4=(mu,f2,t,f3)；ABS3=(mu,A10,t)；EXT3-C10=(mu,A10,C10)；EXT5-C05/C10/C20=(mu,A10,A30,t,Cx)。

新增仅为嵌套机制诊断，不是新拟合估计器： NEST-A=(RE3,A10)； NEST-C=(RE3,C10)； NEST-AC=(RE3,A10,C10)。 扩展可用 NEST-A 加 A30 仅在确认互补信息后。先比较 NEST-A 与 RE3，NEST-C 与 RE3，再 NEST-AC 与两者。不要把 ABS3/EXT3 这样的替换比较解释为 PSD 追加定理。

新增一维 Y 的残差信息： ${}$ s\_\\perp=Var(Y)-Cov(Y,X)\\Sigma^{-1}Cov(X,Y), ${}$ ${}$ d=(j\_Y-C^T\\Sigma^{-1}J)^T,\\quad C=Cov(X,Y). ${}$ 设 H=J^T Sigma^{-1}J 正定，且 s\_perp\>0，则 H\_new=H+dd^T/s\_perp。由 Sherman–Morrison： ${}$ V\_{b,new}=V\_{b,old}-\\frac{(e\_b^TH^{-1}d)^2}{s\_\\perp+d^TH^{-1}d}. ${}$ 严格改善须分子非零；若仅改善 nuisance 的无关方向，b 方差可不变。独立验证时理论最优关系不保证估计权重改善。对冗余、近零残差、正则化必须单列状态。

### 7.3 不把加权质量等同排序性能

固定 m\>0 时， ${}$ \\frac{w\_m(L+1)}{w\_m(L)}=\\frac{N-L-m}{N-L} ${}$ 在正权重范围内严格小于1。不同 m 对正权重候选的排序相同，零值/浮点 ties 例外。S1 不进行重复 AP 扫描；m 用于总体矩信息与信号保留，而非凭单一权重找到新排序。结构后验尚未开发验证。S0 的 Harris 不等式保持原假设，期望质量比下降不保证有限图 precision 或估计方差改善。

## 8\. 理论六：原 RE3 的误差分离与 Oracle

这一部分只允许复用历史估计器，不新增完整 GMM 拟合。令 theta\_hat 为历史约束优化解，e=X-g(theta0)，r\_fit=X-g(theta\_hat)。Taylor 余项 R\_T=g(theta\_hat)-g(theta0)-J delta，delta=theta\_hat-theta0： ${}$ e=J\\delta+R\_T+r\_{fit},\\qquad \\delta=J^{-1}e-J^{-1}(R\_T+r\_{fit}) ${}$ 当 J 方阵可逆。该分解是精确代数恒等式；将 R\_T 视作 O(\|\|delta\|\|²) 才需要局部 Hessian 界。若边界、多根或约束不可行，仍可计算代数残差（J可逆时），但不能解释为正则近似。记录 delta\_lin、非线性项、拟合残差项、误差交叉项，不能直接将它们的平方相加称为方差分解；MSE 中有交叉协方差。

Oracle 对照： O0 RE3 全未知，使用既有目标与公开约束； O1 固定真实 tau，只拟合 alpha,b； O2 固定真实 alpha，只拟合 tau,b； O3 固定真实 alpha,tau，只拟合 b。 同一图、同样矩及权重、相同合理优化预算，固定参数后属于过度识别，不能只解释为信息量变化。另报已知 nuisance 的局部对比信息（从 J 删列），区分目标函数和统计信息。

O4 真实完整 rho 已知，仅估计 b，使用单独条件矩诊断，不与 O0–O3 混为同目标。给定 rho，设 q=1-b/K\_n： ${}$ E\[\\mu\|U\]=\\frac2n\\sum\_a\[1-(1-\\rho\_a)q^{n-2}\], ${}$ ${}$ E\[t\|U\]=\\frac3n\\sum\_e\[\\pi+q\\prod\_{a\\subset e}(1-(1-\\rho\_a)q^{n-3})\]. ${}$ 可实现均值单矩反演与固定公开缩放的均值+三角形一维最小距离。小 n 精确验证，n100/300 三元组合分块计算，明确成本。若计算预算不支持 O4，保留未运行说明。O4不是完整后验，也不是贝叶斯最优重建上界。

所有估计记录拟合状态、边界、目标残差、初值、梯度、时间。S1e 只研究 RE3 失败机制，禁止根据其结果重新训练新方法。

## 9\. 工程准备 S1a：最小修复与数学验证

### 9.1 必须先核对的现有问题

1. stage4\_weighted\_triangles.py 中 R 计算先形成 D=1-rho 再 log(D)；极小 rho 时可能舍入为1。改为保留 \_pair\_background 返回的 logmissing：

$$R=-expm1(\log (1-\rho )+(N-m)\log (1-\pi )).$$

&nbsp;

处理 d=N-m=0、pi=0/1、-inf 与空事件；m=0 与旧总体三角形公式交叉核验。若极小概率下 H 或其幂也需要更稳健计算，另记录误差与下溢，不声称所有极端点精确。增加 alpha=-40、tau=0、b=0及小正 b 测试，检查相对误差与正支持。 2\. S0 小图期望验证充分，但总体协方差的独立完整参考需要补充。优先 n3/4，按已枚举的联合 G,N3 权重直接积累 X、XX^T、X\*N3、N3²，不调用协方差公式生成参考。必要时对 n5 分块；不为测试扩张到难以计算的全状态。 3\. 统一 RSS 记录范围，明确当前进程/进程树、采样间隔、是否包含依赖与子进程。 4\. 保持 S0 冻结证据完整。修改数学核心必须新 commit、新源码哈希、新回归日志，不改旧归档。S1 不复用旧源码冻结文件冒充新验证。 5\. 条件检验默认总提议上限2,000,000，B199、L10M 在 M\>1000 时超预算。仅记录 S3 待修公开预算规则；本阶段不跑正式 S3。

### 9.2 独立精确参考清单

n3/n4，非等概率离散效应与常数效应；alpha有限、pi内部值及0；n=5仅必要且有预算。 A. 从潜在状态构建 P(G,N3,U)；计算 g,Sigma,J（概率多项式导数或直接逐候选强制插入）； B. 验证内部 score 均值0、Var=I\_c、Cov(X,S)=j\_b、Cov(X,B\*)=V\_c j\_b； C. 验证残差协方差分解、PSD、固定 w 的方差下界； D. 直接对 G 分组得到 E\[N3\|G\]，验证 I\_obs 与缺失信息恒等式。用独立 score 导数验证 I\_obs； E. null 单插入 score、条件二阶矩有序共享边计数、边际 score 与单侧导数；离散效应先用直接积分上界，Gaussian 解析上界另用高阶求积或独立模拟验证； F. N3 分层全协方差、j\_b(0)、Sigma'\_+(0)，用独立有限 b 概率多项式或单侧差分核验； G. STRAT-COV 的有限样本均值噪声校正：精确微型分布期望或重复模拟验证，不以调用相同公式代替； H. 所有统计集合索引、固定对比约束、Schur增量、raw/CF/regularized状态、rank failure； I. 同一 G 不同潜在 H 的 graph-only 统计相同；测试禁止传入 true\_N3, true\_b, true\_rho, U 等字段；Oracle API 单独； J. 原484项测试及新增测试全量执行，保存失败修复及环境。

数值建议：小图概率/矩恒等式标准化绝对误差1e-10；梯度1e-6混合容忍；PSD 检查负值允许相对舍入误差（建议1e-10乘谱尺度），不得裁剪原值；信息近零或奇异不计算无意义比例。模拟恒等式不是精确测试，用标准误与独立重复判断。

## 10\. 实验 S1b：独立协方差、完整上界与插入导数

### 10.1 核心场景与阶段预算

核心矩阵： n∈{100,300}；tau∈{0,.5,1.5}；b∈{0,1}；a\_n=5，12场景。 优先 P1：tau=1.5 的4场景 \+ n300,tau=0,b=1（历史上界违反最明显）。 P2：其余7场景，仅在 S1a 通过且 P1 预算可行后。每场景独立校准序列 R=500，前缀 R∈{20,50,100,200,500}；预算不足可先 R=200 并明确 pending，不能改变核心成功标准。前缀相关，不当成5次独立实验。 独立评价序列 E=200；先100图 smoke，最后冻结到200。校准与评价不同随机种子命名空间、图 hash、真值 hash；不得用评价结果调 w 或 lambda。 关键 n300,tau=1.5,b=1 和 n300,tau=0,b=1 可追加3个独立校准批次 R=200，检查信息波动；每批独立权重，用同一评价集作配对比较，不能把评价重复计数。n300强null 作为异常诊断可追加同样校准重复。若500仍不稳定，报告不确定性并暂停，不自动无限扩大。

每张图只生成一次，计算全部九维矩与真实N3，保存最小图/超图、生成参数、seed和校验。真值仅诊断。保持生成器与 Stage3 GEN-IID 相同分布，验证边缘概率、E N3、Var N3、固定 alpha。若优化生成器为先抽 N3 再均匀子集，必须小规模核对完全等价分布并单列实现版本。

### 10.2 协方差比较

- C0 RAW: 无偏样本协方差；  
- C1 RAW-SHRINK: 固定lambda=.2、epsilon=1e-10乘标准化平均对角值（全零则状态无信息；不得伪造）；  
- C2 CF-COV: 第4节分解；  
- C3 CF-SHRINK: 剩余协方差同一收缩规则后加解析秩一项。 C2/C3仅内部 b\>0 主实验；b=0 时 V\_c=0，B\*=0，退化为 raw 对应，不能称独立改进。另列 lambda=0.05/.5 仅预注册校准敏感性分析，不从评价集选最优。 对每个 R、方法、矩集合记录谱、信息、方差、完整上界、PSD 检验、约束误差、置信区间。CF 先检验 j\_b 解析与模拟是否相容；其 PSD 构造不是独立验证。基准 raw 不因失败移除。

### 10.3 直接 score 与插入审计

核心内部 b=1 条件下计算 sample Cov(X,S\_b) 对照解析 j\_b；Cov(X,B\*) 对照 V\_c j\_b。关键强异质 null/positive 与 n300均匀 positive，另独立生成100–200背景/潜图，均匀抽取每图例如8个候选 e，以配对强制插入计算 j\_b；先通过 S1a；以每图平均差为统计单位计算SE与区间。候选抽取数可固定公开，不能把8次当8张图。对稀有尾部的 score 协方差误差保留分位数和 MC 不确定性，不要求每个分量95%区间都恰好覆盖解析值；系统性偏差或极大误差应追查。

## 11\. 实验 S1c：冻结对比的独立方差及互补信息

使用 S1b 校准与评价图，不重新生成大矩阵。对7个历史统计集合及3个嵌套集合，在每个 R、协方差估计器下计算 w。w 仅由校准与已知模拟 theta 得出；存储 w、J、S、矩顺序、hash，之后独立评价。 主要终点预定义为强异质 b=1 下：

- EXT5-C10 vs RE3 的独立评价方差比及绝对差（n100/n300分别）；  
- NEST-C vs RE3、NEST-AC vs NEST-A 的独立方差差；  
- raw vs CF 的 optimism、独立方差与完整数据一致性。 其他比例、集合和 lambda 为探索性，不因结果改变主终点。

报告： V\_cal,V\_eval,V\_eval/V\_cal；局部对比 bias（应接近0，报告解析矩误差/抽样波动）；MSE；V\_c；V\_excess；效率；配对整图 bootstrap 2000次，固定 w 不重新在评价样本训练；每次同一索引重采样所有方法。对多校准批次另报告批次间权重和风险差异。主区间仅条件于冻结校准权重，不是包含训练波动的全流程覆盖保证；若要估全流程需独立重复校准或嵌套 bootstrap。 在强异质阳性预先指定的两场景上同时判断主效应可使用 Bonferroni 双侧97.5%区间（或明确 Holm 规则）；其余比较描述性。CI 与点估计均报告，不把不显著自动解释为无差异。 保留所有 rank failure、bootstrap 无定义、零分母、优化失败；有效样本数量必须显示，禁止静默丢弃。

## 12\. 实验 S1d：零边界、事件数量分层及局部邻域

仅强异质 tau=1.5、n100/300、a\_n=5。 D1：直接 IID 模拟 lambda3=0,.1,.25,.5,1,2,5 与 b=.1,.25,.5,1，重复点去重；每点先100独立图。S1b 已有 b0/1 独立样本可用同一评价角色，不把其再次计数。关键点 lambda=0,1,5 若方差或尾部分布不稳定，可按预注册增至300。低 lambda 的大多数图无三元事件是研究对象，不得丢弃。 D2：STRAT-COV，lambda\<=5 按第6节完整分层。先 n100 smoke 每层30图验证实现；再每层100独立图，n300重复。先检查 exact binomial 权重和尾层，保留每层样本量及标准误。对同一 b 比较直接样本 covariance 与分层 plug/corrected，尤其 C10/C20 的方差及 I；不把分层复用看作独立重复。 D3：单插入差值及 covariance 导数，使用 k=0,1 层估计 V0,V1,mu0,mu1，核对解析 j\_b(0)；对 Sigma'\_+(0) 的符号、各方向及近零 b 的线性预测误差进行检查。以标准化矩尺度记录 Taylor 近似误差，不能强迫所有方向增长。 D4：固定 b0=0 与 b0=1 的 RE3、EXT3-C10、EXT5-C10、EXT5-C20 对比，权重来自独立对应场景校准。扫描 b 邻域的解析均值偏差与实测方差/MSE；同时记录非负裁剪的实际风险，裁剪规则不得依测试真值。报告分位数、偏斜、尾部、零事件/有事件条件分布。 D5：null score 上界；使用解析 log I\_upper，独立小图验证后对历史和新 null 经验信息计算比例；若上界很松明确记录，不据此选择最优方法。将稀有事件检测功效上界与实际分布重叠并列，不输出未运行的 COND-T/EXT 功效。 D6：信号质量保留：对所有固定 m，分别计算 true/false 质量均值、总体预测与经验差、pooled ratio、逐图加权占比与真质量保留。b=0 真质量为0，相对比和保留率未定义。b\>0 若某些图 N3=0，保留该图于总体比，不将其单图分母0填成0。对不同 m 的质量比、实际固定对比方差作联合图。

## 13\. 实验 S1e：原估计器误差来源（有条件执行）

S1a–c 数学正确且独立评价无严重未解释问题后才进行。S1d 可与其分开报告。仅复用 RE3 与 O0–O3；O4优先 n100 小规模且预算允许。场景 n100/300、tau=.5/1.5、b=0/1。每场景从独立 S1b 评价序列预先指定前30–50图，或新独立预定序列（注明复用/独立）；不按误差挑图。 目标：分解统计波动、拟合残差、曲率、边界及背景 nuisance 对 b 的影响。记录原始参数误差与三项线性分解及交叉项，b MAE/RMSE/bias/SD/边界、alpha/tau/a\_n 误差、近多根、失败。若新信息改善但 RE3 仍被曲率支配，未来考虑有限邻域一维剖面或两步估计，不在 S1 自动执行。若 Oracle 信息增益不存在，停止复杂化模型。

## 14\. 评价指标、可视化与数据规范

主要输出按场景、方法、校准规模逐行保存：

- raw covariance、CF residual covariance、重构 covariance、全部正则化版本、J、尺度、谱、rank、数值容忍、PSD 状态；  
- I\_c（内部）、null score 上界（边界）、I\_known、I\_adjusted、上界比、Schur residual、最小特征值；  
- w、nuisance response、b response、V\_cal/V\_eval、绝对方差差、paired ratio、MC标准误/区间、校准与评价数；  
- direct score 及 insertion 导数对照、每分量误差与MCSE；  
- 每层 N3 真实计数、权重、mu\_k,V\_k、tail status、校正矩阵；  
- b0 邻域偏差、方差、MSE、裁剪状态、条件分布与零事件频率；  
- true/false质量及保留率；  
- RE3及Oracle误差、拟合质量；  
- 运行时间、内存、seed、版本和失败。

图表（每张注明开发/独立评价和样本数）： F1 信息估计随 R 收敛，完整上界线，raw/CF；F2 校准预测与独立实际方差，配对差及区间；F3 标准化协方差 PSD violation 与谱；F4 lambda3 对数/线性横轴下 C10/C20 均值方差及分层解释（lambda=0单独显示）；F5 I(b) 和对应上界，边界不连成正则极限；F6 真信号保留 vs 独立方差；F7 RE3 误差来源及 Oracle（若执行）。不得截去异常比值或只绘有利参数。

数据字段建议： scenario\_id,n,tau,alpha,a\_n,b,lambda3,replicate,role,seed\_namespace,graph\_hash,truth\_hash,N3,observed\_moments； method\_id,moment\_set,covariance\_method,calibration\_R,calibration\_hash,evaluation\_hash,weight\_hash,rank\_status,information,complete\_bound,known\_information,psd\_min\_eig,psd\_relative\_negative,var\_cal,var\_eval,excess\_var,paired\_ci\_low,paired\_ci\_high,warning； stratum\_id,k\_min,k\_max,p\_weight,conditional\_R,conditional\_mean,conditional\_cov,tail\_probability。 区分未执行、未定义、数值失败、资源限制、真实零，不能全部填0。

## 15\. 开发接口、文件结构与运行顺序

建议新增（具体文件路径可适应现有架构，需书面记录）： src/ihr/stage4\_s1\_scores.py src/ihr/stage4\_s1\_covariance.py src/ihr/stage4\_s1\_strata.py src/ihr/stage4\_s1\_contrasts.py src/ihr/stage4\_s1\_diagnostics.py src/ihr/stage4\_s1\_experiments.py tests/test\_stage4\_s1\_scores.py tests/test\_stage4\_s1\_covariance.py tests/test\_stage4\_s1\_strata.py tests/test\_stage4\_s1\_contrasts.py tests/test\_stage4\_s1\_isolation.py configs/stage4/s1a\_validation.yaml configs/stage4/s1b\_covariance.yaml configs/stage4/s1c\_holdout.yaml configs/stage4/s1d\_boundary.yaml configs/stage4/s1e\_error\_sources.yaml reports/stage4/s1/preregistration.md reports/stage4/s1/theory\_audit.md reports/stage4/s1/development\_report.md reports/stage4/s1/gate\_decision.json

接口建议（伪代码，不是现成实现）： complete\_b\_information(n, b) complete\_b\_score(n, b, n\_triples) null\_score\_given\_rho(graph, rho) null\_score\_upper\_log(n, alpha, tau) audit\_information\_bound(jacobian, covariance, n, b, scales) simulate\_forced\_insertion(generator\_config, rng) estimate\_count\_factored\_covariance(moment\_matrix, simulated\_n3, theta, jacobian) simulate\_fixed\_triple\_count(config, k, rng) stratified\_covariance(weights, means, covariances, sample\_sizes) fit\_frozen\_contrast(jacobian, cal\_cov, moment\_indices, scales) evaluate\_frozen\_contrast(weights, eval\_moment\_matrix, population\_moment, theta) diagnose\_re3\_error(graph, historical\_fit, oracle\_theta)

信息权限：complete score、CF、strata、diagnose 等是 SIM-CAL/EVAL/ORACLE API，不是普通推断器。fit\_frozen\_contrast 的 Oracle theta 只用于模拟校准；若后续可部署必须由目标图 pilot 估计，不得使用真实 theta。评估接口不返回权重到校准模块。

运行顺序：

1. 拉取并固定基准 commit，读取原协议、S0输出、配置、源码及原始归档验证工具；冻结本轮 preregistration（包括 seed、样本数、门槛、资源）；  
2. S1a 最小修复/新数学验证/全量回归，失败停止；  
3. S1b P1 校准与独立评价样本生成，验证生成分布、保存 hash；计算 raw/CF 与 score 一致性；  
4. S1c 冻结对比、独立评价、嵌套消融，必要时完成 P2；不从评价返回调参；  
5. S1d 边界分层、局部邻域，必要时调整预注册预算但不得依据优劣更改判据；  
6. 如满足 S1e 门槛，有限复算历史估计器与 Oracle；  
7. 写完整报告、保存源码冻结/配置/测试与归档 manifest，明确是否建议 S2，禁止自动启动。

建议随机数：SeedSequence(\[master\_seed, stage\_code, scenario\_id\_stable, role\_code, replicate, substream\])；stable scenario\_id 用固定 SHA-derived整数，不用 Python 进程随机 hash。角色 CAL、EVAL、INSERT、STRAT、BOOT、ORACLE 分开；不要用真实 b 选择有利种子。原始图和超图保存压缩，逐文件 SHA256 与语义 hash；每次新配置与新源码独立 run id，复现同配置不得覆盖失败。生成器同分布验证优先，避免大规模内存；先单线程数值库，明确资源限额、分块积分和候选枚举。若需增加预算，记录原因与新预注册，不删旧结果。

## 16\. 阶段门槛与研究决策

以下是本协议提出的开发筛选标准，并非已经达成或由理论保证的阈值。正式运行前冻结；不以评价结果调整。

Gate A（数学正确性）：第9节核心恒等式、边界、独立参考、信息隔离及回归通过；任何实质错误停止。数值近似误差不得伪装成数学证明。 Gate B（统计证据可信度）：校准/评价独立、生成分布正确；上界异常及 PSD 违反完整报告；关键内部场景的冻结对比独立方差与 V\_c 关系在抽样不确定性下无持续严重矛盾。若所有 R 都出现系统性矛盾或导数不一致，回查生成器、统计顺序、J、尺度、真值/样本权限，而非启动新估计。CF按构造满足 PSD 不算独立通过。 Gate C（值得进入 S2）：预先指定的 EXT5-C10 vs RE3 主对比，至少一个强异质 b=1 场景中独立方差下降有清晰支持；NEST-C 及其他嵌套比较仅作为辅助机制证据，若主对比不支持，不能用探索性结果替代正式通过；建议最低实际意义为点估计下降20%，且配对区间上端低于1作为强支持。两个主要场景的多重性按第11节。其他弱/均匀场景不应出现明显普遍损害（建议将方差比\>1.2列警报而非事后剔除）。若区间宽或改善仅在一个校准种子出现，标注不确定，不自动升级。门槛关注固定线性对比，不是实际 GMM MAE。 Gate D（边界解释）：按 lambda3 分层能解释至少一部分方差变化，验证单插入及 covariance 右导数；零点信息、邻域风险和稀有事件限制分别报告。若 b=0 优势不能外推，仍可研究检测专用统计，但不得把零点最优权重直接用于广域估计。 Gate E（估计器机制）：S1e 完成时能区分局部方差、曲率、边界、拟合残差，至少给出定量证据及不确定性；不要求 RE3 自身改善。S1e 未运行需说明。 最终决策：

- A失败：停止，先修数学/实现。  
- A通过、B未解决：仅开展有针对性的协方差与导数复核。  
- B通过、C不支持：否定现有新矩的稳定估计优势；考虑更合适结构信息，不能盲目增加矩。  
- C支持、D完成：建议独立 S2，最多选择两个新方法；优先恰好识别候选和一个过度识别候选，CF仅在独立评价优势成立时考虑 pilot 实现。  
- 局部收益存在但非线性失效：在 S2 专门处理局部邻域、剖面/约束及 pilot 风险，不声称本阶段已改善。  
- 不论何种结果，S3–S6 不自动运行。

## 17\. 理论价值、创新性及文献定位

已有基础（不应宣称原创）：

1. Louis, T.A. (1982), Finding the Observed Information Matrix When Using the EM Algorithm, JRSS B. DOI [https\://doi.org/10.1111/j.2517-6161.1982.tb01203.x](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x) 。缺失信息及 score 条件期望关系。  
2. Guan, Jalilian & Waagepetersen, Quasi-Likelihood for Spatial Point Processes, JRSS B 77(3), 677–697. [https\://academic.oup.com/jrsssb/article/77/3/677/7040609](https://academic.oup.com/jrsssb/article/77/3/677/7040609) 。最优线性估计函数及均值/协方差框架。  
3. Chandrasekhar & Jackson (2025), A Network Formation Model Based on Subgraphs, Review of Economic Studies 92(6), 3741–3787. [https\://academic.oup.com/restud/article-abstract/92/6/3741/8045881](https://academic.oup.com/restud/article-abstract/92/6/3741/8045881) ; [https\://arxiv.org/abs/1611.07658](https://arxiv.org/abs/1611.07658) 。潜在子图独立生成、间接三角形与识别/估计，是必须比较的直接相关文献。  
4. Young, Petri & Peixoto (2021), Hypergraph Reconstruction from Network Data. [https\://doi.org/10.1038/s42005-021-00637-w](https://doi.org/10.1038/s42005-021-00637-w) 。投影信息丢失与结构后验。  
5. Wang & Kleinberg (2024), From Graphs to Hypergraphs: Hypergraph Projection and its Reconstruction. [https\://arxiv.org/abs/2401.08519](https://arxiv.org/abs/2401.08519) 。结构损失及重建。  
6. Bresler, Guo, Polyanskiy & Yao (2025), Partial and Exact Recovery of a Random Hypergraph from its Graph Projection. [https\://proceedings.mlr.press/v291/bresler25a.html](https://proceedings.mlr.press/v291/bresler25a.html) 。均匀随机超图恢复极限，不能直接用于当前异质混阶模型。  
7. Besag & Clifford (1989), Generalized Monte Carlo Significance Tests. [https\://academic.oup.com/biomet/article-abstract/76/4/633/254338](https://academic.oup.com/biomet/article-abstract/76/4/633/254338) 。S0条件检验的理论基础，S1不重复开发。 条目1–3是本轮额外检索所依据的已有理论入口；其余继承原协议。正式写论文须全文核对、查新。本文不是完整系统综述，未证实任何公式为首次发表。

本项目候选价值：

- 将完整潜态信息上界、投影信息损失和矩信息连成可独立核验的证据链，识别有限模拟协方差产生的虚假优势。  
- 将三元事件数量的解析方差拆出，形成可检验的 CF-COV 模拟协方差方法，并与原始及收缩估计进行严格独立比较。  
- 针对零强度非正则边界，推导单三元插入 score、Gaussian 背景上界、事件数量分层协方差及右导数，解释为何零点极高信息不等于广域估计能力。  
- 用外部邻域统计与嵌套消融识别强异质背景下实际互补信息，研究真实质量损失与有限样本风险。 这些是针对指定模型的组合研究与待验证的专门推导；Schur 补、score、方差分解、分层抽样等一般原理不是创新。数学正确性、可验证性、经验优势、文献原创性必须分别审查。

## 18\. 首轮交付报告要求

开发大模型应先复述核心问题、数据权限和所需证明，再按上述阶段执行。最终至少交付：

- source freeze、commit、配置、回归与独立参考证据；  
- 逐场景完整数据上界及所有异常记录；  
- raw/CF 等协方差收敛、独立冻结对比方差与 paired CI；  
- 零边界分层、插入导数、covariance 右导数、局部邻域风险；  
- 真实/虚假质量权衡与嵌套消融；  
- 若授权则 RE3 Oracle 误差诊断；  
- 对 H1–H5 分别给出支持、不支持、不确定或未验证；  
- 下一步是否进入 S2 以及理由；  
- 明确所有未运行实验与失败，不写不存在的性能结果。

优先目标是得到可信的否定或肯定证据，而非保证模型成功。当前阶段已经存在数学正确且机制积极的 S0 证据，但独立信息改善、参数估计性能、真实超边恢复和原创性仍未确认。不得跳过这一证据鸿沟。

# END OF S1 PROTOCOL