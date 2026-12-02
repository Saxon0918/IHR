# Stage4 S1：独立理论审计与数学修订

完整阅读404行 `/Users/saxon.zhu/Downloads/IHR_Stage4_S1_information_validation_protocol.md`；原协议 SHA256 为 `376d2e3c1b50eea116b2a65a28c63b6a08929261eba7c27bcdbc36b208d9b733`。基准为 IHR0.5.0、`153f57c4f598a8fd2764d5a821a38b858adc1ec8`。本文件补充原协议，不覆盖其文本或旧 S0 证据。当前数学审阅及技术测试不等于已经完成 S1b–e，更不授权 S2–S6。

## 核心判断

完整 score、Fisher 缺失信息、CF 分解、null 单插入 score、共享边计数、Gaussian 上界、全部 b 的强制插入及总体 covariance 右导数均正确。需要三项明确修订：

1. 协议§6.2的独立分层校正协方差数学上仍为 PSD；“有限样本可能非 PSD”过强，应改为可能秩亏、浮点微负，或输入/实现错误。
2. 固定 k 层可复用多个 b，汇总尾层的条件分布随 b 变化，不能直接跨 b 复用。
3. 协议§12 D3的 covariance 右导数若直接代入有限样本均值差外积，会有正偏，需要另给无偏校正及对应 SEM。

## 1. 完整信息与投影损失

固定背景、内部 `0<b<K_n`，Bernoulli 三元向量对 b 的 score 为

\[
S_b=(N_3-nb/3)/(bq),\quad I_c=n/(3bq),\quad
B^*=3N_3/n,\quad V_c=3bq/n.
\]

`B*-b=V_c S_b`，故 `Cov(X,B*)=V_c j_b`。联合 covariance 的 Schur 补给 `Sigma-V_c j_b j_b^T>=0`。任何固定、准确单位响应 `w^T j_b=1` 对比均有 `Var(w^T X)>=V_c`；若数值响应不是1，应核对实际下界 `V_c(w^T j_b)^2`，并保存约束误差。

观测 score 是 `E[S_b|G]`，全方差给 `I_obs=I_c-E Var(S_b|G)`。X 对该 score 的线性投影进一步给出已知背景的矩信息上界。nuisance 调整只会降低可行最佳信息。这是局部单位响应线性信息关系，不能升级为所有有偏、裁剪或非线性估计器的 MSE 下界。

`I_c` 与缺失信息公式不直接用于 b=0/K_n。tau=0 虽为 nuisance 边界，内部 b 的单位响应不等式仍成立；参数方向改用 v=tau² 右导数并单列其解释。对固定 n、有限 alpha/tau 的图分布，null 仍全支持，可定义右 score；潜在 N3 score 在 null 不可直接使用。

## 2. CF-COV 的精确含义

`R=X-g-j_b(B*-b)` 满足 `E R=0`、`Cov(R,B*)=0`，故

\[
\Sigma=Cov(R)+V_c j_bj_b^T.
\]

它不要求 R、B* 独立，也不要求线性条件均值。固定正确 j_b 下，中心化 `X-j_b B*` 的无偏样本 covariance 加解析秩一项无偏。其按构造满足 PSD 必要条件不是独立验证；真实导数、生成分布和评价方差仍须独立核对。若代入有误差的固定 `j_tilde=j+e`，其期望相对真 Sigma 的偏差为 `V_c(je^T+ej^T+2ee^T)`；若 J 又由同一校准数据估计，另有相关性项。

CF 不保证每个矩阵元素的估计方差更小。收缩版本有偏；b=0 时 Vc、B* 都为0，与相应 raw 方法相同。真实 N3 只允许进入模拟校准/Oracle，不能成为目标图可部署控制变量。

## 3. null score、Gaussian 上界及插入

固定 U 与严格内部 rho，强制插入三元 e 后图分布相对于纯二元分布的比为 `1{e为三角形}/prod rho_a`。将全部 Bernoulli 坐标在0右侧求导，得到协议 null score 及 `j_b(0)=n/3 E[X(D OR e)-X(D)]`。

两个不同候选只共享节点时，其 dyad 变量仍条件独立；恰共享边 a 的交叉二阶矩为 `1/rho_a`。每条边有 `(n-2)(n-3)` 个有序不同三角形对，所以条件二阶矩系数正确。均值对每个 U 均为0，积分后的方差为条件方差之均值；真正 graph-only score 再对 U 作给定 G 的条件期望，信息不增加。

Gaussian 逆概率乘积的三个指数分别为 v、3v、6v。上界可合并为

\[
E I_{0,U}=\frac{M_3}{K_n^2}
\{3(n-2)e^{-\alpha+v}+3e^{-2\alpha+3v}+e^{-3\alpha+6v}\}.
\]

实现直接输出 log-sum-exp，不先形成可能溢出的指数。上界是观察 U 与 G 的右 score 方差，不是真实未知 U 信息；强异质条件下可能非常松。rho=0/1 或 alpha=±∞ 不用 epsilon 修复，改用支持明确的概率多项式。内部极小 rho 的 score/variance若溢出，保留符号、log 值与 warning。

全部 b 的插入公式来自每个 Bernoulli 坐标的条件差，再以 `1/K_n` 求和，等于 `n/3` 乘均匀候选的期望差。必须剔除选定潜在 Z_e 的贡献，同时保留 D 和其他 Z 对普通边的覆盖；不能直接删三条普通边。候选从全部三元组均匀抽取，不能只抽当前三角形。相同背景的多候选差值相关，应按整图平均后计算 SEM。

## 4. 分层 covariance 修订与标准误

当 alpha、tau 固定时，X|N3=k 的分布与 b 无关。全 covariance 与零点导数均如协议。固定 k 层均匀不放回抽取候选；尾层 `K>kmax` 的条件质量为 `p_k(b)/P_b(K>kmax)`，因而依赖 b。每个 b 的尾层应独立生成或另外证明正确重加权与 SE；零权重尾层没有可抽的条件分布，记录 NA，不伪造样本。小尾概率不保证高阶矩偏差小；本实现保留完整尾权重，不将截断权重偷偷归一化。

设各层独立、权重固定并归一化、Rk>=2，Vhat为无偏样本 covariance。插件 between 层的均值噪声为 `sum p_k(1-p_k)V_k/R_k`，协议校正无偏。但其实际矩阵可重写为

\[
\widehat\Sigma_{corr}
=\sum_k p_k\left[1-\frac{1-p_k}{R_k}\right]\widehat V_k
+\sum_k p_k(\widehat\mu_k-\widehat g)(\widehat\mu_k-\widehat g)^T.
\]

所有系数非负，因此在声明条件下仍为 PSD。奇异性可以出现；显著负特征值应排查输入/实现，而非解释为正常抽样波动。若跨层配对，原独立校正可有偏，需要跨层 covariance；本主 API 不混用。

分层均值估计的 covariance 是 `sum p_k^2 V_k/R_k`，不是将所有分层图当作同分布样本的 pooled covariance/R。covariance 矩阵元素的 SEM 需要四阶矩或按层 bootstrap，不能仅由各层均值、covariance 推出；本 API 对缺少这些信息明确给 NA。相同固定 k 库跨 b 复用使不同 b 的结果相关，不能作为独立重复。

## 5. covariance 右导数的有限样本修订

记 `c=n/3`、`Delta=mu1-mu0`。总体上

\[
j_b(0)=c\Delta,\qquad
\Sigma'_+(0)=c[V_1-V_0+\Delta\Delta^T].
\]

独立样本均值差外积满足

\[
E[\widehat\Delta\widehat\Delta^T]
=\Delta\Delta^T+V_1/R_1+V_0/R_0.
\]

因此直接插件导数正偏 `c(V1/R1+V0/R0)`；无偏版本应减去对应样本项。jhat 的 covariance 为 `c²(V1/R1+V0/R0)`，由此给分量 SEM。此处校正后的**导数矩阵**无需 PSD；总体导数本就可能有负方向，不能与上节 covariance 自身的 PSD 性质混淆。实现同时保留 plugin、校正、噪声项、SEM和独立层假设；矩阵导数 SEM 提供独立层 bootstrap 辅助接口。

## 6. 独立验证的范围

`stage4_s1_exact.py` 的 reference 直接枚举 n3/4 潜 U/D/Z，按普通边 bit code 投影并字面平均标记集合，累积 G×N3、X、XX'、XN3 与 N3²；不调用被测 score/covariance/A/C/observer 公式制造参考。b 导数从 Bernoulli 概率多项式及独立重投影插入两路计算。完整 score 信息、按 G 分组缺失信息及 null 分层导数由这些联合质量直接得到。只有 run_exact_validation 比较阶段才调用生产实现。

九维小图统计有恒定或完全冗余行。参考中的 known-moment information 明确使用精确统计线性空间的谱投影并报告秩，只为核对信息链；它不是主 raw 经验 covariance 的静默 pseudoinverse，也不替代主矩阵秩失败状态。另以16个微型分层样本数据集的完整概率求和，核对 covariance 及右导数的有限样本校正期望。

固定校准权重后独立评价方差无偏，倒数不无偏；其 CI 条件于该权重，不是包含校准随机性的全流程覆盖保证。Bootstrap 须以完整网络为单位，分层库在各层内抽样，插入候选按网络聚类。有限 Gaussian 求积同点一致不证明所有点或权重放大后的线性对比积分误差都小；尤其应核查巨大权重下 `w^T g` 的数值误差。

本文件使用既有 scientific-critical-thinking 技能的证据分级与可追溯推导指引；技能方法致谢继承已核对的 Stage4 `theory_audit.md`，没有额外进行超图文献查新或原创性认证。

本子任务新增三个数学模块及其测试，不修改旧 S0 文件。23项技术测试通过：完整 score/variance、固定背景 null score 与条件二阶矩、Gaussian 同质退化及 log 上界、严格支持边界、n3/n4 所有 D/Z/e 组合的强制插入覆盖、精确尾权重与 logsf 反演、微型有限样本 covariance/右导数偏差校正期望、SEM 单位及导数负方向保留。正式验证入口的6条数学检查也在技术测试中通过。该通过记录不等于已运行正式冻结研究；全量回归、正式 S1a 与后续 S1b–d 记录由主运行另存。
