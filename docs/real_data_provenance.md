# E5真实事件数据：来源、固定预处理与实际覆盖

本文件记录实际完成的下载与预处理。准备命令没有执行超图重建；后续重建须等待根代理完成源码验证/E0，并使用共同输入图及固定配置。

## 来源、版本与许可

官方数据说明来自Austin Benson的Cornell数据主页。Google Drive归档在本环境三次实际下载均以curl exit 28连接超时失败；完整失败记录保留在[official_archive_attempts.json](../data/raw/cornell/official_archive_attempts.json)。随后使用同一原作者维护的ScHoLP-Data原始整数向量镜像，没有用合成数据或普通图替代。

- 原作者仓库：[arbenson/ScHoLP-Data](https://github.com/arbenson/ScHoLP-Data)；固定commit：c830836d89870e41c665bfbac60adac42c766970。
- 实际下载记录时间（UTC）：2026-12-01T20:52:25.652460+00:00；所有原始gz、解压文本、README、DATA-DESCRIPTION、HTTP头和来源网页均保留在data/raw/cornell。
- 校验：下载gz及说明文件的Git blob SHA-1与固定仓库树逐文件一致；同时保存压缩与解压文件SHA-256。预处理前再次核对解压文件哈希。
- 许可：本次读取的Cornell页没有明确license声明，原作者仓库GitHub metadata的license字段为null，已读README也没有明确许可文本。引用要求不被当成许可授权；本记录不声称已确认可自由再分发。原始来源链和待核实状态完整保留。

| 数据集 | 官方入口 | 原始事件语义及原始来源 |
|---|---|---|
| contact-primary-school | [Cornell](https://www.cs.cornell.edu/~arb/data/contact-primary-school/) | 20秒接触记录的同时最大团；[SocioPatterns小学数据](http://www.sociopatterns.org/datasets/primary-school-temporal-network-data/) |
| contact-high-school | [Cornell](https://www.cs.cornell.edu/~arb/data/contact-high-school/) | 2013年Marseilles高中20秒接触记录的同时最大团；[SocioPatterns高中数据](http://www.sociopatterns.org/datasets/high-school-contact-and-friendship-networks/) |
| email-Eu | [Cornell](https://www.cs.cornell.edu/~arb/data/email-Eu/) | 同一sender、同一1秒timestamp的全部receiver组成事件；[SNAP原始时序邮件](http://snap.stanford.edu/data/email-Eu-core-temporal.html)；Cornell本版本已限制事件大小至25 |

这些超边是数据集定义的事件集合。学校超边本身由两两接触的最大团构造，邮件组由时间聚合得到，不能把它们直接视为独立测量的不可约物理多体作用。预处理不进一步做单纯复形闭包。

## 原始格式和完整性

nverts、simplices、times是每行一个整数的三个向量：nverts给每条完整事件大小；simplices依次拼接全部事件节点；times与事件逐条对应。完整数据在筛选前严格检查正事件大小、sum(nverts)=len(simplices)、len(times)=len(nverts)、非负整数节点。原始email包含单节点事件，后续按协议过滤，不将其变成自环。

| 数据集 | 原始节点 | 原始事件 | 原始唯一有序记录 | 规范无序集合事件（所有大小） | 原始全阶投影边 |
|---|---:|---:|---:|---:|---:|
| contact-primary-school | 242 | 106879 | 12799 | 12704 | 8317 |
| contact-high-school | 327 | 172035 | 7937 | 7818 | 5818 |
| email-Eu | 998 | 234760 | 25791 | 25027 | 29299 |

原始节点/事件数量、全阶投影边数与Cornell页面快照一致。页面所列unique simplices数字恰与原始有序tuple记录的唯一数一致；相同节点集合在原始文件中有不同排列。协议要求无向简单超边，故升序规范化后分别得到12704/7818/25027个唯一节点集合。事件内重复节点实际均为0；该差异来自排列，不能为了对齐页面数字保留重复超边。preprocessing中的source_raw_summary同时保存两种计数。原始email有998个实际出现节点，ID为1..1005的非连续子集；不把缺失ID错误补成已观测节点。

## 在查看重建表现前固定的选择协议

1. seed=20261202；从完整原始节点全集生成一次无放回均匀排列。优先取前100节点；这同一节点集合用于该来源的两个窗口，并在时间/阶数筛选前固定。
2. 学校窗口是从原始最早timestamp起的[0,4h)、[4h,8h)；email窗口是[0,30天)、[30天,60天)。端点加上各来源原始最小timestamp。窗口为半开且不重叠，不按事件/算法准确率选择起点。
3. 只保留完整位于节点子集中的原始事件；跨边界事件整条删除，不截断成小超边。每事件内部去除重复节点，过滤大小<2及>3，再对完全相同节点集合去重。保留不同大小的嵌套事件。
4. 先得到L=3的真实简单超图，再构造二值投影；大事件的节点对不进入该投影。固定的100节点全部保留，包括孤立点。
5. 唯一资源回退条件是任一窗口的可观测完整三角形候选数>5000；此时使用同一随机排列前75、再50节点。记录全部尝试；仍超预算则明确失败。不使用超边恢复F1、AP、真实数量等调整选择。实际六窗均在100节点通过，未触发回退。
6. 主算法仅得到graph.json中的n、普通边和公开任务设置；truth、原始时间、结构统计及预处理日志只供评价/来源审计。

## 实际保存的六个窗口

| 实例 | n | 普通边 | 真二元事件 | 真三元事件 | 三元候选 | 最大候选分量 | 孤立点 | 保留原始事件发生次数比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [contact-primary-school-w00-n100](../data/processed/contact-primary-school-w00-n100/preprocessing.json) | 100 | 724 | 694 | 123 | 1435 | 1435 | 2 | 4.1411% |
| [contact-primary-school-w01-n100](../data/processed/contact-primary-school-w01-n100/preprocessing.json) | 100 | 744 | 723 | 93 | 1668 | 1668 | 1 | 3.8567% |
| [contact-high-school-w00-n100](../data/processed/contact-high-school-w00-n100/preprocessing.json) | 100 | 192 | 190 | 9 | 93 | 44 | 11 | 1.4381% |
| [contact-high-school-w01-n100](../data/processed/contact-high-school-w01-n100/preprocessing.json) | 100 | 60 | 58 | 2 | 8 | 3 | 43 | 0.1866% |
| [email-Eu-w00-n100](../data/processed/email-Eu-w00-n100/preprocessing.json) | 100 | 23 | 23 | 0 | 1 | 1 | 70 | 0.0302% |
| [email-Eu-w01-n100](../data/processed/email-Eu-w01-n100/preprocessing.json) | 100 | 28 | 28 | 0 | 1 | 1 | 69 | 0.0430% |

保留比例的分母是该来源全部原始带时间事件发生次数，分子是时间、完整节点子集和大小筛选后、静态集合去重前的次数。每实例preprocessing.json另含节点保留比例、全数据L3唯一事件保留比例、各过滤原因、原始/处理哈希和实际时间端点；structural_stats.json含分阶隐藏/嵌套/假候选比例、共享pair、度CV等。

两个email窗口恰好没有真实三元事件，但各有一个假三角形候选。它们按预定协议保留为真实数据中的纯二元/假结构负例，不更换窗口或节点seed以寻找阳性。其AP3应为NA，主要报告高阶误判数量与FPR；不能把空正例AP写成1。小学两个窗口的最大分量较大，必须保留后续采样的ESS、收敛、超时/失败记录，不因推断困难改变样本。

## 实际窗口端点和结构重叠

时间单位为原始文件中的秒，不擅自把小学的相对时间解释为日历时刻。各来源两窗口的右端/左端相接，时间交集为空；节点全集相同，静态边和事件集合仍可大量重叠。

| 来源 | 窗口0 [start,end) | 窗口1 [start,end) | 固定共享节点 | 共有投影边 | 共有二元事件 | 共有三元事件 |
|---|---|---|---:|---:|---:|---:|
| contact-primary-school | [31220, 45620) | [45620, 60020) | 100 | 409 | 394 | 11 |
| contact-high-school | [1385982020, 1385996420) | [1385996420, 1386010820) | 100 | 34 | 34 | 1 |
| email-Eu | [1064021027, 1066613027) | [1066613027, 1069205027) | 100 | 11 | 11 | 0 |

以下为评价端的结构难度统计，未转交给先验设置或普通重建API。NA为分母为零。

| 实例 | 隐藏二元比例 | 隐藏三元比例 | 嵌套二元比例 | 假三元候选比例 | 共享pair比例 | 投影度CV |
|---|---:|---:|---:|---:|---:|---:|
| contact-primary-school-w00-n100 | 0.3156 | 0.8049 | 0.3156 | 0.9143 | 0.1083 | 0.3980 |
| contact-primary-school-w01-n100 | 0.2324 | 0.8495 | 0.2324 | 0.9442 | 0.0821 | 0.4578 |
| contact-high-school-w00-n100 | 0.1263 | 0.7778 | 0.1263 | 0.9032 | 0.0075 | 0.6956 |
| contact-high-school-w01-n100 | 0.0690 | 0.5000 | 0.0690 | 0.7500 | 0.0000 | 1.1426 |
| email-Eu-w00-n100 | 0.0000 | NA | 0.0000 | 1.0000 | 0.0000 | 1.7505 |
| email-Eu-w01-n100 | 0.0000 | NA | 0.0000 | 1.0000 | 0.0000 | 1.9286 |

配置和窗口保持固定，email无三元阳性也不重新挑选样本。

## 统计单位与后续配置

- 三个原始来源是三个不同数据集；同一来源的两个窗口共享节点和现实背景，即使时间不重叠，也不能视为独立网络重复。应逐来源/逐窗口列原始结果，不能独立bootstrap六个窗口制造总体显著性。
- 每窗口三个算法seed只衡量算法随机性，不能当成三个独立真实网络。配置同时保留statistical_group和correlation_group=source_dataset，便于后续按来源处理相关性。
- [configs/e5_real_continuation.yaml](../configs/e5_real_continuation.yaml)含6窗口、8方法、3算法seed（计划144方法调用），统一每次180秒预算、fit最多170秒并预留25%给独立final inference；inner为4链(100 burn-in+200 samples)，final为4链(500+1000)，外部KL-MDL内部最多120秒、候选上限5000。公开prior_degree=1且learn_pi=false，不从真实超边数量、社区或分布设置先验。
- 本配置使用pairwise、TrianglesResidual、capped MaximalCliques、estimated_uniform、estimated_degree、estimated_degree_block、KL-MDL、Young 2021。后两者依赖/接口失败需实际保存；这里没有虚构它们的成绩。
- 真实数据不满足S0候选独立生成假设，不把T2–T8均匀模型的数值风险界直接套到这些窗口。
- 该配置是受资源约束的首轮真实数据覆盖，不能称为完整真实数据基准或完整MVP通过。

配置明确标为exploratory_continuation=true，授权记录为reports/continuation_authorization.json；源码统一E0通过前不得启动正式重建。

## 校验和与复现

全部压缩/解压SHA-256、Git blob SHA-1和实际URL见[download_manifest.json](../data/raw/cornell/download_manifest.json)。以下列出供解析使用的解压文件SHA-256：

| 数据集 | 文件 | 解压SHA-256 |
|---|---|---|
| contact-primary-school | [nverts](../data/raw/cornell/contact-primary-school/contact-primary-school-nverts.txt) | b9a9f5d87508b0811b3626dee34d3c28f9317897db33efedd584a8e3b9a9226f |
| contact-primary-school | [simplices](../data/raw/cornell/contact-primary-school/contact-primary-school-simplices.txt) | 6a50bb9cd6744915986f93ff248ff557849dbcef7b17568c692c4e8740497cfb |
| contact-primary-school | [times](../data/raw/cornell/contact-primary-school/contact-primary-school-times.txt) | b4244cf4b6c8febf3a33caa74f82521ee551da35e06172565eb7f7d6cb7aea0d |
| contact-high-school | [nverts](../data/raw/cornell/contact-high-school/contact-high-school-nverts.txt) | 00c16332961640f158f7651dec7fed9b69d4a0da2446f9c5fcd8af5c9f53bb9e |
| contact-high-school | [simplices](../data/raw/cornell/contact-high-school/contact-high-school-simplices.txt) | 35241fd536981339e67717c9a9c820ffd81225d93ec4a0950532e2d636011bbe |
| contact-high-school | [times](../data/raw/cornell/contact-high-school/contact-high-school-times.txt) | d11e5acb07755f3d5603fc4f7b4593bab139824c1c9c1d4a4a67e157deaf9786 |
| email-Eu | [nverts](../data/raw/cornell/email-Eu/email-Eu-nverts.txt) | bf45f1fa3d9b6361747c046aaf00b396e93093a5d3d71156959226603bccb6a3 |
| email-Eu | [simplices](../data/raw/cornell/email-Eu/email-Eu-simplices.txt) | ef83cf6db0ef26d336f199d7c02c2903fef38a92c2876f6b1de607e3e71f0818 |
| email-Eu | [times](../data/raw/cornell/email-Eu/email-Eu-times.txt) | d850ee7a885c86345691013f609c70009c6e27e5bdc0824414f89bbd7cca4c01 |

复现命令（在项目根目录；下载需联网，后两步可离线）：

    python scripts/download_real_data.py
    PYTHONPATH=src python scripts/prepare_real_continuation.py
    PYTHONPATH=src python -m pytest tests/test_real_data_preparation.py -q

本次实际测试：12 passed in 0.36s。测试覆盖完整源文件计数、非法格式拒绝、嵌套保留、大小过滤后投影、节点子集不截断事件、孤立点、固定窗口/节点seed、仅可观测候选数触发资源回退、gzip/校验完整性及实际六窗的哈希/投影/保留数量守恒。

机器可读汇总：[real_continuation_manifest.json](../data/processed/real_continuation_manifest.json)。
