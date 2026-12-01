# 续跑交付证据的独立只读审查

审查对象：当前根README、continuation_report.md、E5结果/失败诊断、七份实际配置及run manifest、原始真实数据缓存与交付目标的续跑前baseline。本审查没有运行新推断，没有修改源码/配置/测试/原始数据，也没有写目标IHR目录。

## 结论

当前根报告对实验完成范围、负结果、拟合/采样质量、统计单位和理论限制的表述与实际证据一致，未发现需阻止科研结果交付的事实错误。七配置结束不等于原研究方案全部完成；当前报告已经明确这一区别。安装后的实际复验日志仍需在最终交付时确认，不能用本次只读baseline审查替代。

完整索引核算：1664方法调用，3964决策记录；状态{"ok": 1637, "unavailable": 18, "skipped": 9}；返回调用质量{"no_warning": 1067, "nonconverged": 505, "sampling_warning": 65}。冻结源文件变化0项，审查异常0项。

## 七配置的真实范围

| 配置 | 保存网络/观测实例 | 方法调用 | 决策记录 | 统计单位与局限 |
|---|---:|---:|---:|---|
| configs/e3_continuation.yaml | 80 | 640 | 1600 | 80旧图复用；每n/σ/正负条件10图，正负共享D；不是新holdout |
| configs/e2_estimated_continuation.yaml | 40 | 200 | 360 | n100、S1–S4各10图，strength仅0.5；非S0，未做完整强度网格 |
| configs/e4_noise_continuation.yaml | 80 | 320 | 800 | 20个底层H×4耦合通道=80观测；Oracle已知参数，wedge受限候选 |
| configs/e4_ablation_continuation.yaml | 20 | 140 | 420 | 20旧H上的7个固定版本，未作Cartesian参数搜索；正负共享D |
| configs/e5_real_continuation.yaml | 6 | 144 | 252 | 3来源×2窗口×3算法seed；窗口相关，seed不增加真实网络样本 |
| configs/e6_efficiency_continuation.yaml | 12 | 60 | 132 | 每n仅3图；n3000估计模型9次预检跳过，不是OOM或性能结果 |
| reports/e3_community_actual.yaml | 20 | 160 | 400 | n100/σ1/K4/γ2单设置，正负各10；类型分层不等于控制比例实验 |

七行实例数量仅是保存/执行范围，不能相加称为独立新网络。独立研究比较应在固定条件内按网络配对，重复来源与算法seed分层处理。

## 跨run内容复用：实际哈希证据

- 主E3与旧Oracle批次：80张图中80张G和80张规范H匹配；预算/方法扩展并未新增80张独立测试图。
- 噪声：80观测对应20个不同规范H，每个出现4次；80/80份真值匹配主E3的H。
- 先验/初始化消融：20/20份真值匹配主E3子集。
- 社区扩展：与主E3规范H的哈希交集为0，属于新增单设置；仍有正/纯二元共享背景配对，不能把二者当独立背景重复。
- 主E3、社区、消融的共享背景seed组分别为40/10/10；每组两份H的真实D均一致。

## 原Oracle gate与理论边界

- gate仍为inconclusive_or_no_go，其文件SHA与续跑前baseline完全一致；七个run均保留original_oracle_gate_overridden=false。用户续跑授权没有被写成统计门槛通过。
- 根报告未将有限n/小重复数结果当作渐近定理、最优阈值或原创性证明；明确T2/T7不直接适用于未知真实生成分布。
- T1的同投影不同完整H是确定性结构解释，不推出本次方法达到Bayes风险或某个不可恢复F1；当前E5失败诊断对这一点已加限定。
- 已知ρ/π及噪声s/f的Oracle、graph-only估计模型、外部适配基线分别标记。候选召回、投影一致、后验采样诊断通过和恢复正确性没有混为一谈。
- L3 capped MaximalCliques与TrianglesResidual等价；KL-MDL默认三元保留偏好需按文献解释，Young不可用仍为NA，不算算法胜负。

## E5结果与原始来源完整性

- 小学marginal_0.5的三个估计模型F1₃均0；已有MAP近似有少量TP但FP多，报告未事后挑最好决策。
- 学校hidden3及D联合覆盖、Σp̂大于零但单候选低于0.5的诊断来自已存数据/后验，不是阈值或先验新实验。公开prior_degree=1对应π₃=1/4851，未混淆为存在概率1。
- 两个email零三元窗口保留；AP3为NA，算法seed只给条件描述范围。来源事件语义不被写成独立测量的物理多体作用。
- 原作者数据commit=c830836d89870e41c665bfbac60adac42c766970。9个原始数据gz文件分别核对压缩SHA256、解压SHA256、Git blob与manifest一致、Git blob与作者树一致、gzip内容与解析文本一致，全部通过；辅助说明和来源页哈希也通过。
- Cornell页面的有序record唯一数与规范无序集合唯一数差异已解释；未为对齐网页数字保留重复超边。许可字段仍为null/未确认，没有假定公开下载等同于明确再分发许可。

## 目标目录用户修改风险：只读结果

- 目标为/Users/saxon.zhu/PycharmProjects/IHR。按/private/tmp/ihr-phase2-target-baseline.json的251个续跑前受管文件核对：全部匹配，0更改、0丢失、0符号链接；README也匹配该baseline。
- README不同于早期072commit的三处内容不是本次检测到的新用户更改；它们属于baseline已有内容，当前候选README已保留。不能仅用072commit差异认定用户修改。
- 这是当前时点的251文件检查，不是对目标所有可能文件的完整承诺。安装器仍应在实际覆盖前重查baseline，保留未知/冲突文件、Git/IDE/虚拟环境状态，并为受管旧文件备份；父任务已声明采用此策略。本审查没有执行安装或写目标。
- 安装后的continuation_installation_manifest.json、真实pytest/CLI日志应由实际执行产生；当前根报告已把它们作为最终交付验证依据。

## 可选的精确措辞（非阻断项）

- README所说“within/cross/mixed类型控制仍属后续”在字面上正确；为避免与已完成类型分层混淆，可补“已做自然类型分层，尚未控制类型比例或扫描完整社区参数网格”。
- 根报告“嵌套和隐藏严重”可更具体为“二元常嵌套于三元；L3中三元无更大边嵌套，但可被D/其他边联合覆盖而hidden”。这不影响现有数值。
- E0实际JUnit为153测试、errors=0、failures=0、skipped=0；公式CSV对应18个n/p2/p3参数组。E0 manifest的code_dirty=true，因此不要额外声称整个Git工作区干净；可复现核心由声明的source SHA与源文件哈希绑定。
- 早期checkpoint目录是中途快照；最终交付导航应优先指向完整continuation_report/continuation_analysis，避免读者把部分快照当最终分母。

根报告已经创建并实际审读，本审查不再处于等待根报告的状态。机器证据见[continuation_evidence_review.json](continuation_evidence_review.json)。
