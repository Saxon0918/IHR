"""Evaluation diagnostics from frozen saved outputs; no fitting or new inference."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
import hashlib, json
import numpy as np
import pandas as pd

root=Path('.')
run=next(Path('runs/e5').glob('*/*'))
records=json.loads((run/'records.json').read_text())
prepared=json.loads(Path('data/processed/real_continuation_manifest.json').read_text())
source={entry['id']:entry for entry in prepared['prepared']}
errors=[];structure=[];details={};rows=[];artifacts=[]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
for entry in prepared['prepared']:
 identifier=entry['id'];truth=json.loads(Path(entry['truth']).read_text())
 stats=json.loads(Path(entry['structural_stats']).read_text())
 edges={tuple(e) for e in truth['hyperedges']};dyads={e for e in edges if len(e)==2};triples={e for e in edges if len(e)==3}
 all_counts=Counter(a for e in edges for a in combinations(e,2))
 high_counts=Counter(a for e in triples for a in combinations(e,2))
 hidden={e for e in triples if all(all_counts[a]>=2 for a in combinations(e,2))}
 dyad_supported={e for e in triples if all(a in dyads for a in combinations(e,2))}
 higher_supported={e for e in triples if all(high_counts[a]>=2 for a in combinations(e,2))}
 private=[sum(all_counts[a]==1 for a in combinations(e,2))/3 for e in triples]
 high_private=[sum(high_counts[a]==1 for a in combinations(e,2))/3 for e in triples]
 original_projection={a for e in edges for a in combinations(e,2)}
 alternative_projection={a for e in edges-dyad_supported for a in combinations(e,2)}
 if original_projection!=alternative_projection:errors.append([identifier,'T1_dyad_supported_removal'])
 p2=stats['per_order']['2'];p3=stats['per_order']['3']
 if len(hidden)!=p3['hidden']['numerator']:errors.append([identifier,'hidden_count'])
 if private and not np.isclose(np.mean(private),p3['mean_private_pair_fraction']):errors.append([identifier,'private_pair_fraction'])
 if len(hidden)!=(len(dyad_supported-higher_supported)+len(higher_supported-dyad_supported)+len(dyad_supported&higher_supported)+len(hidden-(dyad_supported|higher_supported))):
  errors.append([identifier,'hidden_support_partition'])
 row={'real_dataset_id':identifier,'source_dataset':entry['source_dataset'],'window_index':entry['window_index'],'n':truth['n'],
  'true_count2':len(dyads),'true_count3':len(triples),'candidate_count3':p3['candidate_count'],
  'hidden2_count':p2['hidden']['numerator'],'hidden3_count':len(hidden),'hidden3_fraction':p3['hidden']['value'],
  'nested3_count':p3['nested']['numerator'],'nested3_fraction':p3['nested']['value'],
  'mean_private_pair_fraction3_including_dyads':p3['mean_private_pair_fraction'],
  'mean_private_pair_fraction3_higher_only':float(np.mean(high_private)) if high_private else None,
  'zero_private_pair_triples':len(hidden),'false_candidate_count3':p3['false_candidate']['numerator'],
  'false_candidate_fraction3':p3['false_candidate']['value'],
  'true_candidate_fraction3':len(triples)/p3['candidate_count'] if p3['candidate_count'] else None,
  'dyad_supported_triples_count':len(dyad_supported),
  'dyad_supported_triples_fraction':len(dyad_supported)/len(triples) if triples else None,
  'other_higher_supported_triples_count':len(higher_supported),
  'hidden_dyad_only_support_class_count':len(dyad_supported-higher_supported),
  'hidden_higher_only_support_class_count':len(higher_supported-dyad_supported),
  'hidden_both_support_classes_count':len(dyad_supported&higher_supported),
  'hidden_mixed_support_only_count':len(hidden-(dyad_supported|higher_supported)),
  'remove_all_dyad_supported_triples_preserves_projection':original_projection==alternative_projection,
  'degree_cv':stats['degree_cv'],'pair_overlap_fraction':stats['pair_overlap_fraction']['value'],
  'max_component':entry['max_component'],'actual_mean_triple_incidence_degree':3*len(triples)/truth['n'],
  'prior_degree_public':1.,'pi3_public':1/comb(truth['n']-1,2),'prior_expected_triples':truth['n']/3}
 structure.append(row);details[identifier]={'truth':triples,'structure':row}

def distribution(values,prefix):
 values=np.asarray(values,dtype=float)
 if not len(values):
  empty={prefix+'_'+key:None for key in ['min','max','mean','median','q10','q90']}
  empty.update({prefix+'_zero_estimate_count':0,prefix+'_ge_half_count':0,prefix+'_sum':0.0})
  return empty
 return {prefix+'_min':float(values.min()),prefix+'_max':float(values.max()),prefix+'_mean':float(values.mean()),
  prefix+'_median':float(np.median(values)),prefix+'_q10':float(np.quantile(values,.1)),prefix+'_q90':float(np.quantile(values,.9)),
  prefix+'_zero_estimate_count':int(np.sum(values==0)),prefix+'_ge_half_count':int(np.sum(values>=.5)),prefix+'_sum':float(values.sum())}

for record in records:
 if not record['method'].startswith('estimated_') or record['decision']!='marginal_0.5':continue
 identifier=record['real_dataset_id'];directory=run/'instances'/record['instance_id']/record['method']/str(record['method_seed'])
 score_path=directory/'posterior_scores.jsonl';candidate_path=directory/'candidate_universe.json'
 fitted_path=directory/'fitted_background.json';diagnostic_path=directory/'diagnostics.json'
 if not score_path.exists() or not candidate_path.exists():errors.append([identifier,record['method'],'missing_saved_outputs']);continue
 lines=score_path.read_text().splitlines();header=json.loads(lines[0]);default=header['default_score']
 scores={tuple(o['edge']):float(o['probability']) for o in map(json.loads,lines[1:])}
 candidates={tuple(e) for e in json.loads(candidate_path.read_text())['edges'] if len(e)==3}
 truth=details[identifier]['truth'];false=candidates-truth
 if not truth<=candidates:errors.append([identifier,'truth_missing_from_candidates'])
 if len(candidates)!=details[identifier]['structure']['candidate_count3']:errors.append([identifier,'candidate_count'])
 fitted=json.loads(fitted_path.read_text());diag=json.loads(diagnostic_path.read_text())
 pi=float(fitted['pi']['3']);rho=np.asarray([float(value) for pair,value in fitted['rho']])
 row={**details[identifier]['structure'],**{k:record.get(k) for k in ['method','method_seed','status','quality_status','fit_status','fit_converged','sampling_quality','inference_kind','declared_draws_completed']},
  'saved_pi3':pi,'saved_default_score':default,
  'true3_scores_default_used_count':sum(e not in scores for e in truth),
  'candidate3_scores_default_used_count':sum(e not in scores for e in candidates),
  'rho_mean':float(rho.mean()),'rho_median':float(np.median(rho)),'rho_min':float(rho.min()),'rho_max':float(rho.max()),
  'finite_time_mixing_guaranteed':diag.get('finite_time_mixing_guaranteed'),
  'score_file_sha256':digest(score_path),'candidate_file_sha256':digest(candidate_path),'fitted_file_sha256':digest(fitted_path)}
 row.update(distribution([scores.get(e,default) for e in sorted(truth)],'true3_p'))
 row.update(distribution([scores.get(e,default) for e in sorted(candidates)],'candidate3_p'))
 row.update(distribution([scores.get(e,default) for e in sorted(false)],'false3_p'))
 m3=record['metrics']['per_order']['3']
 if truth and row['true3_p_ge_half_count']!=m3['tp']:errors.append([identifier,'saved_threshold_true_count'])
 if row['false3_p_ge_half_count']!=m3['fp']:errors.append([identifier,'saved_threshold_false_count'])
 if row['candidate3_p_ge_half_count']!=m3['predicted_count']:errors.append([identifier,'saved_threshold_prediction_count'])
 for decision in ['marginal_0.5','feasible_map','joint_map']:
  target=directory/('metrics_'+decision+'.json')
  if target.exists():
   d=json.loads(target.read_text())['per_order']['3']
   row[decision+'_tp3']=d['tp'];row[decision+'_fp3']=d['fp'];row[decision+'_f1_3']=d['f1']
  else:row[decision+'_tp3']=row[decision+'_fp3']=row[decision+'_f1_3']=None
 rows.append(row)
 artifacts.extend([score_path,candidate_path,fitted_path,diagnostic_path])

reports=Path('reports')
table=pd.DataFrame(rows);static=pd.DataFrame(structure)
table.to_csv(reports/'continuation_e5_failure_diagnostics.csv',index=False)
static.to_csv(reports/'continuation_e5_structure_diagnostics.csv',index=False)
def fmt(v):
 if v is None or pd.isna(v):return 'NA'
 return f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
def span(values,integer=False):
 values=[float(v) for v in values if v is not None and not pd.isna(v)]
 if not values:return 'NA'
 if integer:return f'{int(min(values))}–{int(max(values))}'
 return fmt(min(values))+'–'+fmt(max(values))
lines=['# E5失败机制：仅基于已保存输出的评价诊断','',
 '本诊断只读取冻结的真实图/真值、structural_stats、候选支持、保存的后验估计、fitted_background及原有三种决策指标；没有重新拟合、采样、改变阈值、改变先验或重跑性能实验。其用途是解释已出现的失败，不据此选择新的测试集配置。','',
 f"原运行：{run}。检查{len(rows)}次估计模型调用；读取/阈值对应审查异常{len(errors)}项。拟合未收敛或采样警告仍保留，保存的p̂不是未知真实分布下已证明校准的概率。",'',
 '## 1. 结构隐藏与候选歧义','',
 'private pair按照协议统计：一个真三元中的节点对，只有这一条真实超边包含它，计数包含真实二元事件。higher-only列另外忽略二元事件，只考察其他三元重叠。三元nested=0源于L=3已经过滤更大事件，不能据此认为三元没有hidden。','',
 '| 窗口 | 真2/真3 | hidden3 | nested3 | 平均private-pair比例（含D / 仅三元） | 真3中三对全在D | 假候选比例 |',
 '|---|---:|---:|---:|---:|---:|---:|']
for r in structure:
 lines.append(f"| {r['real_dataset_id']} | {r['true_count2']}/{r['true_count3']} | {r['hidden3_count']}/{r['true_count3']} | {r['nested3_count']}/{r['true_count3']} | {fmt(r['mean_private_pair_fraction3_including_dyads'])} / {fmt(r['mean_private_pair_fraction3_higher_only'])} | {r['dyad_supported_triples_count']}/{r['true_count3']} | {fmt(r['false_candidate_fraction3'])} |")
lines+=['',
 '对“三个内部pair均为真实D”的三元事件，删除这些三元、保留D，整个投影图仍完全相同；本次逐窗口验证了这一确定性事实。它直接对应T1的结构非单射：图本身不能判定这些完整超图中哪一个是实际事件集合。模型先验可以偏好某个解释，但不能把偏好称为观测重新提供了已丢失的事件信息。',
 '这里的D是来源数据定义的真实二元事件集合，并不意味着它按独立Bernoulli机制生成。本次未知真实生成分布，因此不能把T2/T7的S0风险公式数值套到这些窗口，也不能从hidden比例单独计算本方法理论最低F1。','',
 '## 2. 保存后验估计为何没有跨越0.5','',
 '下表每行对应一个固定窗口/模型，范围是三个算法seed的描述性范围。真三元为空时其分布为NA。所有候选均来自单独保存的candidate_universe；没有把稀疏scores里缺失的Monte Carlo零估计错误当成非候选。零p̂不被解释为已证明真实后验恰为零。','',
 '| 窗口 | 模型 | 真3 p̂最大值范围 | 真3 p̂中位数范围 | 真3 p̂≥.5个数 | 全候选 p̂最大值范围 | 全候选 p̂中位数范围 | 全候选 p̂≥.5个数 | 后验期望三元数Σp̂范围 |',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for (identifier,method),rs in table.groupby(['real_dataset_id','method'],sort=True):
 lines.append(f"| {identifier} | {method} | {span(rs.true3_p_max)} | {span(rs.true3_p_median)} | {span(rs.true3_p_ge_half_count,True)} | {span(rs.candidate3_p_max)} | {span(rs.candidate3_p_median)} | {span(rs.candidate3_p_ge_half_count,True)} | {span(rs.candidate3_p_sum)} |")
lines+=['',
 '保存的真三元p̂在小学窗口全部低于0.5，机械地解释了预先固定marginal_0.5输出的TP3=0；均匀模型所有候选也未跨越0.5，因此输出为空。节点/社区模型有少量假候选跨过阈值，所以是“无真阳性并有少量误报”，并非所有模型都完全没有预测。',
 'Σp̂是给定已保存边缘估计的后验期望数量估计，使用期望线性性，不要求候选独立。许多低边缘概率与Σp̂>0可以和零阈值输出同时发生，不能把空集合等同于后验在空状态上的概率为1；本诊断没有从边缘概率推算任何联合状态概率。','',
 '## 3. 先验、工作点与因果解释的限制','',
 '本配置的公开参数是prior_degree=1，不是超边存在概率π3=1。n=100时，π3=1/C(99,2)=1/4851≈0.000206143，先验期望三元总数为100/3≈33.33。小学实际三元数123、93是评价端事实，未用于设置或更新该先验；它们的存在不构成直接用真实数量回调先验的授权。',
 '小学均匀模型保存的Σp̂在三seed均值约为82.22、88.14，已经高于公开先验期望33.33，但其所有单候选边缘估计仍低于0.5。这反驳了“空输出说明后验只相信零条三元边”的解释，也说明不能仅凭空集合把失败单独归因于先验稀疏。它与大量候选之间的低边缘概率分散相容；没有对先验/阈值进行干预，不能量化二者的因果贡献。',
 '0.5是预先规定的等代价Hamming工作点，不是F1最优阈值的保证。低于阈值与零TP之间是可直接核对的决策关系；稀疏先验是否是主要原因、调整它是否改善泛化，不能由这些保存分布单独识别。本次没有进行阈值/先验敏感性实验，也没有在真实真值上选阈值。',
 '原有feasible_map/joint_map输出可作为已运行决策的描述，但不据真值挑选最好的一种。小学节点/社区模型的这些MAP近似输出包含少量真阳性和较多误报，见下表；因此marginal工作点确实影响输出形态，但仍不能据此声称已经修复重建。','',
 '| 小学窗口 | 模型 | marginal TP3/FP3均值 | feasible MAP TP3/FP3均值 | joint MAP TP3/FP3均值 |',
 '|---|---|---:|---:|---:|']
for (identifier,method),rs in table[table.source_dataset=='contact-primary-school'].groupby(['real_dataset_id','method'],sort=True):
 vals=[]
 for decision in ['marginal_0.5','feasible_map','joint_map']:
  vals.append(fmt(rs[decision+'_tp3'].mean())+'/'+fmt(rs[decision+'_fp3'].mean()))
 lines.append('| '+identifier+' | '+method+' | '+' | '.join(vals)+' |')
lines+=['',
 '## 4. 来源拓扑与拟合模型的失配','',
 '- 学校事件由20秒接触普通图的最大团定义，再跨窗口去重形成静态超边；同一pair可能在另一个时刻是二元事件。邮件事件由相同sender与timestamp聚合。它们均不由本模型的独立二元/三元Bernoulli机制保证产生。',
 '- 小学假三元候选占比超过0.91，并存在1435/1668候选的大相连分量。重叠使全局覆盖证据只能记一次，可能出现替代解释；但仅凭边缘分布不能证明具体后验相关结构或把低召回归因于某一个计算/统计原因。',
 '- 两个email窗口没有真实三元事件，但唯一假候选获得高保存概率并跨越0.5。模型把罕见密集三角形偏向解释为高阶结构，并不等于来源真的记录过三人共同邮件事件；这构成模型失配/统计证据歧义的实际负结果，不能通过删除窗口掩盖。',
 '- 拟合未收敛与有限时间采样诊断属于额外限制；不能把全部失败只归因于信息论不可辨识性，也不能仅用这些结果断言算法已经达到恢复极限。T1结构非单射、未知分布统计恢复和有限计算是三个不同问题。','',
 '## 产物','',
 '- [逐窗口/模型/seed分布与支持分类CSV](continuation_e5_failure_diagnostics.csv)：54行，含真/假/全部候选分位数、零估计、≥.5数量、保存的π/ρ与质量状态。',
 '- [窗口结构CSV](continuation_e5_structure_diagnostics.csv)：6行，含hidden/nested/private pair、真实D联合覆盖及候选prevalence。',
 '- [分析程序](continuation_e5_failure_analysis.py)：仅重新读取保存结果；不调用任何reconstruct/posterior/fit函数。',
 '- [原E5实际结果报告](continuation_e5_real_report.md)及[冻结数据来源](../docs/real_data_provenance.md)。','']
if errors:lines+=['## 审查异常','',json.dumps(errors,ensure_ascii=False,indent=2),'']
report=reports/'continuation_e5_failure_diagnostics.md';report.write_text('\n'.join(lines))
audit={'run_directory':str(run),'calls_diagnosed':len(rows),'windows':len(structure),'errors':errors,
 'records_sha256':digest(run/'records.json'),'source_provenance_sha256':digest('docs/real_data_provenance.md'),
 'analysis_source_sha256':digest(__file__),'report_sha256':digest(report),
 'csv_sha256':{str(path):digest(path) for path in [reports/'continuation_e5_failure_diagnostics.csv',reports/'continuation_e5_structure_diagnostics.csv']},
 'saved_input_hashes':{str(path):digest(path) for path in artifacts}}
(reports/'continuation_e5_failure_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in audit.items() if k!='saved_input_hashes'},ensure_ascii=False))
print(static[['real_dataset_id','true_count3','hidden3_count','dyad_supported_triples_count','mean_private_pair_fraction3_including_dyads','mean_private_pair_fraction3_higher_only']].to_string(index=False))
print(table.groupby(['real_dataset_id','method'])[['true3_p_max','true3_p_median','true3_p_ge_half_count','candidate3_p_sum']].mean().to_string())
