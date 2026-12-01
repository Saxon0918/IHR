
"""Reproduce descriptive E5 summaries from frozen saved outputs; no inference."""
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
from math import comb
import hashlib,json
import numpy as np
import pandas as pd
root=Path('.')
runs=list(Path('runs/e5').glob('*/*'))
if len(runs)!=1:raise RuntimeError('Expected the sole continuation E5 run')
run=runs[0]
if not (run/'run_manifest.json').exists():
 print(json.dumps({'status':'waiting_for_completed_manifest'}));raise SystemExit(0)
manifest=json.loads((run/'run_manifest.json').read_text())
config=json.loads((run/'config.json').read_text())
version=json.loads((run/'source_version.json').read_text())
records=json.loads((run/'records.json').read_text())
prepared=json.loads(Path('data/processed/real_continuation_manifest.json').read_text())
source={e['id']:e for e in prepared['prepared']}
expected_sha='592d2c2113d19e59dc484bb7694dd4014aa274ac0c539a556bd388c392eb7615'
errors=[];changed=[];inputs=[];calls={};rows=[]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical_truth(o):
 return hashlib.sha256(json.dumps({'n':o['n'],'hyperedges':sorted({tuple(e) for e in o['hyperedges']})},sort_keys=True,separators=(',',':')).encode()).hexdigest()
for name,sha in version['source_files'].items():
 if not Path(name).exists() or digest(name)!=sha:changed.append(name)
if changed:errors.append(['frozen_source_files_changed',changed])
if version['source_sha256']!=expected_sha:errors.append(['source_version'])
configured={e['id']:e for e in config['datasets']}
for real_id,item in configured.items():
 e=source[real_id]
 if item['graph']!=e['graph'] or item['truth']!=e['truth']:errors.append([real_id,'configured_source_paths'])
 if item.get('source_dataset')!=e['source_dataset'] or item.get('correlation_group')!=e['source_dataset']:errors.append([real_id,'configured_group'])
 if digest(e['graph'])!=e['graph_sha256'] or digest(e['truth'])!=e['truth_sha256']:errors.append([real_id,'prepared_source_hash_changed'])
for case in sorted((run/'instances').iterdir()):
 if not (case/'truth.json').exists():continue
 actual_truth=json.loads((case/'truth.json').read_text());real_id=actual_truth['metadata']['dataset_id']
 e=source[real_id];original_truth=json.loads(Path(e['truth']).read_text())
 actual_graph=json.loads((case/'graph.json').read_text());original_graph=json.loads(Path(e['graph']).read_text())
 if actual_graph!=original_graph or digest(case/'graph.json')!=e['graph_sha256']:errors.append([real_id,'run_graph_source_mismatch'])
 if canonical_truth(actual_truth)!=canonical_truth(original_truth):errors.append([real_id,'run_truth_content_mismatch'])
 projected={a for h in actual_truth['hyperedges'] for a in combinations(sorted(h),2)}
 if projected!={tuple(a) for a in actual_graph['edges']}:errors.append([real_id,'projection_mismatch'])
 if any(len(h)>3 for h in actual_truth['hyperedges']):errors.append([real_id,'above_L'])
 inputs.append({'real_dataset_id':real_id,'source_dataset':e['source_dataset'],'window_index':e['window_index'],
  'prepared_graph_path':e['graph'],'prepared_truth_path':e['truth'],
  'prepared_graph_sha256':e['graph_sha256'],'prepared_truth_sha256':e['truth_sha256'],
  'run_graph_sha256':digest(case/'graph.json'),'run_truth_sha256':digest(case/'truth.json'),
  'canonical_truth_sha256':canonical_truth(actual_truth),'truth_sets_match':canonical_truth(actual_truth)==canonical_truth(original_truth),
  'truth_serialized_hash_differs_due_to_run_metadata':digest(case/'truth.json')!=e['truth_sha256']})
for r in records:
 real_id=r.get('real_dataset_id');e=source.get(real_id)
 if e is None:errors.append(['unknown_real_dataset_id',real_id]);continue
 if r['source_sha256']!=expected_sha:errors.append([real_id,'record_source_hash'])
 if r['input_sha256']!=e['graph_sha256']:errors.append([real_id,'record_input_hash'])
 for field,value in [('source_dataset',e['source_dataset']),('window_index',e['window_index']),('correlation_group',e['source_dataset'])]:
  if r.get(field)!=value:errors.append([real_id,'record_'+field])
 key=(r['instance_id'],r['method'],r['method_seed'])
 calls.setdefault(key,r)
 row={k:r.get(k) for k in ['real_dataset_id','source_dataset','window_index','correlation_group','instance_id',
       'method','method_seed','decision','status','quality_status','error_reason','fit_status','fit_converged',
       'sampling_quality','declared_draws_completed','wall_seconds','cpu_seconds','peak_rss_bytes',
       'information_regime','input_sha256','source_sha256','fitted_parameter_sha256']}
 row.update(n=e['n'],true_count2=e['true_by_size']['2'],true_count3=e['true_by_size']['3'],
            observed_edges=e['projection_edges'],higher_candidates=e['higher_candidates'],max_component=e['max_component'])
 m=r.get('metrics')
 if m:
  p2=m['per_order']['2'];p3=m['per_order']['3'];g=m['global']
  row.update(f1_2=p2['f1'],f1_3=p3['f1'],ap_3=p3['ap'],precision3=p3['precision'],recall3=p3['recall'],
   tp3=p3['tp'],fp3=p3['fp'],fn3=p3['fn'],predicted3=p3['predicted_count'],R2=p2['fp']+p2['fn'],R3=p3['fp']+p3['fn'],
   normalized_risk2=p2.get('normalized_risk'),normalized_risk3=p3.get('normalized_risk'),
   brier3_full=p3.get('brier'),nll3_full=p3.get('nll'),false_clique_fpr3=p3['strata']['false_clique_fpr']['value'],
   hidden_recall2=p2['strata']['hidden_recall']['value'],hidden_recall3=p3['strata']['hidden_recall']['value'],
   projection_violation=g['projection_violation'],jaccard=g['jaccard'],exact=g['exact'])
  if e['true_by_size']['3']==0 and p3['ap'] is not None:errors.append([real_id,r['method'],'email_AP3_not_NA'])
  for order,k in [(2,'2'),(3,'3')]:
   if m['per_order'][k]['true_count']!=e['true_by_size'][k]:errors.append([real_id,'metric_truth_count'])
  feasible_path=run/'instances'/r['instance_id']/r['method']/str(r['method_seed'])/('metrics_feasible_'+r['decision']+'.json')
  if feasible_path.exists():
   fe=json.loads(feasible_path.read_text())['per_order']['3']
   row.update(brier3_feasible=fe.get('brier'),nll3_feasible=fe.get('nll'),ap3_feasible=fe.get('ap'))
 rows.append(row)
final_checks=[]
for key,r in calls.items():
 directory=run/'instances'/r['instance_id']/r['method']/str(r['method_seed'])
 public=json.loads((directory/'public_method_config.json').read_text())
 def forbidden(v):
  if isinstance(v,dict):return any(k in {'truth','true_hyperedges','true_count','true_rho','true_communities'} or forbidden(x) for k,x in v.items())
  if isinstance(v,list):return any(forbidden(x) for x in v)
  return False
 if forbidden(public):errors.append([r['real_dataset_id'],r['method'],'private_key_in_public_config'])
 if r['method'].startswith('estimated_') and (directory/'fitted_background.json').exists():
  fitted=json.loads((directory/'fitted_background.json').read_text());d=json.loads((directory/'diagnostics.json').read_text())
  fit=d.get('background_fit',{});final=fit.get('final_inference',{})
  if fitted.get('input_sha256')!=r['input_sha256']:errors.append([r['real_dataset_id'],'fit_input_hash'])
  if fitted.get('parameter_sha256')!=d.get('fitted_parameter_sha256'):errors.append([r['real_dataset_id'],'fitted_parameter_hash'])
  if not final.get('new_call') or final.get('reused_inner_draws') or not final.get('parameter_posterior_match'):errors.append([r['real_dataset_id'],'independent_final_inference'])
  if d.get('fit_parameter_digest')!=final.get('parameter_digest'):errors.append([r['real_dataset_id'],'final_parameter_digest'])
  req=final.get('requested_config',{})
  if any(req.get(k)!=v for k,v in [('chains',4),('burn_in',500),('samples',1000)]):errors.append([r['real_dataset_id'],'final_draw_config'])
  expected_pi=config['algorithm']['prior_degree']/comb(r['n']-1,2)
  if any(not np.isclose(float(v),expected_pi,rtol=1e-12,atol=1e-15) for v in fitted['pi'].values()):errors.append([r['real_dataset_id'],'public_fixed_prior_changed'])
  final_checks.append({'real_dataset_id':r['real_dataset_id'],'method':r['method'],'method_seed':r['method_seed'],
   'new_call':final.get('new_call'),'declared_draws_completed':final.get('declared_draws_completed'),
   'final_status':final.get('status'),'sampling_quality':final.get('sampling_quality'),'fit_converged':r.get('fit_converged')})
if len(calls)!=6*8*3:errors.append(['call_count',len(calls)])
if len(inputs)!=6:errors.append(['window_count',len(inputs)])
frame=pd.DataFrame(rows)
metrics=['f1_2','f1_3','ap_3','precision3','recall3','fp3','fn3','tp3','predicted3','R2','R3','normalized_risk2','normalized_risk3',
 'brier3_full','nll3_full','brier3_feasible','nll3_feasible','ap3_feasible','false_clique_fpr3','hidden_recall2',
 'hidden_recall3','projection_violation','jaccard','exact','wall_seconds','cpu_seconds','peak_rss_bytes']
def finite_values(rs,field,quality_only=False):
 return [float(r[field]) for r in rs if r.get(field) is not None and np.isfinite(r[field]) and
         (not quality_only or (r['status']=='ok' and r.get('quality_status')=='no_warning'))]
def summarize(rs):
 first=rs[0];out={k:first.get(k) for k in ['real_dataset_id','source_dataset','window_index','correlation_group','method','decision',
 'n','true_count2','true_count3','observed_edges','higher_candidates','max_component']}
 out.update(planned_algorithm_seeds=3,recorded_algorithm_seeds=len({r['method_seed'] for r in rs}),
  output_seeds=sum(r.get('f1_2') is not None or r.get('fp3') is not None for r in rs),
  status_ok_seeds=sum(r['status']=='ok' for r in rs),
  quality_accepted_seeds=sum(r['status']=='ok' and r.get('quality_status')=='no_warning' for r in rs),
  nonconverged_seeds=sum(r.get('quality_status')=='nonconverged' for r in rs),
  status_counts=json.dumps(dict(Counter(r['status'] for r in rs)),sort_keys=True),
  quality_counts=json.dumps(dict(Counter(str(r.get('quality_status')) for r in rs)),sort_keys=True),
  independent_real_networks=1,uncertainty_kind='descriptive_algorithm_seed_range_not_network_CI')
 for metric in metrics:
  vals=finite_values(rs,metric);qualified=finite_values(rs,metric,True)
  out.update({metric+'_mean':float(np.mean(vals)) if vals else None,metric+'_min':min(vals) if vals else None,
              metric+'_max':max(vals) if vals else None,metric+'_sd':float(np.std(vals,ddof=1)) if len(vals)>1 else None,
              metric+'_available_seeds':len(vals),metric+'_quality_accepted_mean':float(np.mean(qualified)) if qualified else None})
 return out
grouped=defaultdict(list)
for row in rows:grouped[(row['real_dataset_id'],row['method'],row['decision'])].append(row)
summaries=[summarize(rs) for key,rs in sorted(grouped.items())]
summary=pd.DataFrame(summaries)
primary=summary[((summary.method.str.startswith('estimated_'))&(summary.decision=='marginal_0.5'))|
                ((~summary.method.str.startswith('estimated_'))&(summary.decision=='set'))].copy()
reports=Path('reports');reports.mkdir(exist_ok=True)
paths=[reports/'continuation_e5_seed_metrics.csv',reports/'continuation_e5_decisions.csv',reports/'continuation_e5_window_method.csv']
frame.to_csv(paths[0],index=False);summary.to_csv(paths[1],index=False);primary.to_csv(paths[2],index=False)
def fmt(v):
 if v is None or pd.isna(v):return 'NA'
 return f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
def display(row,metric):
 v=row[metric+'_mean'];lo=row[metric+'_min'];hi=row[metric+'_max']
 if pd.isna(v):return 'NA'
 return fmt(v)+' ['+fmt(lo)+','+fmt(hi)+']'
status_calls=Counter(r['status'] for r in calls.values());quality_calls=Counter(str(r.get('quality_status')) for r in calls.values())
nonconverged=sum(r.get('quality_status')=='nonconverged' for r in calls.values())
unavailable=sorted({r.get('error_reason') for r in calls.values() if r['status']=='unavailable' and r.get('error_reason')})
lines=['# E5真实数据续跑：实际输出与独立审查','',
 f"实际运行：{run}；manifest状态={manifest['status']}；代码commit={version['code_commit']}，source SHA-256={version['source_sha256']}。本报告仅读取已保存结果，未修改冻结源码、配置或数据，未重跑推断。",'',
 '## 数据来源与输入一致性','',
 '来源、许可未确认状态、固定节点/窗口、原始数据格式和校验和见[冻结来源文档](../docs/real_data_provenance.md)。所有六窗口均按预定规则保留：没有因模型成绩、低事件数、零三元事件或推断困难更换窗口/节点seed。','',
 f"- 核查{len(inputs)}窗口、{len(calls)}方法调用、{len(records)}条决策记录；输入与协议审查异常{len(errors)}项；冻结源文件变化{len(changed)}项。",
 '- 每个run graph的字节SHA与prepared graph一致；prepared truth原文件SHA未变，run truth的n和完整超边集合与之相同。runner添加运行metadata，所以run truth的文件SHA可不同；审计JSON同时保存两者的文件SHA及一致的规范真值内容SHA，没有把metadata差异当成换真值。',
 '- real_dataset_id、source_dataset、window_index、correlation_group均与预处理来源相符；普通方法配置未包含真实标签/背景/真实数量。拟合保存的固定π仍由公开prior_degree=1和n决定。',
 f"- 对已产生拟合结果的{len(final_checks)}次估计调用，核查独立final posterior新调用、不复用inner draws、参数摘要匹配，requested final为4链(500 burn-in+1000 samples)。完成状态和采样诊断仍按实际保存，不将配置保证当成收敛证明。",'',
 '| 来源窗口 | n | 普通边 | 真二元 | 真三元 | 三元候选 | 孤立点 |',
 '|---|---:|---:|---:|---:|---:|---:|']
for e in prepared['prepared']:
 lines.append(f"| {e['id']} | {e['n']} | {e['projection_edges']} | {e['true_by_size']['2']} | {e['true_by_size']['3']} | {e['higher_candidates']} | {e['isolated_nodes']} |")
lines+=['','## 统计单位和质量状态','',
 '- 三种算法seed是同一个真实图上的算法随机性，不是三个独立数据集。同来源两个窗口即使时间不重叠，也共享100节点、背景以及部分静态边/事件；不把六窗口当独立网络bootstrap。',
 '- 下表误差范围全部是三个算法seed的描述性[min,max]，不是网络置信区间，不作显著性检验或总体优越排名。确定性基线的零范围只表示本图输出相同。',
 f"- 调用状态：{json.dumps(dict(status_calls),ensure_ascii=False)}；质量状态：{json.dumps(dict(quality_calls),ensure_ascii=False)}。status=ok仅表示调用返回，另有{nonconverged}次拟合quality_status=nonconverged，全部保留。",
 '- CSV提供全部实际返回输出的均值/范围，以及单独的quality_accepted_mean和可用seed数。不能只展示通过质量筛选的子集而隐藏失败；记录均值也不能解释为全部已收敛。','',
 '## 每窗口/方法主输出','',
 '估计模型主输出固定为marginal_0.5；确定性/外部集合方法为set。完整feasible_map和joint_map另列在决策CSV，不从三种决策中按真实F1选择最好者。AP3仅对实际提供分数且有正例的方法报告。','',
 '| 窗口 | 方法 | F1₂ mean [seed range] | F1₃ mean [seed range] | AP₃ mean [seed range] | 质量通过seed/3 |',
 '|---|---|---:|---:|---:|---:|']
for _,r in primary.sort_values(['real_dataset_id','method']).iterrows():
 if r.true_count3==0:continue
 lines.append(f"| {r.real_dataset_id} | {r.method} | {display(r,'f1_2')} | {display(r,'f1_3')} | {display(r,'ap_3')} | {r.quality_accepted_seeds}/3 |")
lines+=['','## email零三元窗口：真实负例','',
 '两个email窗口真实三元数均为0，所有实际有指标输出的AP3均须为NA。F1₃在真值/预测均空时也为NA，不能写成1；本段主要比较FP3和假候选FPR。','',
 '| 窗口 | 方法 | 预测/误报三元数 mean [seed range] | 假三角形FPR mean [seed range] | AP₃ | 质量通过seed/3 |',
 '|---|---|---:|---:|---:|---:|']
for _,r in primary.sort_values(['real_dataset_id','method']).iterrows():
 if r.true_count3!=0:continue
 lines.append(f"| {r.real_dataset_id} | {r.method} | {display(r,'fp3')} | {display(r,'false_clique_fpr3')} | {fmt(r.ap_3_mean)} | {r.quality_accepted_seeds}/3 |")
def result(real_id,method):
 return primary[(primary.real_dataset_id==real_id)&(primary.method==method)].iloc[0]
hs0=result('contact-high-school-w00-n100','triangles_residual')
hs0u=result('contact-high-school-w00-n100','estimated_uniform')
hs0d=result('contact-high-school-w00-n100','estimated_degree')
hs0b=result('contact-high-school-w00-n100','estimated_degree_block')
hs1d=result('contact-high-school-w01-n100','estimated_degree')
hs1t=result('contact-high-school-w01-n100','triangles_residual')
lines+=['','## 本次观测到的主要结果','',
 '- 小学两个窗口中，三个估计模型的固定marginal_0.5决策F1₃均为0；均匀模型不预测三元边，节点/社区模型产生少量三元误报且没有命中真实三元事件。节点/社区模型的拟合未收敛状态同时保留，不能用该输出证明稳健方法收益。',
 f"- 高中窗口0，TrianglesResidual的F1₃={fmt(hs0.f1_3_mean)}、recall₃={fmt(hs0.recall3_mean)}；estimated_uniform/degree/degree_block的F1₃依次为{fmt(hs0u.f1_3_mean)}/{fmt(hs0d.f1_3_mean)}/{fmt(hs0b.f1_3_mean)}，recall₃为{fmt(hs0u.recall3_mean)}/{fmt(hs0d.recall3_mean)}/{fmt(hs0b.recall3_mean)}。估计模型虽然降低误报数量，也明显降低召回，不能仅凭FP减少宣称优势。",
 f"- 高中窗口1仅有2条真实三元事件；estimated_degree的F1₃={fmt(hs1d.f1_3_mean)}，TrianglesResidual为{fmt(hs1t.f1_3_mean)}，但degree_block的F1₃为0。该局部改善未在其他窗口稳定出现，不能从三个算法seed推成独立网络证据。",
 '- 两个email真实负例中，三个估计模型每个seed均误报唯一的假三角形（FP₃=1、假候选FPR=1）；KL-MDL与三角形规则也误报它，pairwise误报数为0。AP₃始终NA。这些样本未被替换为更有利的阳性窗口。',
 '- 因此，E5当前实际结果不支持“异质背景估计在真实数据上已有稳定优势”这一广泛主张；既有合成证据需与真实数据失配、先验敏感性及拟合/采样质量限制共同报告。','',
 '## 外部方法、范围和研究判断','',
 '- Young 2021不可用情况按实际错误保留，未填充虚构成绩。KL-MDL输出包含公开L=3的适配限制；其默认MDL三元保留偏好与固定三元任务不同，参见[文献交叉核查](../docs/literature_crosscheck.md)。',
 '- L=3下capped MaximalCliques与TrianglesResidual为同一集合规则，不能算作两个独立胜利。实际真实二元/三元事件可能嵌套和隐藏，投影一致不意味着恢复正确。',
 '- 表中真实数据与S0独立生成模型不同，不套用T2–T8数值Oracle界；本报告只有三个来源/六个相关窗口的描述性结果，不能据此证明H2/H3、普适优势、总体SOTA或完整研究完成。',
 '- 原始来源网页许可未明确声明的状态及学校clique/邮件时间聚合的语义限制，仍以冻结来源文档为准。','',
 '实际unavailable错误：','']
for error in unavailable:lines.append('- '+error)
lines+=['','## 产物与复现','',
 '- [每窗口×方法主决策CSV](continuation_e5_window_method.csv)：48行，包含三seed的均值/min/max/SD、可用数、状态与质量通过数。',
 '- [所有决策CSV](continuation_e5_decisions.csv)：保留marginal、feasible MAP与joint MAP。',
 '- [逐seed决策CSV](continuation_e5_seed_metrics.csv)：保留失败/不可用、分阶误差、校准与运行信息；full/feasible分母分别标记。',
 '- [输入与最终推断审计](continuation_e5_audit.json)：源文件、原prepared/run图真值哈希及final调用核查。',
 '- [失败机制评价诊断](continuation_e5_failure_diagnostics.md)：只读取现有真值/结构统计/保存后验，区分结构隐藏、0.5工作点、先验与模型失配；不新增推断或调参。',
 '- [分析源程序](continuation_e5_analysis.py)：在项目根目录运行python reports/continuation_e5_analysis.py，只读取保存结果，不做推断。','']
if errors:lines+=['## 审查异常','',json.dumps(errors,ensure_ascii=False,indent=2),'']
report=reports/'continuation_e5_real_report.md';report.write_text('\n'.join(lines))
audit={'run_directory':str(run),'source_sha256':version['source_sha256'],'code_commit':version['code_commit'],
 'calls':len(calls),'decision_records':len(records),'windows':len(inputs),'sources':len({i['source_dataset'] for i in inputs}),
 'status_calls':dict(status_calls),'quality_calls':dict(quality_calls),'audit_errors':errors,'changed_source_files':changed,
 'input_artifacts':inputs,'final_inference_checks':final_checks,'primary_rows':len(primary),'all_decision_rows':len(summary),
 'records_sha256':digest(run/'records.json'),'manifest_sha256':digest(run/'run_manifest.json'),
 'prepared_manifest_sha256':digest('data/processed/real_continuation_manifest.json'),
 'frozen_provenance_document_sha256':digest('docs/real_data_provenance.md'),
 'report_sha256':digest(report),'csv_sha256':{str(p):digest(p) for p in paths},
 'analysis_source_sha256':digest(__file__) if '__file__' in globals() and Path(__file__).exists() else None}
(reports/'continuation_e5_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in audit.items() if k not in ['input_artifacts','final_inference_checks']},ensure_ascii=False))
print(primary[['real_dataset_id','method','status_ok_seeds','quality_accepted_seeds','f1_3_mean','ap_3_mean','fp3_mean']].to_string(index=False))

