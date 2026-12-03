"""Read-only independent algebra/selection audit of frozen R1 checkpoints.

No IHR solver, population evaluator, simulator or optimization routine is
imported or called. Output is confined to this technical_review directory.
"""
from pathlib import Path
from collections import Counter,defaultdict
import csv,gzip,hashlib,json,math
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parent
RUN=ROOT/'stage4_s2r_runs/r1_technical/51009ea17303/71c4872a74fe'
BASE=Path('/Users/saxon.zhu/PycharmProjects/IHR/stage4_s2_runs/s2b_geometry/980f2f68d7be/06191bc53d66')
SOURCE='71c4872a74fe499c9a5f5fff97d1768d485a1d7f6256b5271c23b9cdfb93c65b'
INPUTS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,expected=None):
    digest=sha(p)
    if expected is not None and digest!=expected:raise AssertionError(f'Hash mismatch: {p}')
    INPUTS[str(p)]=digest
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_text())
def native(x):
    if isinstance(x,np.ndarray):return native(x.tolist())
    if isinstance(x,np.generic):return native(x.item())
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def dump(name,value): (OUT/name).write_text(json.dumps(native(value),ensure_ascii=False,indent=2)+'\n')
def table(name,rows):
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(native(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else native(v) for k,v in r.items()})
def kkt(x,g,n):
    lo=np.array([-8.,0.,0.]);hi=np.array([5.,6.25,min(4.,math.comb(n-1,2))])
    mapping=x-np.clip(x-g,lo,hi)
    legal=bool(np.isfinite(x).all() and np.all(x>=lo) and np.all(x<=hi))
    norm=float(np.max(abs(mapping)))
    return legal and norm<=1e-6,norm,mapping

def canonical(candidate,fit,n):
    x=np.asarray(candidate['theta'],float);s=np.asarray(fit['moment_scales'],float)
    observed=np.asarray(fit['observed_moments'],float)
    g=np.asarray(candidate['values'],float);J=np.asarray(candidate['jacobian'],float)/s[:,None]
    W=np.asarray(fit['weight'],float);r=(observed-g)/s
    q=float(r@(W@r));gradient=-2*(J.T@(W@r))
    passed,norm,mapping=kkt(x,gradient,n)
    # Independent long-double dot arithmetic diagnoses algebraic cancellation
    # only. It does not alter or re-evaluate the saved population integrals.
    wl=W.astype(np.longdouble);rl=r.astype(np.longdouble);jl=J.astype(np.longdouble)
    ql=float(np.dot(rl,wl@rl));gl=np.asarray(-2*(jl.T@(wl@rl)),float)
    R=np.linalg.cholesky(W).T;z=R@r;B=R@J
    qf=float(z@z);gf=-2*B.T@z
    return {'theta':x,'Q':q,'gradient':gradient,'kkt':norm,'passed':passed,
        'stored_Q_error':abs(q-candidate['objective']),
        'stored_gradient_error':float(np.max(abs(gradient-np.asarray(candidate['gradient_full'])))),
        'longdouble_Q_difference':abs(q-ql),'longdouble_gradient_difference':float(np.max(abs(gradient-gl))),
        'factor_Q_difference':abs(q-qf),'factor_gradient_difference':float(np.max(abs(gradient-gf))),
        'scaled_residual_inf':float(np.max(abs(r))),'source':candidate['source']}

freeze=read(ROOT/'reports/stage4/s2r/source_freeze.json')
assert freeze['source_sha256']==SOURCE
for relative,digest in freeze['source_files'].items():
    if sha(ROOT/relative)!=digest:raise AssertionError(f'Frozen numerical source changed: {relative}')
plan=read(RUN/'run_plan.json');assert plan['source']['source_sha256']==SOURCE
manifest=read(RUN/'artifact_manifest.json')
for rel,digest in manifest.items():
    if sha(RUN/rel)!=digest:raise AssertionError(f'R1 artifact bytes changed: {rel}')
summary=read(RUN/'summary.json')
old_rule=read(ROOT/'reports/stage4/s2r/r1_preserved_four_anchor_accessibility.json')
base_index=read(BASE/'artifact_index.json')
anchor_theta={}
for p in old_rule['per_candidate']['EXT3-C10']['points']:
    rel=f"points/{p['point_id']}.json.gz"
    record=read(BASE/rel,base_index[rel])['payload']
    point=record['point'];anchor_theta[(point['n'],point['b'])]=np.asarray(record['theta'],float)

rows=[];warnings=[];anchors=[];ties_examples=[]
for file in sorted((RUN/'targets').glob('*.json.gz')):
    saved=read(file,manifest[str(file.relative_to(RUN))]);f=saved['fit'];r=saved['row'];p=r['public_point'];n=p['n']
    final=canonical(f['chosen_candidate'],f,n)
    assert abs(final['Q']-f['objective'])<=1e-9*max(1,abs(f['objective']))
    assert abs(final['kkt']-f['kkt']['projected_gradient_inf'])<=1e-9*max(1,final['kkt'])
    pool=[canonical(c,f,n) for c in f['candidates'] if c['Q']==128]
    minimum=min(c['Q'] for c in pool)
    tie=[c for c in pool if c['Q']<=minimum+1e-10]
    selected=min(tie,key=lambda c:(float(np.linalg.norm(c['theta']-np.array([0.,1.,.5]))),tuple(c['theta'])))
    assert np.array_equal(selected['theta'],final['theta']),file
    passes=[c for c in tie if c['passed']]
    assert bool(passes)==bool(f['tied_KKT_pass_exists'])
    q=f['quadrature_audit'];res=f['resources'];ph=res['phase_records']
    budget=bool(res['population_calls']<=res['max_population_calls'] and res['wall_seconds']<=res['time_limit'])
    joint=bool(f['legal_output'] and final['passed'] and q['complete'] and not q.get('serious_integration_conflict') and budget)
    assert joint==r['joint_quality']==f['joint_quality']
    lineage=f.get('chosen_source_lineage') or {};term=lineage.get('source_fit_termination') or lineage
    low=[c for c in f['candidates'] if c['Q']==64 and np.array_equal(np.asarray(c['theta']),final['theta'])]
    low_eval=canonical(low[0],f,n) if low else None
    bestpass=min(passes,key=lambda c:c['Q']) if passes else None
    polish_kkt=[a.get('kkt',{}).get('projected_gradient_inf') for a in f['polish_runs']]
    row={'checkpoint':str(file.relative_to(ROOT)),'checkpoint_sha256':sha(file),
        **p,'moment_set':r['moment_set'],'weight_kind':r['weight_kind'],'path':r['path'],
        'status':f['status'],'legal':f['legal_output'],'independent_Q128':final['Q'],
        'independent_KKT':final['kkt'],'kkt_pass':final['passed'],'audit_complete':q['complete'],
        'budget_pass':budget,'joint_pass':joint,'serious_integration_conflict':q.get('serious_integration_conflict'),
        'selected_source':f['chosen_source'],'underlying_source':lineage.get('source'),
        'underlying_optimizer_status':term.get('optimizer_status'),
        'underlying_optimizer_success':term.get('optimizer_success'),
        'underlying_optimizer_message':term.get('optimizer_message'),
        'underlying_nfev':term.get('nfev'),'Q128_minimum':minimum,
        'Q128_tie_count':len(tie),'Q128_tie_KKT_pass_count':len(passes),
        'selected_above_minimum_Q':final['Q']-minimum,
        'chosen_failed_despite_tied_pass':not final['passed'] and bool(passes),
        'selected_distance_to_public_center':float(np.linalg.norm(final['theta']-np.array([0.,1.,.5]))),
        'polish_attempted':q['polish_attempted'],'polish_runs':len(f['polish_runs']),
        'polish_stop_reasons':[a['stop_reason'] for a in f['polish_runs']],
        'polish_KKT_values':polish_kkt,'calls':res['population_calls'],'wall_seconds':res['wall_seconds'],
        'unused_overall_calls':res['max_population_calls']-res['population_calls'],
        'unused_overall_wall_seconds':res['time_limit']-res['wall_seconds'],
        'audit_required':q.get('required_reevaluation_count'),'audit_completed':len(q['rows']),
        'audit_window_seconds':5.,'audit_actual_wall_seconds':ph['audit']['wall_seconds'],
        'audit_failure_reasons':[a.get('reason') for a in f['failures'] if a.get('source')=='Q128_reevaluation'],
        'final_Q64_Q128_gradient_delta_inf':q.get('final_scaled_gradient_delta_inf'),
        'final_Q64_Q128_scaled_moment_delta_inf':q.get('final_scaled_moment_delta_inf'),
        'Q64_saved_samepoint_exists':low_eval is not None,
        'Q64_samepoint_KKT':low_eval['kkt'] if low_eval else None,
        'Q64_Q128_KKT_classification_differs':low_eval['passed']!=final['passed'] if low_eval else None,
        'stored_public_target_distance_postfit_only':r['known_public_target_distance_postfit_only'],
        'selected_b_error_public_technical_target':float(final['theta'][2]-p['b']),
        'selected_v_error_public_technical_target':float(final['theta'][1]-p['v']),
        'canonical_Q_recompute_error':final['stored_Q_error'],
        'canonical_gradient_recompute_error':final['stored_gradient_error'],
        'canonical_factor_gradient_difference':final['factor_gradient_difference'],
        'canonical_longdouble_gradient_difference':final['longdouble_gradient_difference']}
    if bestpass:
        row.update(best_tied_pass_Q=bestpass['Q'],best_tied_pass_KKT=bestpass['kkt'],
            selected_minus_tied_pass_Q=final['Q']-bestpass['Q'],
            selected_to_tied_pass_distance_inf=float(np.max(abs(final['theta']-bestpass['theta']))),
            selected_minus_tied_pass_b=float(final['theta'][2]-bestpass['theta'][2]),
            tied_pass_distance_to_public_center=float(np.linalg.norm(bestpass['theta']-np.array([0.,1.,.5]))))
    causes=[]
    if not final['passed'] and passes:causes.append('original_objective_tie_center_selects_failed_candidate')
    if not q['complete'] and row['audit_failure_reasons']:causes.append('fixed_audit_phase_time_limit_with_overall_capacity_unused')
    if low_eval and low_eval['passed']!=final['passed']:causes.append('Q64_Q128_classification_sensitive_at_selected_point')
    if q.get('serious_integration_conflict'):causes.append('original_integration_threshold_exceeded')
    if not budget:causes.append('overall_budget_exceeded')
    row['supported_cause_tags']=causes
    rows.append(row)
    if not joint:
        warnings.append(row)
        if passes:ties_examples.append({'checkpoint':row['checkpoint'],'point':p,'moment_set':r['moment_set'],
            'path':r['path'],'weight_kind':r['weight_kind'],'selected':final,'best_tied_KKT_pass':bestpass,
            'selected_center_distance':row['selected_distance_to_public_center'],
            'passing_center_distance':row['tied_pass_distance_to_public_center'],
            'norm_of_parameter_shift':row['selected_to_tied_pass_distance_inf'],
            'original_tie_tolerance':1e-10,'explanation':'Saved public center rule selects larger-Q failed candidate within absolute objective tie; alternatives are diagnostic only, not substituted.'})
    if p['a']==5. and p['v']==2.25 and p['b'] in (0.,1.):
        target=anchor_theta[(n,p['b'])];tol=np.array([1e-4,1e-4,1e-5])
        equivalent=[c for c in pool if c['scaled_residual_inf']<=1e-5]
        accessible=[c for c in equivalent if np.all(abs(c['theta']-target)<=tol)]
        selectederr=final['theta']-target
        anchor={'n':n,'b':p['b'],'moment_set':r['moment_set'],'weight_kind':r['weight_kind'],'path':r['path'],
            'reference_theta_from_saved_original_S2b':target,'checkpoint':row['checkpoint'],
            'selected_parameter_error':selectederr,'selected_distance_inf':float(np.max(abs(selectederr))),
            'selected_within_original_access_tolerances':bool(np.all(abs(selectederr)<=tol)),
            'selected_moment_equivalent':final['scaled_residual_inf']<=1e-5,
            'selected_KKT_pass':final['passed'],'selected_joint_pass':joint,
            'discovered_Q128_accessible_candidate_exists':bool(accessible),
            'discovered_accessible_KKT_pass_exists':any(c['passed'] for c in accessible),
            'accessible_candidate_count':len(accessible),
            'best_discovered_parameter_distance_inf':min(float(np.max(abs(c['theta']-target))) for c in pool),
            'largest_verified_b_separation_from_known_target':max((abs(c['theta'][2]-target[2]) for c in equivalent),default=None),
            'new_optimization_or_integration':False,'global_identification_certified':False}
        anchors.append(anchor)

assert len(rows)==104 and len(warnings)==18 and len(anchors)==32
by_path={}
for path in ('R-TRF','R-HYBRID'):
    z=[r for r in rows if r['path']==path]
    by_path[path]={'planned':len(z),'legal':sum(r['legal'] for r in z),'KKT_pass':sum(r['kkt_pass'] for r in z),
        'audit_complete':sum(r['audit_complete'] for r in z),'budget_pass':sum(r['budget_pass'] for r in z),
        'joint_pass':sum(r['joint_pass'] for r in z),'warning':sum(not r['joint_pass'] for r in z)}
    assert by_path[path]['joint_pass']==summary['scores'][path]['joint_passes']
    assert by_path[path]['KKT_pass']==summary['scores'][path]['kkt_passes']
anchor_groups=[]
for path in ('R-TRF','R-HYBRID'):
    for moment,weight in [('RE3','identity'),('EXT3-C10','identity'),('EXT5-C10','identity'),('EXT5-C10','frozen_CAL_Oracle')]:
        z=[r for r in anchors if r['path']==path and r['moment_set']==moment and r['weight_kind']==weight]
        anchor_groups.append({'path':path,'moment_set':moment,'weight_kind':weight,'planned':len(z),
            'selected_parameter_accessible':sum(r['selected_within_original_access_tolerances'] and r['selected_moment_equivalent'] for r in z),
            'discovered_candidate_accessible':sum(r['discovered_Q128_accessible_candidate_exists'] for r in z),
            'discovered_accessible_KKT_pass':sum(r['discovered_accessible_KKT_pass_exists'] for r in z),
            'selected_KKT_pass':sum(r['selected_KKT_pass'] for r in z),'selected_joint_pass':sum(r['selected_joint_pass'] for r in z),
            'maximum_selected_distance_inf':max(r['selected_distance_inf'] for r in z)})
mechanisms={'warning_fits':len(warnings),'unique_warning_target_method_weight_combinations':len({(r['n'],r['a'],r['v'],r['b'],r['moment_set'],r['weight_kind']) for r in warnings}),
    'KKT_failed':sum(not r['kkt_pass'] for r in warnings),'audit_incomplete_with_KKT_pass':sum(r['kkt_pass'] and not r['audit_complete'] for r in warnings),
    'failed_selected_with_tied_pass':sum(r['chosen_failed_despite_tied_pass'] for r in warnings),
    'all_warning_fits_total_budget_pass':all(r['budget_pass'] for r in warnings),
    'samepoint_Q64_Q128_classification_flips':sum(r['Q64_Q128_KKT_classification_differs'] is True for r in warnings),
    'warning_polish_stops':dict(Counter(s for r in warnings for s in r['polish_stop_reasons'])),
    'selected_failed_underlying_stops':dict(Counter(str(r['underlying_optimizer_status']) for r in warnings if not r['kkt_pass'])),
    'severe_integration_conflicts':sum(bool(r['serious_integration_conflict']) for r in rows),
    'cause_counts':dict(Counter(c for r in warnings for c in r['supported_cause_tags'])),
    'failed_selected_source_counts':dict(Counter(r['underlying_source'] for r in warnings if not r['kkt_pass'])),
    'largest_warning_selected_Q':max(r['independent_Q128'] for r in warnings),
    'maximum_failed_selected_to_best_tied_pass_b_displacement':max(abs(r.get('selected_minus_tied_pass_b',0.)) for r in warnings),
    'maximum_failed_selected_to_best_tied_pass_parameter_displacement_inf':max(r.get('selected_to_tied_pass_distance_inf',0.) for r in warnings),
    'every_failed_selected_had_passing_polish_result':all(any(v is not None and v<=1e-6 for v in r['polish_KKT_values']) for r in warnings if not r['kkt_pass'])}
report={'status':'independent_saved_array_and_selection_audit_passed_with_retained_numerical_warnings',
    'source_sha256':SOURCE,'technical_fits':104,'public_points':16,'statistical_sample_size':0,
    'new_optimizations':0,'new_integrations':0,'new_simulations':0,
    'hash_verification':'all files in closed R1 artifact_manifest matched',
    'by_path':by_path,'warning_mechanisms':mechanisms,'main_anchor_summary':anchor_groups,
    'original_access_rule':{'parameter_tolerances_c_v_b':[1e-4,1e-4,1e-5],'scaled_moment_tolerance':1e-5,'Q':128},
    'maximum_saved_Q_recompute_error':max(r['canonical_Q_recompute_error'] for r in rows),
    'maximum_saved_gradient_recompute_error':max(r['canonical_gradient_recompute_error'] for r in rows),
    'maximum_factor_gradient_difference':max(r['canonical_factor_gradient_difference'] for r in rows),
    'maximum_longdouble_gradient_difference':max(r['canonical_longdouble_gradient_difference'] for r in rows),
    'scope':'R1 supports software/core mathematics and limited R2 validation; it does not establish universal KKT/audit reliability, global identification, or statistical superiority.',
    'limitations':['No optimization/integration was rerun.','Main anchor reference coordinates come from original saved S2b points; non-anchor full-coordinate distances reuse the frozen post-fit labels and are not independently recomputed by integration.',
        'Q64/Q128 differences are finite order comparisons, not certified infinite-order errors.','Passing tied candidates are retained diagnostics and never substituted into primary estimates.',
        'These noiseless numerical targets are not independent performance graphs.']}
table('all_r1_fit_audit.csv',rows);table('warning_fit_diagnosis.csv',warnings)
table('main_anchor_accessibility.csv',anchors);table('main_anchor_summary.csv',anchor_groups)
dump('tie_counterexamples.json',ties_examples);dump('independent_r1_technical_review.json',report)
dump('input_manifest.json',INPUTS)
md=['# R1 保存证据独立数值审查','',
'本审查只读取已经闭合的 104 个 R1 技术拟合及其保存矩、Jacobian、权重和候选池。未重新优化、积分或模拟；16 个无噪声公开参数点不是统计性能样本。所有 R1 归档文件哈希匹配，规范目标、梯度、盒映射和原候选 tie 选择独立复算一致。','',
'两个数值路径均为：52/52 合法，44/52 KKT 通过，43/52 联合质量通过。18 个警告拟合对应 9 个不同的目标/矩/权重组合，在两条路径重复出现。R-TRF 的预定技术排序胜出是完全并列后的公开规则；没有数值证据表明 HYBRID 在本矩阵优于 TRF。','',
'16 个 KKT 失败全部在同一 Q128 目标下存在 KKT 通过的原候选，且已按冻结规则尝试精修并得到通过候选。16 个原选中候选的底层停止为 6 次单起点 nfev 用尽、10 次内部 gtol 成功；其中 8 个来自 v=0 临时面。这里仍按完整自由问题检查规范 KKT，未屏蔽临时面梯度。保留的绝对目标 tie 容忍为 1e-10，公共中心规则仍可选择目标稍高、KKT 未通过的旧候选。这里的失败不能解释成没有发现驻点；也不能把通过候选替换为部署结果制造成功。精修输出和原输出同时保存的选择规则本身是未解决的数值研究问题。','',
'另外 2 个警告是 n300、a5、v2.25、b1 的 EXT5 Oracle：KKT 通过且目标约 3.03e-18，但 5 秒 Q128 审计窗口只完成 8/10 个要求的候选。整个拟合仅使用 137/300 次、约 12.4/30 秒；未用整体预算不能抹去局部审计不完整。其复合失败原因为固定阶段资源分配。','',
'四个主锚点的可达性需区分已发现候选与最终返回点。按原 S2b 规则（Q128；c,v,b 容忍 1e-4,1e-4,1e-5；缩放矩差 1e-5），每条路径的 RE3、EXT3、EXT5-I、EXT5 Oracle 均在 4/4 锚点发现可达且 KKT 通过的候选。EXT3 最终返回点仅 3/4 满足该参数可达性规则：n100 强阳性返回点 v 误差约 -4.11e-4、b 误差约 -8.05e-5，虽然存在更准确且 KKT 通过的候选。Oracle 4/4 返回点参数可达、KKT 通过，n300 阳性仍因审计不完整只取得 3/4 联合通过。','',
'部分高 v 边界警告还显示同点 Q64 与 Q128 的 KKT 分类不同。它们未超过原 1e-5 积分梯度差阈值，但该阈值比规范 KKT 1e-6 更宽；因此需要同时报告积分阶数敏感性和 tie 选择，不能单凭一个较小目标值认定所有数值问题都已解决。此有限差分阶数对照不是理想无限阶积分误差认证。','',
'本证据支持核心数学/软件验证后，进入有限的历史主场景 R2 检验；不支持“求解器已普遍可靠”、全域识别或统计优势的结论。R2 是否准入更大矩阵必须独立按冻结门槛判断。','',
'详细完整分母见 `all_r1_fit_audit.csv`，18 个失败机制见 `warning_fit_diagnosis.csv`，32 条主锚点记录见 `main_anchor_accessibility.csv`。']
(OUT/'independent_r1_technical_review.md').write_text('\n'.join(md)+'\n')
(OUT/'analysis_run.log').write_text(json.dumps(native(report),ensure_ascii=False,indent=2)+'\n')
artifacts={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_manifest.json'}
dump('artifact_manifest.json',artifacts)
print(json.dumps(native(report),ensure_ascii=False,indent=2))
