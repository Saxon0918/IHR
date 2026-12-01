
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict
from math import sqrt, exp, comb
import hashlib, json
import numpy as np
import pandas as pd
run_list=list(Path('runs/e1').glob('*/*'))
if len(run_list)!=1: raise RuntimeError('Expected one E1 run')
run=run_list[0]
if not (run/'run_manifest.json').exists():
    print(json.dumps({'status':'waiting','instances_created':sum(1 for _ in (run/'instances').iterdir())}))
    raise SystemExit(0)
manifest=json.loads((run/'run_manifest.json').read_text())
config=json.loads((run/'config.json').read_text())
version=json.loads((run/'source_version.json').read_text())
records=json.loads((run/'records.json').read_text())
by_instance=defaultdict(list)
for r in records: by_instance[r['instance_id']].append(r)
expected_source='a7ce9c84cdb5b00a1f7a47b495b2812c95bc73bdf37fe55b6884431a6b40b746'
errors=[];changed=[];groups=defaultdict(list)
for name,digest in version['source_files'].items():
    f=Path(name)
    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:changed.append(name)
for identifier,rs in sorted(by_instance.items()):
    case=run/'instances'/identifier
    truth=json.loads((case/'truth.json').read_text())
    graph=json.loads((case/'graph.json').read_text())
    theory=json.loads((case/'theory.json').read_text())
    edges={tuple(e) for e in truth['hyperedges']};high={e for e in edges if len(e)==3};dyads={e for e in edges if len(e)==2}
    covered={a for e in high for a in combinations(e,2)};observed={tuple(a) for a in graph['edges']}
    if observed!={a for e in edges for a in combinations(e,2)}:errors.append([identifier,'projection'])
    adj=[set() for _ in range(graph['n'])]
    for i,j in observed:adj[i].add(j);adj[j].add(i)
    triangles=sum(sum(k>j for k in adj[i]&adj[j]) for i,j in observed)
    false3=triangles-len(high);hidden2=len(dyads&covered)
    methods={r['method']:r for r in rs}
    if len(rs)!=5 or set(methods)!=set(config['methods']):errors.append([identifier,'method_count'])
    digest=hashlib.sha256((case/'graph.json').read_bytes()).hexdigest()
    for r in rs:
        if r['source_sha256']!=expected_source:errors.append([identifier,'source_hash'])
        if r['input_sha256']!=digest:errors.append([identifier,'input_hash'])
        if r.get('metrics') is None:continue
        m=r['metrics'];m2=m['per_order']['2'];m3=m['per_order']['3']
        if m2['true_count']!=len(dyads) or m3['true_count']!=len(high):errors.append([identifier,'true_counts'])
        if m['global']['projection_violation']:errors.append([identifier,'prediction_projection'])
        if r['method']=='triangles_residual' and (m2['fp'] or m3['fn'] or m3['fp']!=false3):errors.append([identifier,'T5'])
        if r['method']=='oracle_z' and (m2['fp'] or m2['fn']!=hidden2 or m3['fp'] or m3['fn']):errors.append([identifier,'oracle_z'])
    if methods.get('triangles_residual',{}).get('metrics')!=methods.get('maximal_cliques',{}).get('metrics'):errors.append([identifier,'capped_maximal_equivalence'])
    if all(methods.get(m,{}).get('metrics') for m in ['all_cliques','triangles_residual']):
        a=methods['all_cliques']['metrics']['per_order']['3'];b=methods['triangles_residual']['metrics']['per_order']['3']
        if any(a[k]!=b[k] for k in ['tp','fp','fn']):errors.append([identifier,'all_triangles_equivalence'])
    first=rs[0];p2=first['c2']*first['n']**(-1+first['delta2'])
    n=first['n'];p3=first['c3']*n**(-2+first['delta3'])
    q=-np.expm1((n-2)*np.log1p(-p3));t=np.exp((n-3)*np.log1p(-p3))
    other_q=-np.expm1((n-3)*np.log1p(-p3));r=p2+(1-p2)*other_q
    expected={'expected_m2':comb(n,2)*p2,'expected_m3':comb(n,3)*p3,
      'hidden2':comb(n,2)*p2*q,'false3':comb(n,3)*(1-p3)*r**3,
      'oracle_risk2':comb(n,2)*min(p2,1-p2)*q,
      'oracle_risk3_coord':comb(n,3)*sum(comb(3,m)*t**m*other_q**(3-m)*min(p3,(1-p3)*p2**m) for m in range(4))}
    for key,value in expected.items():
        if not np.isclose(theory[key],value,atol=1e-10,rtol=1e-8):errors.append([identifier,'theory_formula_'+key])
    if truth['n']!=graph['n'] or graph['n']!=n:errors.append([identifier,'node_universe'])
    if not np.isclose(truth['metadata'].get('p2',-1),p2) or not np.isclose(truth['metadata'].get('p3',-1),p3):errors.append([identifier,'generator_probability_metadata'])
    groups[first['condition_id']].append({'id':identifier,'spec':{k:first[k] for k in ['n','delta2','delta3','c2','c3']},
      'methods':methods,'theory':theory,'hidden2':hidden2,'false3':false3,
      'ceiling':exp(len(covered)*np.log1p(-p2)),'m2':len(dyads),'m3':len(high)})
if changed:errors.append(['source_files_changed',changed])
if len(by_instance)!=manifest['generated_networks']:errors.append(['manifest_network_count'])
if len(records)!=manifest['method_decision_records']:errors.append(['manifest_record_count'])
B=int(config.get('bootstrap',2000));seed=int(config.get('seed',20261202))
risk_rows=[];formula_rows=[];details={}
def se(a):return float(np.std(a,ddof=1)/sqrt(len(a))) if len(a)>1 else None
def interval(a):
    a=np.asarray(a);a=a[np.isfinite(a)]
    return tuple(float(v) for v in np.quantile(a,[.025,.975])) if len(a) else (None,None)
def wilson(s,n):
    z=1.959963984540054;p=s/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,c-h),min(1,c+h)
for cid,cases in sorted(groups.items(),key=lambda kv:(kv[1][0]['spec']['n'],kv[1][0]['spec']['delta2'],kv[1][0]['spec']['delta3'])):
    cases=sorted(cases,key=lambda c:c['id']);spec=cases[0]['spec'];R=len(cases);theory=cases[0]['theory']
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(hashlib.sha256(cid.encode()).hexdigest()[:8],16)]))
    indices=rng.integers(0,R,size=(B,R))
    arrays={key:np.asarray([c[key] for c in cases],dtype=float) for key in ['hidden2','false3','ceiling','m2','m3']}
    boots={key:a[indices].mean(axis=1) for key,a in arrays.items()}
    total=spec['delta2']+spec['delta3'];phase='critical' if abs(total)<1e-12 else 'positive' if total>0 else 'negative'
    f={'condition_id':cid,**spec,'networks':R,'delta_sum':total,'hidden_boundary_phase':phase}
    for key in ['hidden2','false3']:
        lo,hi=interval(boots[key])
        f.update({key+'_mean':float(arrays[key].mean()),key+'_se':se(arrays[key]),key+'_bootstrap_low':lo,
          key+'_bootstrap_high':hi,key+'_theory':theory[key],key+'_mean_minus_theory':float(arrays[key].mean()-theory[key]),
          key+'_all_observed_zero':bool(np.all(arrays[key]==0))})
    lo,hi=interval(boots['ceiling'])
    f.update(oracle_ceiling_mean=float(arrays['ceiling'].mean()),oracle_ceiling_se=se(arrays['ceiling']),
      oracle_ceiling_bootstrap_low=lo,oracle_ceiling_bootstrap_high=hi,
      theory_expected_m2=theory['expected_m2'],theory_expected_m3=theory['expected_m3'],
      oracle_ceiling_asymptotic_reference=exp(-spec['c2']*spec['c3']/2) if phase=='critical' else 0. if phase=='positive' else 1.)
    formula_rows.append(f);details[cid]={'cases':cases,'arrays':arrays,'boots':boots}
    for method in config['methods']:
        rs=[case['methods'].get(method,{}) for case in cases]
        if any(r.get('metrics') is None for r in rs):
            errors.append([cid,method,'missing_metrics']);continue
        row={'condition_id':cid,**spec,'method':method,'information_regime':rs[0]['information_regime'],
          'networks':R,'bootstrap_resamples':B,'bootstrap_unit':'independent_network','bootstrap_seed_base':seed,
          'shared_condition_bootstrap_indices':True,'failed_networks':sum(r['status']!='ok' for r in rs),
          'hidden_boundary_phase':phase}
        for key in ['oracle_ceiling_mean','oracle_ceiling_se','oracle_ceiling_bootstrap_low','oracle_ceiling_bootstrap_high']:row[key]=f[key]
        for order in [2,3]:
            k=str(order);loss=np.asarray([r['metrics']['per_order'][k]['fp']+r['metrics']['per_order'][k]['fn'] for r in rs],dtype=float)
            count=arrays['m'+k];boot=loss[indices].mean(axis=1);lo,hi=interval(boot)
            bound=theory['oracle_risk2' if order==2 else 'oracle_risk3_coord']
            applicable=order==2 or rs[0]['information_regime']!='oracle_structure'
            row.update({f'R{order}_mean':float(loss.mean()),f'R{order}_se':se(loss),f'R{order}_bootstrap_low':lo,f'R{order}_bootstrap_high':hi,
              f'R{order}_all_observed_zero':bool(np.all(loss==0)),f'theory_oracle_bound{order}':bound,f'bound{order}_applicable':applicable,
              f'bound{order}_inapplicable_reason':None if applicable else 'true_Z_given_including_target_higher_candidate',
              f'R{order}_excess_mean':float(loss.mean()-bound) if applicable else None,
              f'R{order}_excess_bootstrap_low':lo-bound if applicable else None,f'R{order}_excess_bootstrap_high':hi-bound if applicable else None,
              f'true_count{order}_sum':int(count.sum()),f'true_count{order}_mean':float(count.mean()),f'theory_expected_m{order}':theory['expected_m'+k]})
            den=count[indices].sum(axis=1)
            ratio=np.divide(loss[indices].sum(axis=1),den,out=np.full(B,np.nan),where=den>0)
            elo,ehi=interval(ratio)
            row.update({f'ell{order}_ratio_of_sums':float(loss.sum()/count.sum()) if count.sum() else None,
              f'ell{order}_bootstrap_low':elo,f'ell{order}_bootstrap_high':ehi,f'ell{order}_bootstrap_valid_replicates':int(np.isfinite(ratio).sum())})
            success=sum(r['metrics']['per_order'][k]['exact'] for r in rs);wlo,whi=wilson(success,R)
            row.update({f'exact{order}_successes':int(success),f'exact{order}_rate':success/R,f'exact{order}_wilson_low':wlo,f'exact{order}_wilson_high':whi})
        success=sum(r['metrics']['global']['exact'] for r in rs);wlo,whi=wilson(success,R)
        row.update(exact_successes=int(success),exact_rate=success/R,exact_wilson_low=wlo,exact_wilson_high=whi)
        risk_rows.append(row)
risk=pd.DataFrame(risk_rows);checks=pd.DataFrame(formula_rows)
reports=Path('reports');reports.mkdir(exist_ok=True)
risk_path=reports/'e1_theory_summary.csv';check_path=reports/'e1_formula_checks.csv'
risk.to_csv(risk_path,index=False);checks.to_csv(check_path,index=False)
def fmt(v):
    if v is None or not np.isfinite(v):return 'NA'
    return f'{v:.3g}' if v!=0 and abs(v)<1e-3 else f'{v:.4f}'
def ci(lo,hi):return '['+fmt(lo)+', '+fmt(hi)+']'
lines=['# E1 理论 smoke 的实际结果与独立审查','',
 f"本报告分析已完成运行 {run}；run manifest 状态为 {manifest['status']}。代码 commit：{version['code_commit']}；source SHA-256：{version['source_sha256']}。所有数值来自本次保存的逐实例结果；未追加网络或运行其他推断。",'',
 '## 1. 实际覆盖与审查','',
 f"- n={config['n']}；δ₂、δ₃均取{config['delta2']}；c₂=c₃=1；每格{config['repetitions']}个独立网络，共{len(groups)}条件、{len(by_instance)}网络、{len(records)}次方法执行。这是smoke，完整网格和更高重复数未运行。",
 f"- 方法：{', '.join(config['methods'])}。oracle_z被给出真实高阶结构，只作二元隐藏机制诊断，不进入公平方法排名。",
 f"- 生成失败{manifest['generation_failures']}；方法非ok记录{sum(r['status']!='ok' for r in records)}；独立审查异常{len(errors)}项；记录所列源文件变化{len(changed)}项。",
 '- 逐图审查了graph/truth投影、输入与source SHA、每图五方法、真实分阶数量、TrianglesResidual的FP₂=0/FN₃=0、独立枚举假三角形数量、oracle_z的二元FN等于隐藏数且三元无误，以及输出投影一致。',
 '- L=3下，capped MaximalCliques与TrianglesResidual按定义等价，逐图指标也一致；AllCliques的三元部分同为全部三角形，不能将它们视为三个独立三元算法胜利。','',
 '完整数据：[逐条件公式核查CSV](e1_formula_checks.csv)；[逐条件×方法风险、excess与精确率CSV](e1_theory_summary.csv)。','',
 '分析源程序：[e1_analysis_source.py](e1_analysis_source.py)。在项目根目录运行 python reports/e1_analysis_source.py 可从原始记录重新生成本报告与CSV；输入/输出哈希见 e1_theory_audit.json。','',
 '## 2. 隐藏数与假三角形的有限规模理论期望','',
 '下表按n汇总25个固定参数格，每格等权。MCSE由各格网络内样本方差分层合并；没有把不同参数格的均值差异算作蒙特卡洛噪声。每格仅10网络，样本MCSE和percentile bootstrap都是有限样本估计。','',
 '| n | 网络数 | 隐藏数实测均值 ± MCSE | 隐藏数理论均值 | 假三角形实测均值 ± MCSE | 假三角形理论均值 |',
 '|---:|---:|---:|---:|---:|---:|']
for n in config['n']:
    ds=[d for d in details.values() if d['cases'][0]['spec']['n']==n];N=sum(len(d['cases']) for d in ds);v={}
    for key in ['hidden2','false3']:
        v[key]=(sum(d['arrays'][key].sum() for d in ds)/N,
          sqrt(sum(len(d['cases'])*np.var(d['arrays'][key],ddof=1) for d in ds))/N,
          sum(len(d['cases'])*d['cases'][0]['theory'][key] for d in ds)/N)
    h,f=v['hidden2'],v['false3']
    lines.append(f"| {n} | {N} | {fmt(h[0])} ± {fmt(h[1])} | {fmt(h[2])} | {fmt(f[0])} ± {fmt(f[1])} | {fmt(f[2])} |")
lines+=['',f"{int(checks.hidden2_all_observed_zero.sum())}个条件的隐藏数、{int(checks.false3_all_observed_zero.sum())}个条件的假三角形在10次中均为零；MCSE与经验bootstrap可退化为零。零观测不能否定正理论期望，也不能证明风险为零。CSV保留每格理论值、偏差和零事件标记；不把逐点落在95%区间内作为确定性PASS/FAIL。",'',
 '## 3. Oracle ceiling与联合精确恢复','',
 '每张真实高阶结构按不同覆盖pair的集合计算(1-p₂)^|C₃|，再在独立网络间取均值，没有使用pair覆盖相互独立的近似。ceiling区间是按网络的2000次percentile bootstrap。临界渐近参考exp(-1/2)=0.60653066；有限n与10网络估计不必单调。','',
 '| δ₂ | δ₃ | n | ceiling均值 [95% bootstrap] | Oracle exact成功/10 [95% Wilson] |',
 '|---:|---:|---:|---:|---:|']
for d2,d3 in [(-.4,.4),(0.,0.),(.4,-.4)]:
    for n in config['n']:
        f=checks[(checks.n==n)&(checks.delta2==d2)&(checks.delta3==d3)].iloc[0]
        r=risk[(risk.n==n)&(risk.delta2==d2)&(risk.delta3==d3)&(risk.method=='oracle_z')].iloc[0]
        lines.append(f"| {d2} | {d3} | {n} | {fmt(f.oracle_ceiling_mean)} {ci(f.oracle_ceiling_bootstrap_low,f.oracle_ceiling_bootstrap_high)} | {int(r.exact_successes)}/10 {ci(r.exact_wilson_low,r.exact_wilson_high)} |")
lines+=['','下面分别对δ₂+δ₃为负、零、正的固定参数格等权平均ceiling，仅描述已运行网格，不视为单一同分布总体。','',
 '| δ₂+δ₃ | n=50 | n=100 | n=300 | 渐近机制参考 |','|---|---:|---:|---:|---|']
for phase,label,ref in [('negative','<0','此隐藏上界趋于1，未给充分条件'),('critical','=0','固定c₂=c₃=1时趋于0.60653'),('positive','>0','固定参数点上此上界趋于0')]:
    vals=[checks[(checks.n==n)&(checks.hidden_boundary_phase==phase)].oracle_ceiling_mean.mean() for n in config['n']]
    lines.append('| '+label+' | '+' | '.join(fmt(v) for v in vals)+' | '+ref+' |')
lines+=['','0/10的Wilson区间约为[0,0.2775]，10/10约为[0.7225,1]；不能据此把真实概率认定为0或1。oracle_z实际成功率也可能暂时高于ceiling的MC均值，两者都有抽样误差。','',
 '## 4. TrianglesResidual逐阶ratio-of-sums','',
 'ℓ̂k=Σ(FPk+FNk)/Σ真实k阶超边数；不是逐图normalized_risk的均值。下列代表点取自已固定网格，其余格点及网络bootstrap区间见CSV。','',
 '| δ₂ | δ₃ | n | ℓ̂₂ | ℓ̂₃ | 联合exact成功/10 | 理论性质 |','|---:|---:|---:|---:|---:|---:|---|']
for d2,d3,label in [(-.4,-.4,'T5联合exact充分区'),(.2,.2,'T3排除联合exact；T5 near-exact充分区'),(-.4,.4,'T3临界；T5 near-exact充分区'),(.4,-.4,'T3临界；T5不保证near-exact'),(.6,0.,'T3排除联合exact；T5不保证near-exact')]:
    for n in config['n']:
        r=risk[(risk.n==n)&(risk.delta2==d2)&(risk.delta3==d3)&(risk.method=='triangles_residual')].iloc[0]
        lines.append(f"| {d2} | {d3} | {n} | {fmt(r.ell2_ratio_of_sums)} | {fmt(r.ell3_ratio_of_sums)} | {int(r.exact_successes)}/10 | {label} |")
lines+=['','有限n结果可检查机制与公式、观察若干区域的风险趋势；只观察三个n、每格10网络，不能证明渐近定理、完整相图、最优阈值或算法最优性。联合exact和归一化错误趋小是不同要求。','',
 '## 5. R₂/R₃与未裁剪excess','',
 f"风险CSV共{len(risk)}行（75条件×5方法），保存R₂/R₃网络期望错误数估计、MCSE、bootstrap95%区间、T2/T7有限界及mean-minus-bound excess和区间。同condition五方法复用相同网络重采样索引，B={B}，基础seed={seed}，条件种子为condition_id的SHA-256前8位。区间是探索性的边际区间，未作多重比较校正。",
 f"共有{int((risk.R2_excess_mean<0).sum())}行二元excess、{int((risk.R3_excess_mean<0).sum())}行适用的三元excess样本均值为负，全部保留。期望下界不要求每个有限重复样本的excess非负；全零错误样本的percentile bootstrap可能退化为负区间，不能据此宣称击穿理论界。CSV包含all_observed_zero标记。",'',
 'T2二元界适用于本次五方法；oracle_z给定真实Z后使用条件Oracle二元规则，其理论期望excess为0。T7高阶界不适用于直接给出完整Z的oracle_z，因此它的bound3_applicable=False、R₃ excess为NA；R₃=0仍如实保存，不将它与T7界作违规比较。','',
 '## 6. 研究判断与限制','',
 '- 本次检验H1隐藏机制、T2/T4有限公式和T5估计器性质；给出真实Z的Oracle不代表实际重建性能。',
 '- E1没有执行未知背景主模型、全局后验与局部评分对照、真实数据或非同源压力测试；不能据此宣称H2/H3成立、MVP完成或具有原创性。',
 '- 必要区、充分区和未知区须分别绘制；δ₂+δ₃<0只解除该隐藏障碍，不能标为“可恢复”。',
 '- 失败、超时、截断与生成异常均以manifest和原记录为准；本报告不删除条件、不选择最佳种子，也未追加网络。','']
if errors:lines+=['## 审查异常','',json.dumps(errors,ensure_ascii=False,indent=2),'']
report_path=reports/'e1_theory_report.md';report_path.write_text('\n'.join(lines))
audit={'run_directory':str(run),'source_sha256':version['source_sha256'],'code_commit':version['code_commit'],
 'networks_audited':len(by_instance),'method_records_audited':len(records),'conditions':len(groups),
 'status_counts':dict(Counter(r['status'] for r in records)),'audit_errors':errors,'changed_source_files':changed,
 'bootstrap_resamples':B,'bootstrap_seed_base':seed,'risk_rows':len(risk),'formula_rows':len(checks),
 'run_manifest_sha256':hashlib.sha256((run/'run_manifest.json').read_bytes()).hexdigest(),
 'records_sha256':hashlib.sha256((run/'records.json').read_bytes()).hexdigest(),
 'analysis_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if '__file__' in globals() and Path(__file__).exists() else None,
 'report_sha256':hashlib.sha256(report_path.read_bytes()).hexdigest(),
 'csv_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [risk_path,check_path]}}
(reports/'e1_theory_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(audit,ensure_ascii=False))
print(checks.groupby('n')[['hidden2_mean','hidden2_theory','false3_mean','false3_theory']].mean().to_string())
print(risk[(risk.method=='triangles_residual')&(risk.delta2==.2)&(risk.delta3==.2)][['n','ell2_ratio_of_sums','ell3_ratio_of_sums','exact_successes']].to_string(index=False))

