"""Summarize completed evidence for an explicit, reproducible development decision."""
from pathlib import Path
import argparse,json,math,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SHA='081d63499bde0f951482325ef85315f8bde9172394eca719133a2fb67b5cdd6c'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_run(experiment):
 rs=[r for r in json.loads((ROOT/'reports/stage3/results_manifest.json').read_text())['experiments'] if r['experiment']==experiment]
 if len(rs)!=1 or rs[0]['status']!='completed' or rs[0]['source_sha256']!=SHA:raise ValueError('Unique completed frozen run required')
 r=rs[0];base=ROOT/r['run_id'];index=base/'artifact_index.json'
 if sha(index)!=r['artifact_index_sha256']:raise ValueError('Index changed')
 for name,digest in json.loads(index.read_text()).items():
  if sha(base/name)!=digest:raise ValueError('Artifact changed')
 return r,base,json.loads((base/'records.json').read_text())
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['history','smoke']);a=p.parse_args()
 run,base,rows=load_run('d0_historical' if a.phase=='history' else 'd1_smoke')
 from collections import Counter
 out=dict(source_sha256=SHA,run_id=run['run_id'],run_manifest_sha256=sha(base/'run_manifest.json'),records=len(rows),statuses=dict(Counter(r['status'] for r in rows)),quality_counts=dict(Counter(r.get('quality_status') for r in rows)))
 if a.phase=='history':
  profiles=[json.loads(p.read_text()) for p in sorted(base.glob('instances/*/profile/profile.json'))]
  points=[p for profile in profiles for p in profile['points']]
  zeros=[p['zero_scores'] for p in points if p.get('kappa3',p.get('b'))==0 and 'zero_scores' in p]
  # zero-score field is also present only at b=0; avoid relying on a display alias.
  if not zeros:zeros=[p['zero_scores'] for p in points if 'zero_scores' in p]
  out.update(independent_historical_graphs=len(profiles),profile_points=len(points),profile_point_statuses=dict(Counter(p['status'] for p in points)),zero_score_graphs=len(zeros),max_profile_identity_error=max(p['decomposition']['identity_absolute_error'] for p in points if p.get('decomposition')),max_profile_objective_error=max(p['decomposition']['objective_identity_absolute_error'] for p in points if p.get('decomposition')),max_score_analytic_error=max(max(p['analytic_absolute_errors'].values()) for p in zeros),all_grid_points_finite=all(p.get('objective') is not None and math.isfinite(p['objective']) for p in points))
  out['method_scenarios']=[]
  for scenario in sorted({r['scenario'] for r in rows}):
   for method in sorted({r['method_id'] for r in rows if r['method_id']!='D0-PROFILE'}):
    part=[r for r in rows if r['scenario']==scenario and r['method_id']==method]
    values=np.array([r['estimated_b'] for r in part if r.get('estimated_b') is not None]);errs=np.array([r['b_absolute_error'] for r in part if r.get('b_absolute_error') is not None])
    out['method_scenarios'].append(dict(scenario=scenario,method=method,n=len(part),defined=len(values),mean_b=float(values.mean()) if len(values) else None,sd_b=float(values.std(ddof=1)) if len(values)>1 else None,mae_b=float(errs.mean()) if len(errs) else None,near_zero=sum(r.get('near_zero') is True for r in part)))
  out['allow_new_smoke']=len(profiles)==60 and len(points)==480 and len(zeros)==60 and out['all_grid_points_finite'] and out['max_profile_identity_error']<1e-7 and out['max_profile_objective_error']<1e-7 and out['max_score_analytic_error']<1e-7
  out['interpretation']='Configured numerical mechanism reproduction only. Local scores do not certify global optima; all optimizer and pilot warnings retained.'
  name='historical_review.json'
 else:
  mains=[r for r in rows if r['method_id'] in ['MOM-RE3','MOM-RE4']]
  out.update(independent_new_graphs=len({(r['scenario_id'],r['replicate']) for r in rows}),main_fits=len(mains),main_numeric_errors=[r for r in mains if r['status']!='returned' or r.get('estimated_b') is None],main_persistent_quadrature_warnings=sum(r.get('quadrature_warning') is True for r in mains),main_quadrature_refits=sum(r.get('quadrature_refit') is True for r in mains))
  out['allow_low_cost_core']=out['independent_new_graphs']==50 and len(mains)==100 and not out['main_numeric_errors'] and out['main_persistent_quadrature_warnings']==0
  out['decision_scope']='Allow predeclared low-cost D1 development only if numeric audit passes. Not G1 statistical success, not D2/D3 authorization. Weak identification/fit warnings remain empirical outcomes.'
  name='smoke_decision.json'
 (ROOT/'reports/stage3'/name).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
