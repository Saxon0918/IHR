"""Audit saved S2c linear/QP and prespecified Oracle extras; no refitting."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path

import numpy as np

from audit_geometry_outputs import read_json,file_hash,SCALES
from audit_oracle_outputs import SETS


def audit(run):
    run=Path(run).resolve();issues=[];linear=defaultdict(list);restricted=defaultdict(list);starts=defaultdict(list)
    scenarios={};status=Counter();maximum=Counter();raw_count=0;extras_count=0
    saved=read_json(run/'public_start_grids/n100.json.gz');public=saved['public_config']
    lower=np.array(public['parameter_bounds']['lower']);upper=np.array(public['parameter_bounds']['upper'])
    def close(a,b,label,atol=1e-7):
        if np.asarray(a).shape!=np.asarray(b).shape or not np.allclose(a,b,atol=atol,rtol=1e-9):issues.append(label)
    def verify_qp(record,J,W,epsilon,lo,hi,label):
        if record['status']!='ok':status['QP_'+record['status']]+=1;return None
        d=np.asarray(record['solution']);H=J.T@W@J;gradient=2*(H@d-J.T@W@epsilon)
        feasible=bool(np.all(d>=lo-1e-8) and np.all(d<=hi+1e-8))
        mapping=d-np.clip(d-gradient,lo,hi);error=float(np.max(abs(mapping)))
        maximum['QP_projected_gradient']=max(maximum['QP_projected_gradient'],error)
        if not feasible or error>1e-6 or record['kkt']['status']!='ok':issues.append('Independent local QP feasibility/KKT differs '+label)
        close(record['H'],H,'QP H differs '+label)
        status['QP_ok']+=1
        return d
    for path in sorted((run/'graphs').glob('*/*.json.gz')):
        payload=read_json(path);s=payload['scenario'];sid=s['id'];scenarios[sid]=s;rep=payload['replicate'];raw_count+=1
        truth=np.array([s['alpha']+math.log(s['n']-1),s['tau']**2,s['b']]);X=np.asarray(payload['observed_moments_recomputed_from_G'])
        reference=payload['population_true_reference'];g=np.asarray(reference['values']);J0=np.asarray(reference['jacobian'])
        for name,diagnostic in payload['linear_diagnostics'].items():
            moment=diagnostic['moment_set'];ix=SETS[moment];scale=SCALES[ix];J=J0[ix]/scale[:,None];eps=(X[ix]-g[ix])/scale
            W=np.asarray(diagnostic['weight']);record=diagnostic['linear'];status['linear_'+record['status']]+=1
            if record['status']!='ok':continue
            root=np.linalg.cholesky(W).T;A=np.linalg.lstsq(root@J,root,rcond=1e-10)[0];d=A@eps
            S=np.asarray(payload['oracle_weights'][moment]['covariance_scaled'])
            close(record['A'],A,'Local linear A differs '+sid+' '+name);close(record['linear_error'],d,'Local linear error differs '+sid+' '+name)
            close(record['variance'],A@S@A.T,'Local variance/covariance units differ '+sid+' '+name)
            close(diagnostic['unconstrained_estimate'],truth+d,'Unconstrained local estimate differs '+sid+' '+name)
            box=verify_qp(diagnostic['translated_box'],J,W,eps,lower-truth,upper-truth,sid+' '+name+' translated')
            lo=np.full(3,-np.inf);hi=np.full(3,np.inf);lo[np.isclose(truth,lower,atol=1e-10,rtol=0)]=0;hi[np.isclose(truth,upper,atol=1e-10,rtol=0)]=0
            cone=verify_qp(diagnostic['tangent_cone'],J,W,eps,lo,hi,sid+' '+name+' cone')
            if box is not None:close(diagnostic['translated_box_estimate'],truth+box,'Translated estimate differs '+sid+' '+name)
            if cone is not None:close(diagnostic['tangent_cone_estimate'],truth+cone,'Cone estimate differs '+sid+' '+name)
            linear[sid,name].append({'replicate':rep,'linear_b_error':float(d[2]),'translated_box_b_error':float(box[2]) if box is not None else None,
                'tangent_cone_b_error':float(cone[2]) if cone is not None else None,'conditional_CAL_b_variance':float(record['variance'][2][2])})
        for name,fit in payload['extra_oracle_fits'].items():
            extras_count+=1;status['extra_'+name+'|'+fit['status']]+=1
            if not fit.get('legal_output'):continue
            if name=='S2-ORACLE-START':
                main=payload['fits']['S2-ORACLE-W'];starts[sid].append({'replicate':rep,'objective_true_minus_main':fit['objective']-main['objective'],
                    'b_true_minus_main':fit['estimate']['b']-main['estimate']['b'],'main_KKT':main['kkt']['status'],'true_start_KKT':fit['kkt']['status']})
                continue
            fixed=fit['fixed_coordinates'];close([fixed['0'],fixed['1']],truth[:2],'Restricted background differs '+sid+' '+name)
            if not fit['kkt'].get('conditional_on_fixed_coordinates'):issues.append('Restricted KKT must be conditional '+sid+' '+name)
            counterpart={'RESTRICTED-RE3-I':'B1','RESTRICTED-EXT5-C10-I':'B3','RESTRICTED-EXT5-C10-ORACLE-W':'S2-ORACLE-W'}.get(name)
            main=payload['fits'][counterpart] if counterpart else None
            restricted[sid,name].append({'replicate':rep,'b_error':fit['estimate']['b']-s['b'],'KKT_ok':fit['kkt']['status']=='ok',
                'matched_main_method':counterpart,'matched_main_b_error':main['estimate']['b']-s['b'] if main else None,
                'restricted_minus_main_objective':fit['objective']-main['objective'] if main else None})
    local=[]
    for (sid,name),rows in sorted(linear.items()):
        metrics={}
        for key in ('linear_b_error','translated_box_b_error','tangent_cone_b_error'):
            values=np.array([r[key] for r in rows if r[key] is not None]);metrics[key]={'defined':len(values),'bias':float(values.mean()),'MAE':float(np.mean(abs(values))),'MSE':float(np.mean(values**2))}
        local.append({'scenario':scenarios[sid],'name':name,'planned':30,'defined_graphs':len(rows),'metrics':metrics,
            'conditional_CAL_b_variance':rows[0]['conditional_CAL_b_variance'],'is_finite_sample_MSE_lower_bound':False,'is_deployable_estimator':False})
    anchored=[]
    for (sid,name),rows in sorted(restricted.items()):
        errors=np.array([r['b_error'] for r in rows]);main=np.array([r['matched_main_b_error'] for r in rows if r['matched_main_b_error'] is not None])
        objectives=[r['restricted_minus_main_objective'] for r in rows if r['restricted_minus_main_objective'] is not None]
        anchored.append({'scenario':scenarios[sid],'name':name,'planned_prefix':10,'defined':len(rows),'MAE':float(abs(errors).mean()),'MSE':float(np.mean(errors**2)),
            'conditional_KKT_ok':sum(r['KKT_ok'] for r in rows),'matched_main_method':rows[0]['matched_main_method'],
            'matched_main_same_first10_MAE':float(abs(main).mean()) if len(main) else None,'matched_main_same_first10_MSE':float(np.mean(main**2)) if len(main) else None,
            'restricted_objective_better_than_main_by_over_1e_10':sum(x < -1e-10 for x in objectives),
            'minimum_restricted_minus_main_objective':min(objectives) if objectives else None,
            'unrestricted_RE3_Oracle_weight_main_was_not_scheduled':name=='RESTRICTED-RE3-ORACLE-W','is_deployable_estimator':False})
    if raw_count!=360:issues.append('Full360 raw graphs required for closed mechanism audit')
    if extras_count!=90:issues.append('Prespecified extra denominator must be90')
    return {'schema':'IHR-S2-C-independent-mechanism-audit-v1','run_directory':str(run),'raw_graphs':raw_count,'extra_fits':extras_count,
        'closed_summary_sha256':file_hash(run/'oracle_summary.json'),'status_counts':dict(status),'maximum_errors':dict(maximum),
        'local_linear_and_QP':local,'fixed_true_background_prefix10':anchored,'prespecified_true_start_prefix5':dict(starts),
        'qualification':'Local linear and QP risks are Oracle approximations, not lower bounds on nonlinear MSE. Restricted fits know true background. RE3 Oracle-weight restricted has no matched unrestricted main fit; do not invent one.',
        'no_new_fitting_or_simulation':True,'only_saved_QP_solutions_checked_by_feasibility_KKT_and_linear_algebra':True,
        'issues':issues,'audit_status':'passed' if not issues else 'issues_found'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_directory',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args();result=audit(args.run_directory)
    if args.output:
        p=args.output.resolve()
        if p.exists() or p.is_relative_to(args.run_directory.resolve()):raise ValueError('Write a new report outside runtime evidence')
        p.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('local_linear_and_QP','fixed_true_background_prefix10','prespecified_true_start_prefix5')},ensure_ascii=False,allow_nan=False))
