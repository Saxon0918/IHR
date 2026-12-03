"""Independent read-only S2c audit of raw graph checkpoints and closed risks.

No study controller, optimizer, population kernel, or simulator is imported.
The only optional output is a new report outside the immutable runtime tree.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from audit_geometry_outputs import digest,file_hash,read_json,csv_rows,SCALES


METHODS=('B0','B1','N1','B3','S2-ORACLE-W','RE4-I','RE4-ORACLE-W')
MOMENTS={'B0':'RE3','B1':'RE3','N1':'EXT3-C10','B3':'EXT5-C10',
    'S2-ORACLE-W':'EXT5-C10','RE4-I':'RE4','RE4-ORACLE-W':'RE4'}
SETS={'RE3':[0,1,2],'RE4':[0,1,2,3],'EXT3-C10':[0,4,7],'EXT5-C10':[0,4,5,2,7]}
ORACLE={'S2-ORACLE-W','RE4-ORACLE-W'}


def observed_from_edges(n,edges):
    neighbors=[set() for _ in range(n)]
    for i,j in edges:neighbors[i].add(j);neighbors[j].add(i)
    degrees=np.array(list(map(len,neighbors)),dtype=float);triangles=[]
    for i in range(n):
        for j in neighbors[i]:
            if j>i:triangles.extend((i,j,k) for k in neighbors[i]&neighbors[j] if k>j)
    result=[degrees.mean(),float(np.mean(degrees*(degrees-1))),3*len(triangles)/n,
        float(np.mean(degrees*(degrees-1)*(degrees-2)))]
    choose=lambda a,m:math.comb(a,m) if a>=m else 0
    for fraction in (.1,.3):
        m=int(math.floor(fraction*(n-1)+.5));den=math.comb(n-1,m)
        result.append(sum(choose(n-1-len(row),m)/den for row in neighbors)/n)
    union_sizes=[len(neighbors[i]|neighbors[j]|neighbors[k])-3 for i,j,k in triangles]
    for fraction in (.05,.1,.2):
        m=int(math.floor(fraction*(n-3)+.5));den=math.comb(n-3,m)
        result.append(3/n*sum(choose(n-3-L,m)/den for L in union_sizes))
    return np.array(result)


def finite_number(value):
    if value in (None,''):return None
    x=float(value);return x if math.isfinite(x) else None


def public_roster_from_saved_inputs(n,X,name,W,grid,public,fit):
    """Reconstruct the frozen public/graph-derived roster without true theta."""
    ix=SETS[name];scale=SCALES[ix];center=np.asarray(public['tie_center']);parameter_scale=np.asarray(public['parameter_scales'])
    lo=np.asarray(public['parameter_bounds']['lower']);hi=np.asarray(public['parameter_bounds']['upper']);nearest=[]
    for row in grid:
        theta=np.asarray(row['theta']);residual=(X[ix]-np.asarray(row['values'])[ix])/scale
        if np.any(theta<lo) or np.any(theta>hi):continue
        nearest.append((float(residual@W@residual),float(np.linalg.norm((theta-center)/parameter_scale)),theta))
    explicit=[r for r in fit.get('candidates',[]) if r.get('source')=='explicit_start']
    explicit.sort(key=lambda r:(r['objective'],np.linalg.norm((np.asarray(r['theta'])-center)/parameter_scale)))
    extras=[np.asarray(r['theta']) for r in explicit]+[r[2] for r in sorted(nearest,key=lambda r:r[:2])[:2]]
    fixed=[np.clip(np.asarray(r),lo,hi) for r in public['initializations']];maximum=min(6,public['max_starts'])
    slots=max(0,min(2,maximum-min(len(fixed),maximum)));roster=[]
    for theta in extras:
        if not any(np.array_equal(theta,old) for old in roster):roster.append(theta)
        if len(roster)>=slots:break
    if slots==0:roster=[]
    for theta in fixed:
        if len(roster)>=maximum:break
        if not any(np.array_equal(theta,old) for old in roster):roster.append(theta)
    return [r.tolist() for r in roster]


def audit(run):
    run=Path(run).resolve();root=run.parents[3];issues=[]
    def check(condition,message):
        if not condition:issues.append(message)
    def close(a,b,message,atol=1e-9,rtol=1e-9):
        try:ok=np.asarray(a).shape==np.asarray(b).shape and np.allclose(a,b,atol=atol,rtol=rtol)
        except (TypeError,ValueError):ok=False
        check(ok,message)
    cfg=read_json(run/'config.json');version=read_json(run/'source_version.json');public={};grids={};grid_hash={}
    for n in (100,300):
        saved=read_json(run/'public_start_grids'/f'n{n}.json.gz');grids[n]=saved['grid'];grid_hash[n]=digest(grids[n]);public=saved['public_config']
        check(saved['source_sha256']==version['source_sha256'] and grid_hash[n]==saved['cost']['hash'],f'Public grid source/hash differs n{n}')
    legacy_registry=read_json(root/'reports/stage4/s1/results_manifest.json')
    old=[r for r in legacy_registry['experiments'] if r['experiment']=='s1b_covariance' and r['status']=='completed']
    check(len(old)==1,'Historical S1b source is not unique');B=root/old[0]['run_id'];oldmanifest=read_json(B/'run_manifest.json')
    oldindex=read_json(B/'artifact_index.json');check(file_hash(B/'artifact_index.json')==oldmanifest['artifact_index_sha256'],'S1 index changed')
    plan=read_json(B/'core_plan.json');check(file_hash(B/'core_plan.json')==oldindex['core_plan.json'],'S1 core plan changed')
    check(len(plan)==12,'Historical scene denominator differs from 12');calibration={};source_seeds={};scenario_by_id={}
    for sid,entry in plan.items():
        scenario_by_id[sid]=entry['scenario'];cal=next(c for c in entry['calibration'] if c['batch']==0)
        saved=read_json(B/cal['weights']);check(file_hash(B/cal['weights'])==oldindex[cal['weights']]==cal['weights_sha256'],f'CAL weights changed {sid}')
        check(saved.get('weights_saved_before_evaluation') is True and saved.get('evaluation_accessed') is False,f'CAL isolation metadata differs {sid}')
        raw=[f for f in saved['fits'].values() if f.get('moment_set')=='EXT5-C10' and f.get('covariance_method')=='RAW' and f.get('calibration_R')==500 and f.get('batch',0)==0]
        check(len(raw)==1,f'Unique RAW R500 matrix missing {sid}');calibration[sid]=np.asarray(raw[0]['calibration_covariance'])
        cm=B/cal['directory']/'series_manifest.json';em=B/entry['evaluation']['directory']/'series_manifest.json'
        check(file_hash(cm)==oldindex[str(cm.relative_to(B))] and read_json(cm)['role']=='CAL',f'CAL series role/hash differs {sid}')
        check(file_hash(em)==oldindex[str(em.relative_to(B))] and read_json(em)['role']=='EVAL',f'EVAL series role/hash differs {sid}')
        source_seeds[sid]={'CAL':set(),'EVAL':set()}
        for role,series in (('CAL',cm.parent),('EVAL',em.parent)):
            matrix=series/'matrix.npz';check(file_hash(matrix)==read_json(series/'series_manifest.json')['matrix_sha256'],f'{role} matrix changed {sid}')
            with np.load(matrix,allow_pickle=False) as data:
                if 'seeds' in data:source_seeds[sid][role]=set(map(int,data['seeds']))
                if role=='CAL':
                    check(data['X'].shape[0]>=500,f'CAL R500 source prefix missing {sid}')
                    close(calibration[sid],np.cov(data['X'][:500],rowvar=False,ddof=1),f'RAW covariance is not the original CAL first500 sample covariance {sid}',atol=1e-10)
        check(not source_seeds[sid]['CAL']&source_seeds[sid]['EVAL'],f'CAL/EVAL seed namespaces overlap {sid}')
    all_cal_seeds=set.union(*(s['CAL'] for s in source_seeds.values()))
    all_eval_seeds=set.union(*(s['EVAL'] for s in source_seeds.values()))
    check(not all_cal_seeds&all_eval_seeds,'Global historical CAL/EVAL seed namespaces overlap')
    all_rows=[];records={};quality=defaultdict(Counter);parts=defaultdict(list);subset_squared_error=defaultdict(list);max_errors=Counter();decomposition_status=Counter()
    start_checks=0;weight_checks=0;decomp_checks=0;candidate_value_checks=0
    for path in sorted((run/'graphs').glob('*/*.json.gz')):
        d=read_json(path);s=d['scenario'];sid=s['id'];rep=d['replicate'];label=f'{sid}/{rep:05d}'
        check((sid,rep) not in records and 0<=rep<30,f'Duplicate/unplanned checkpoint {label}');records[sid,rep]=d
        check(s==scenario_by_id[sid] and d['source_sha256']==version['source_sha256'] and d['config_hash']==digest(cfg),f'Checkpoint source/config/scenario differs {label}')
        original_path=Path(d['original_record_path']);check(file_hash(original_path)==d['original_record_sha256']==oldindex[d['original_record_relative_to_S1_run']],f'Original EVAL checksum differs {label}')
        expected_original=B/plan[sid]['evaluation']['directory']/'records'/f'{rep:05d}.json.gz'
        check(original_path==expected_original,f'Original EVAL path is not its fixed scenario first30 prefix {label}')
        original=read_json(original_path);check(digest(original)==digest(d['original_record']) and original['role']=='EVAL' and original['replicate']==rep,f'Original copy/role/prefix differs {label}')
        check(original['scenario']==s and digest(original['graph'])==original['graph_hash'] and digest(original['truth'])==original['truth_hash'],f'Original semantic identity differs {label}')
        n=s['n'];X=observed_from_edges(n,original['graph']['edges']);close(X,d['observed_moments_recomputed_from_G'],f'Independent graph statistics differ {label}',atol=1e-10)
        close(X,original['observed_moments'],f'Original graph statistics differ {label}',atol=1e-10)
        hyperedges=original['truth']['hyperedges'];projected={pair for edge in hyperedges for pair in combinations(edge,2)}
        check(projected==set(map(tuple,original['graph']['edges'])) and sum(len(e)==3 for e in hyperedges)==original['N3'],f'G/H projection or N3 differs {label}')
        check(d['calibration_source']['role']=='CAL' and d['calibration_source']['R']==500 and d['calibration_source']['sha256']==file_hash(d['calibration_source']['path']),f'Oracle CAL source differs {label}')
        expected_cal=next(c for c in plan[sid]['calibration'] if c['batch']==0)
        check(Path(d['calibration_source']['path'])==B/expected_cal['weights'] and d['calibration_source']['sha256']==expected_cal['weights_sha256'],f'Oracle weight source is not the matching scenario CAL batch0 {label}')
        check(d['covariance_from_EVAL'] is False and d['primary_fits_received_true_initialization'] is False and d['no_new_graphs'] is True,f'Information regime metadata differs {label}')
        check(d['public_grid_hash']==grid_hash[n],f'Graph public grid differs {label}')
        expected_fingerprint=digest({'source_sha256':version['source_sha256'],'config_hash':digest(cfg),'record_sha256':d['original_record_sha256'],
            'calibration_sha256':d['calibration_source']['sha256'],'grid_hash':grid_hash[n],'S1_manifest_sha256':file_hash(B/'run_manifest.json')})
        check(d['fingerprint']==expected_fingerprint,f'Graph fingerprint differs {label}')
        true=np.array([s['alpha']+math.log(n-1),s['tau']**2,s['b']]);reference=d['population_true_reference'];close(reference['theta'],true,f'True postfit population anchor differs {label}')
        check(reference['Q']==128,f'Postfit reference order differs {label}');g0=np.array(reference['values']);J0=np.array(reference['jacobian'])
        check(set(d['fits'])==set(METHODS) and len(d['rows'])==7,f'Main seven-method denominator differs {label}')
        for name,ix in SETS.items():
            w=d['oracle_weights'][name];S=calibration[sid][np.ix_(ix,ix)]/SCALES[ix,None]/SCALES[None,ix]
            close(w['covariance_scaled'],S,f'Oracle covariance subblock/scales differ {label} {name}')
            check(w['indices']==ix and w['covariance_estimated_from_EVAL'] is False and not w['regularization_used'],f'Oracle covariance regime differs {label} {name}')
            if w['status']=='ok':close(np.array(w['W'])@S,np.eye(len(ix)),f'Oracle inverse covariance differs {label} {name}',atol=1e-7);weight_checks+=1
        for method,fit in d['fits'].items():
            name=MOMENTS[method];ix=SETS[name];scale=SCALES[ix];W=np.asarray(d['oracle_weights'][name]['W']) if method in ORACLE else np.eye(len(ix))
            row=next(r for r in d['rows'] if r['method']==method);check(row['graph_hash']==original['graph_hash'] and row['replicate']==rep and row['N3']==original['N3'],f'Fit row graph identity differs {label} {method}')
            all_rows.append(row);q=quality[sid,method];q['planned_closed']+=1;q['legal']+=bool(fit.get('legal_output'));q['kkt_ok']+=(fit.get('kkt') or {}).get('status')=='ok'
            q['audit_complete']+=fit.get('quadrature_audit',{}).get('complete') is True;q['status:'+str(fit.get('status'))]+=1
            resource=fit.get('resources') or {};q['wall_over_30_1']+=bool((resource.get('wall_seconds') or 0)>30.1)
            q['severe_quality']+=bool((fit.get('kkt') or {}).get('status')!='ok' or fit.get('quadrature_audit',{}).get('complete') is not True)
            if method=='B0' and 'oracle_initialization_used' in fit:check(fit['oracle_initialization_used'] is False,f'Legacy true initialization leaked {label}')
            elif fit.get('initializations'):
                check(fit.get('oracle_start') is False and not fit.get('fixed_coordinates'),f'True start/fixed background leaked into main fit {label} {method}')
                close(fit['weight'],W,f'Main weight differs {label} {method}',atol=1e-7)
                allowed=[r['theta'] for r in grids[n]]+public['initializations']
                if method=='N1':allowed.extend(r['theta'] for r in fit.get('exact_profile',{}).get('roots',[]))
                for initial in fit['initializations']:check(any(np.array_equal(initial,a) for a in allowed),f'Main start outside public/graph-derived roster {label} {method}')
                expected_roster=public_roster_from_saved_inputs(n,np.asarray(d['observed_moments_recomputed_from_G']),name,W,grids[n],public,fit)
                check(fit['initializations']==expected_roster,f'Main roster ordering cannot be recovered from observed moments/weight/public grid {label} {method}')
                start_checks+=1
            if fit.get('legal_output') and (fit.get('estimate') or {}).get('b') is not None:
                close(row['b_hat'],fit['estimate']['b'],f'Row estimate differs {label} {method}');close(row['b_error'],fit['estimate']['b']-s['b'],f'Row b error differs {label} {method}')
            decomposition=fit.get('oracle_postfit_diagnostic',{}).get('exact_decomposition',{});decomposition_status[method,str(decomposition.get('status'))]+=1
            if not decomposition.get('decomposition_defined'):continue
            delta=np.asarray(fit['theta'])-true;epsilon=(X[ix]-g0[ix])/scale;A=np.asarray(decomposition['A']);J=J0[ix]/scale[:,None]
            rootW=np.linalg.cholesky(W).T;independent_A=np.linalg.lstsq(rootW@J,rootW,rcond=1e-10)[0]
            close(A,independent_A,f'Decomposition A differs from independent weighted least squares {label} {method}',atol=1e-7)
            max_errors['A_independent_lstsq']=max(max_errors['A_independent_lstsq'],float(np.max(abs(A-independent_A))))
            close(A@J,np.eye(3),f'Decomposition unit response differs {label} {method}',atol=1e-7)
            close(decomposition['delta'],delta,f'Decomposition delta differs {label} {method}');close(decomposition['epsilon'],epsilon,f'Decomposition epsilon differs {label} {method}')
            remainder=np.asarray(decomposition['taylor_remainder']);residual=np.asarray(decomposition['fit_residual'])
            close(remainder+residual,epsilon-J@delta,f'Taylor and fitted residual relation differs {label} {method}',atol=1e-8)
            p=np.stack([A@epsilon,-A@remainder,-A@residual]);squares=p*p;crosses=np.stack([2*p[0]*p[1],2*p[0]*p[2],2*p[1]*p[2]])
            close(decomposition['parts'],p,f'Error parts differ {label} {method}',atol=1e-7)
            close(decomposition['squared_terms'],squares,f'Squared error terms differ {label} {method}',atol=1e-7)
            close(decomposition['cross_terms'],crosses,f'Cross error terms differ {label} {method}',atol=1e-7)
            for j,key in enumerate(('linear_squared','curvature_squared','fit_squared')):
                close(row[key],squares[j,2],f'Flat row squared decomposition field differs {label} {method} {key}',atol=1e-7)
            for j,key in enumerate(('linear_curvature_cross','linear_fit_cross','curvature_fit_cross')):
                close(row[key],crosses[j,2],f'Flat row cross decomposition field differs {label} {method} {key}',atol=1e-7)
            delta_error=float(np.max(abs(p.sum(0)-delta)));six_error=float(np.max(abs(squares.sum(0)+crosses.sum(0)-delta*delta)))
            max_errors['delta_identity']=max(max_errors['delta_identity'],delta_error);max_errors['six_term_identity']=max(max_errors['six_term_identity'],six_error)
            close(p.sum(0),delta,f'Exact delta identity fails {label} {method}',atol=1e-7)
            close(squares.sum(0)+crosses.sum(0),delta*delta,f'Exact six-term identity fails {label} {method}',atol=1e-6)
            parts[sid,method].append(np.r_[squares[:,2],crosses[:,2]]);subset_squared_error[sid,method].append(float(delta[2]**2));decomp_checks+=1
            match=[c for c in fit.get('candidates',[]) if c.get('Q')==128 and np.array_equal(c.get('theta'),fit.get('theta'))]
            if match:close(residual,(X[ix]-np.asarray(match[0]['values']))/scale,f'Fitted Q128 candidate residual differs {label} {method}',atol=1e-8);candidate_value_checks+=1
        extras=d['extra_oracle_fits'];strong=s['tau']==1.5 and s['b']==1
        expected_extra=(1 if strong and rep<5 else 0)+(4 if strong and rep<10 else 0)
        check(len(extras)==expected_extra,f'Extra Oracle diagnostic schedule differs {label}')
        for name,fit in extras.items():
            if name=='S2-ORACLE-START' and 'oracle_start' in fit:check(fit['oracle_start'] is True,f'Named true-start extra mislabeled {label}')
            elif fit.get('fixed_coordinates'):close([fit['fixed_coordinates']['0'],fit['fixed_coordinates']['1']],true[:2],f'Restricted extra background differs {label} {name}')
    result={'schema':'IHR-S2-C-independent-output-audit-v1','run_directory':str(run),'source_sha256':version['source_sha256'],
        'closed_run':(run/'run_manifest.json').exists(),'planned_graphs':360,'archived_graphs':len(records),'archived_main_rows':len(all_rows),
        'primary_initialization_rosters_checked':start_checks,'Oracle_covariance_blocks_checked':weight_checks,'defined_decompositions_checked':decomp_checks,
        'Q128_candidate_fitted_residual_checks':candidate_value_checks,'maximum_identity_errors':dict(max_errors),
        'original_CAL_R500_covariances_recomputed_scenes':len(calibration),
        'global_CAL_EVAL_seed_intersection':len(all_cal_seeds&all_eval_seeds),
        'decomposition_status_counts':{str(k):v for k,v in decomposition_status.items()},'quality_by_scene_method':[],
        'execution_order_deviation':'Preregistration prose prioritizes four strong scenes before two uniform-positive scenes; frozen code sorts P1 by (n,tau,b,rep), so each n starts with uniform-positive. Static, not driven by outcomes. All360 must complete before Gate C can pass.',
        'new_simulations_or_fits':0,'all_statuses_retained':True,'integrity_audit_pass_is_not_numerical_quality_approval':True}
    result['bootstrap_scope']='whole historical graphs, conditional on frozen CAL R500 weights and numerical pipeline; no shared-CAL uncertainty resampled'
    result['archived_original_N3_zero_graphs']=sum(d['original_record']['N3']==0 for d in records.values())
    for (sid,method),counts in sorted(quality.items()):
        exported_counts=dict(counts)
        if method=='B0':
            # The original solver has a different diagnostic schema. Missing
            # new-format fields are unavailable, not zero successful checks.
            exported_counts.update(kkt_ok=None,audit_complete=None,severe_quality=None)
        decomposition=parts[sid,method];result['quality_by_scene_method'].append({'scenario':scenario_by_id[sid],'method':method,**exported_counts,
            'quality_format':'legacy_original_compatibility' if method=='B0' else 'common_finite_box_KKT_Q128',
            'common_KKT_Q128_quality_thresholds_applicable':method!='B0',
            'decomposition_defined':len(decomposition),'mean_six_b_error_terms':np.mean(decomposition,axis=0).tolist() if decomposition else None,
            'six_terms_mcse':(np.std(decomposition,axis=0,ddof=1)/math.sqrt(len(decomposition))).tolist() if len(decomposition)>1 else None,
            'decomposition_subset_b_mse':float(np.mean(subset_squared_error[sid,method])) if decomposition else None,
            'six_terms_mean_sum_minus_subset_mse':float(np.sum(np.mean(decomposition,axis=0))-np.mean(subset_squared_error[sid,method])) if decomposition else None,
            'mean_six_terms_describe_only_defined_subset':True,'cross_terms_not_assumed_zero':True})
    if result['closed_run']:
        manifest=read_json(run/'run_manifest.json');index=read_json(run/'artifact_index.json');check(file_hash(run/'artifact_index.json')==manifest['artifact_index_sha256'],'Closed C index changed')
        for rel,h in index.items():check(file_hash(run/rel)==h,f'Closed C artifact changed {rel}')
        summary=read_json(run/'oracle_summary.json');closed_rows=csv_rows(run/'oracle_fit_rows.csv');risks=read_json(run/'oracle_risk_summary.json.gz')
        bootstrap=read_json(run/'oracle_paired_bootstrap.json.gz');pairs=csv_rows(run/'oracle_paired_risk.csv');recomputed=[]
        check(len(closed_rows)==2520 and len(risks)==84 and len(pairs)==72,'Closed risk/table planned denominators differ')
        row_index={(r['scenario_id'],int(r['replicate']),r['method']):r for r in closed_rows}
        check(len(row_index)==2520,'Duplicate or missing closed main rows')
        for raw in all_rows:
            saved=row_index[raw['scenario_id'],raw['replicate'],raw['method']]
            check(saved['fit_status']==raw['fit_status'] and (saved['legal_output']=='True')==raw['legal_output'],'Closed row status differs from checkpoint')
            close(finite_number(saved['b_hat']),raw.get('b_hat'),'Closed row estimate differs from checkpoint') if raw.get('b_hat') is not None else check(saved['b_hat']=='','Missing raw estimate changed')
            for key in ('b_error','linear_squared','curvature_squared','fit_squared','linear_curvature_cross','linear_fit_cross','curvature_fit_cross'):
                if raw.get(key) is not None:close(finite_number(saved[key]),raw[key],f'Closed row {key} differs from checkpoint')
                else:check(saved.get(key,'')=='',f'Undefined closed row {key} was filled')
        for sid,s in scenario_by_id.items():
            boot=bootstrap[sid];indices=np.asarray(boot['indices'],int);seed=int(digest({'master':cfg['seed'],'role':'S2c-paired-bootstrap','scenario':sid})[:16],16)
            check(boot['all_methods_share_graph_resamples'] is True and boot['whole_graphs_are_units'] is True and boot['weights_or_fits_recomputed'] is False,'Bootstrap unit or conditional-weight scope differs')
            check(indices.shape==(2000,30) and boot['seed']==seed and digest(indices.tolist())==boot['indices_hash'],'Bootstrap seed/shape/hash differs')
            check(np.array_equal(indices,np.random.default_rng(seed).integers(30,size=(2000,30))),'Bootstrap plan differs')
            losses={}
            for method in METHODS:
                rows=[row_index[sid,rep,method] for rep in range(30)];errors=np.array([finite_number(r['b_error']) if r['legal_output']=='True' and finite_number(r['b_error']) is not None else np.nan for r in rows])
                valid=np.isfinite(errors);maximum=max(s['b'],4-s['b']);lo=np.where(valid,abs(errors),0);hi=np.where(valid,abs(errors),maximum)
                l2=np.where(valid,errors**2,0);h2=np.where(valid,errors**2,maximum**2);losses[method]=(lo,hi,l2,h2)
                saved=next(r for r in risks if r['scenario']['id']==sid and r['method']==method)
                check(saved['planned']==30 and saved['defined']==int(valid.sum()) and saved['failed_or_not_run']==int((~valid).sum()),'Risk status denominator differs')
                for key,value in [('mae_lower',lo.mean()),('mae_upper',hi.mean()),('mse_lower',l2.mean()),('mse_upper',h2.mean())]:close(saved[key],value,f'Risk {key} differs {sid} {method}')
                if valid.all():close(saved['mae'],np.mean(abs(errors)),'Complete MAE differs');close(saved['mse'],np.mean(errors**2),'Complete MSE differs')
            bl,bu,bl2,bu2=losses['B1']
            for method in METHODS:
                if method=='B1':continue
                lo,hi,l2,h2=losses[method];saved=next(r for r in pairs if json.loads(r['scenario'])['id']==sid and r['method']==method)
                q=lambda x,p:float(np.quantile(np.asarray(x)[np.isfinite(x)],p)) if np.isfinite(x).any() else None
                den_hi=bu[indices].mean(1);den_lo=bl[indices].mean(1)
                ratio_lo=np.divide(lo[indices].mean(1),den_hi,out=np.full(2000,np.nan),where=den_hi>0);ratio_hi=np.divide(hi[indices].mean(1),den_lo,out=np.full(2000,np.nan),where=den_lo>0)
                intervals={'mae_difference_interval':(q((lo-bu)[indices].mean(1),.025),q((hi-bl)[indices].mean(1),.975)),
                    'mae_ratio_interval':(q(ratio_lo,.025),q(ratio_hi,.975)),
                    'mse_difference_interval':(q((l2-bu2)[indices].mean(1),.025),q((h2-bl2)[indices].mean(1),.975))}
                for key,(low,high) in intervals.items():
                    old=json.loads(saved[key]);close(old['low'],low,f'{key} lower differs {sid} {method}') if low is not None else check(old['low'] is None,'Undefined interval lower changed')
                    close(old['high'],high,f'{key} upper differs {sid} {method}') if high is not None else check(old['high'] is None,'Undefined interval upper changed')
                saved_ratio=json.loads(saved['mae_ratio_interval'])
                for suffix,values in (('lower',ratio_lo),('upper',ratio_hi)):
                    check(saved_ratio['defined_'+suffix]==int(np.isfinite(values).sum()) and saved_ratio['undefined_'+suffix]==int((~np.isfinite(values)).sum()),f'Undefined ratio bootstrap counts differ {sid} {method}')
                ratio_upper=float(hi.mean()/bl.mean()) if bl.mean()>0 else None;diff_upper=float((hi-bl).mean())
                close(finite_number(saved['mae_ratio_upper']),ratio_upper,'MAE upper ratio differs') if ratio_upper is not None else check(saved['mae_ratio_upper']=='','Undefined upper ratio changed')
                close(finite_number(saved['mae_difference_upper']),diff_upper,'MAE upper difference differs')
                recomputed.append({'scenario':s,'method':method,'mae_ratio_upper':ratio_upper,'mae_difference_upper':diff_upper,
                    'mae_difference_interval_high':intervals['mae_difference_interval'][1]})
        primary=[r for r in recomputed if r['scenario']['tau']==1.5 and r['scenario']['b']==1 and r['method']=='S2-ORACLE-W']
        support=[r for r in primary if r['mae_ratio_upper'] is not None and r['mae_ratio_upper']<=.9 and r['mae_difference_interval_high'] is not None and r['mae_difference_interval_high']<0]
        alarm=[r for r in primary if r['mae_ratio_upper'] is not None and r['mae_ratio_upper']>1.1]
        complete=len(records)==360 and all(d['status']=='complete' for d in records.values()) and not any(r['fit_status'].startswith('not_run') for r in closed_rows)
        gate=bool(complete and support and not alarm and not all(r['mae_difference_upper']>=0 for r in primary))
        check(gate==summary['Gate_C_statistical_screen_passed'],'Gate C differs from complete-denominator bootstrap screen')
        result.update(closed_artifacts_checked=len(index),summary_sha256=file_hash(run/'oracle_summary.json'),
            closed_main_rows=len(closed_rows),paired_bootstrap_scenes=len(bootstrap),paired_comparisons_recomputed=len(recomputed),
            fully_executed_360=complete,recomputed_Gate_C=gate,primary_comparisons=primary,
            Oracle_all_scene_comparisons=[r for r in recomputed if r['method']=='S2-ORACLE-W'],
            Oracle_MAE_ratio_alarm_scenes=[r for r in recomputed if r['method']=='S2-ORACLE-W' and r['mae_ratio_upper'] is not None and r['mae_ratio_upper']>1.1],
            primary_risks=[r for r in risks if r['scenario']['tau']==1.5 and r['scenario']['b']==1],
            expert_review_required_beyond_boolean_gate=True)
    result['issues']=issues;result['audit_status']='passed' if not issues and result['closed_run'] else 'snapshot_consistent' if not issues else 'issues_found'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_directory',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    result=audit(args.run_directory)
    if args.output:
        output=args.output.resolve()
        if output.exists() or output.is_relative_to(args.run_directory.resolve()):raise ValueError('Write a new audit report outside runtime evidence')
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('quality_by_scene_method','primary_risks')},ensure_ascii=False,allow_nan=False))
