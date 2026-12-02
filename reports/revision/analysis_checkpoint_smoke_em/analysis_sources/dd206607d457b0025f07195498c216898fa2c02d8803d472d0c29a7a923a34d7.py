"""Independent raw-artifact crosscheck of completed smoke/EM, without inference."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/revision/analysis_checkpoint_smoke_em'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source=json.loads((ROOT/'reports/revision/r0_gate.json').read_text())['source_sha256']
    manifests=[]
    for p in sorted((ROOT/'revision_runs').glob('*/*/*/run_manifest.json')):
        m=json.loads(p.read_text())
        if m['source_sha256']==source and m['split']=='smoke' and m['status'] in ('completed','completed_with_warnings'):
            manifests.append((p,m))
    report={'analysis_scope':'Independent raw-record and saved-trajectory audit; same original experiments, not a second experiment',
            'script_sha256':sha(Path(__file__)),'source_sha256':source,'sources':[],'execution_counts':{},'em':{},'r2_scenario_method':[]}
    fitted_status=defaultdict(Counter);deltas=defaultdict(list);profiles=defaultdict(list);matched=0;monotone_bad=[];q_bad=[];proxy_discord=0;fit_total=0
    for p,m in manifests:
        directory=p.parent
        report['sources'].append({'run_id':m['run_id'],'manifest_sha256':sha(p)})
        if m['experiment']=='r0':
            data=json.loads((directory/'validation.json').read_text())
            report['r0']={'full_h_parameter_cases':len(data['full_h_coverage']),
                'case_statuses':dict(Counter(r['status'] for r in data['full_h_coverage'])),
                'maximum_latent_states':max(r.get('states',0) for r in data['full_h_coverage']),
                'check_statuses':{k:v['status'] for k,v in data['checks'].items()},'full_gate_a_passed':data['gate_a_passed']}
            continue
        if m['experiment'] not in ('r0_em','r2'):continue
        records=directory/'records.json';rows=json.loads(records.read_text())
        assert len(rows)==m['records']
        report['execution_counts'][m['experiment']]={'rows':len(rows),'status':dict(Counter(r['status'] for r in rows)),
            'quality':dict(Counter(str(r.get('quality_status')) for r in rows)),'records_sha256':sha(records)}
        if m['experiment']=='r2':
            groups=defaultdict(list)
            for r in rows:groups[(r['scenario'],r['method_id'])].append(r)
            for (scenario,method),items in sorted(groups.items()):
                k=[r['estimated_kappa3'] for r in items if r.get('estimated_kappa3') is not None]
                report['r2_scenario_method'].append({'scenario':scenario,'method':method,'executions':len(items),
                    'kappa3_defined':len(k),'kappa3_mean':float(np.mean(k)) if k else None,'kappa3_zero_count':sum(v==0 for v in k),
                    'logmae_candidate_infinite':sum(r.get('logmae_infinite_candidate') is True for r in items),
                    'quality':dict(Counter(str(r.get('quality_status')) for r in items))})
        else:
            for r in rows:
                path=ROOT/r['artifact_path'];comparison=json.loads(path.read_text())
                e= comparison['exact_estimate']['diagnostics'];c=comparison['mcem_estimate']['diagnostics']
                same=(e['initial_theta']==c['initial_theta'] and e['initial_pi']==c['initial_pi'] and e['lambda_u']==c['lambda_u'] and e['pi_beta']==c['pi_beta'])
                assert same and comparison['same_initialization'] and comparison['same_penalty'];matched+=1
                for name,d in [('exact',e),('mcem',c)]:
                    fit_total+=1;fitted_status[name][d['status']]+=1
                    trace=d['trace'];objective=np.array([v['observed_objective'] for v in trace]);proxy=np.array([v['best_state_joint_proxy'] for v in trace])
                    assert np.isfinite(objective).all() and np.isfinite(proxy).all()
                    if name=='exact' and np.any(np.diff(objective)<-1e-8):monotone_bad.append([r['instance_id'],r['comparison_id']])
                    for t in trace:
                        step=t.get('preceding_mstep')
                        if step and step['q_change_same_estep'] < -1e-8:q_bad.append([r['instance_id'],r['comparison_id'],name])
                    proxy_discord+=int(np.argmax(objective)!=np.argmax(proxy))
                deltas[r['comparison_id']].append(c['objective_value']-e['objective_value'])
                profile=(comparison.get('uniform_profile') or {}).get('best_found')
                if profile:profiles[r['comparison_id']].append(profile['objective_value']-e['objective_value'])
    def distribution(values):return {'n':len(values),'mean':float(np.mean(values)),'median':float(np.median(values)),'minimum':min(values),'maximum':max(values)}
    report['em']={'comparisons_matched':matched,'fits_saved':fit_total,'fit_status':{k:dict(v) for k,v in fitted_status.items()},
        'exact_evidence_monotonicity_violations':monotone_bad,'same_estep_q_decreases':q_bad,
        'best_proxy_iteration_differs_from_best_observed_iteration':proxy_discord,
        'mcem_minus_exact_objective':{k:distribution(v) for k,v in deltas.items()},
        'profile_best_minus_exact_objective':{k:distribution(v) for k,v in profiles.items()},
        'profile_is_global_certificate':False}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'independent_raw_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'counts':report['execution_counts'],'em':report['em']},indent=2))


if __name__=='__main__':main()
