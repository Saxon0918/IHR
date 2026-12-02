"""Independent saved-artifact R1 conditioning/hash audit; never runs inference."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from ihr.io import content_hash


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'reports/revision/analysis_checkpoint_available/independent_r1_audit.json');args=parser.parse_args()
    source=json.loads((ROOT/'reports/revision/r0_gate.json').read_text())['source_sha256']
    manifests=[p for p in (ROOT/'revision_runs/r1').glob('*/*/run_manifest.json') if json.loads(p.read_text())['source_sha256']==source and json.loads(p.read_text())['status'] in ('completed','completed_with_warnings')]
    if len(manifests)!=1:raise ValueError('Expected one complete frozen R1 run')
    manifest_path=manifests[0];directory=manifest_path.parent;rows=json.loads((directory/'records.json').read_text());groups=defaultdict(list)
    for row in rows:groups[row['instance_id']].append(row)
    joint_records=[];conditioning=Counter();identity_error=prob_error=positive_bound_excess=0.;sparse_errors=0;pairing_errors=[]
    for identity,items in sorted(groups.items()):
        if any(len({str(r[k]) for r in items})!=1 for k in ('graph_hash','truth_hash','inference_seed','error_direction_hash','reference_joint_samples_hash')):pairing_errors.append(identity)
        path=directory/'instances'/identity/'reference_joint_samples.json';data=json.loads(path.read_text());d=data['diagnostics']
        computed_hash=content_hash({'candidates':data['candidates'],'joint_samples':data['joint_samples']})
        assert computed_hash==data['samples_content_hash']
        components=[c['sampling_diagnostics'] for c in d['components'] if c['kind']=='native_kernel_gibbs_endpoints']
        warning_count=sum(bool(c.get('warnings')) or c.get('convergence_assessment')=='engineering_warning' for c in components)
        joint_records.append({'instance_id':identity,'scenario':items[0]['scenario'],'retained_states':len(data['joint_samples']),
            'gibbs_components':len(components),'warning_components':warning_count,'all_components_exact':not components,
            'maximum_defined_rhat':max([c['rhat'] for c in components if c.get('rhat') is not None],default=None),
            'minimum_defined_ess':min([c['ess'] for c in components if c.get('ess') is not None],default=None),
            'file_sha256':sha(path),'samples_hash_verified':True})
        for row in items:
            path=directory/'instances'/identity/row['condition_id']/'conditional_errors.json'
            if not path.exists():continue
            for c in json.loads(path.read_text()):
                conditioning[c['conditioning']]+=1
                if c['conditioning']=='fixed_reference_sparse_joint_samples':
                    sparse_errors+=int(c['samples']!=len(data['joint_samples']) or c['joint_samples_hash']!=computed_hash)
                else:
                    identity_error=max(identity_error,abs(c['estimated_log_odds']-c['baseline_log_odds']-c['log_odds_change']))
                    reproduced=abs(float(expit(c['estimated_log_odds']))-float(expit(c['baseline_log_odds'])))
                    prob_error=max(prob_error,abs(c['probability_difference']-reproduced))
                    positive_bound_excess=max(positive_bound_excess,c['probability_difference']-c['probability_difference_bound'])
    audit={'scope':'independent computation over the same saved R1 artifacts, not a new experiment',
        'run_id':str(directory.relative_to(ROOT)),'source_sha256':source,'script_sha256':sha(Path(__file__)),
        'manifest_sha256':sha(manifest_path),'records_sha256':sha(directory/'records.json'),
        'records':len(rows),'status':dict(Counter(r['status'] for r in rows)),'quality':dict(Counter(r['quality_status'] for r in rows)),
        'independent_graph_draws':len(groups),'auxiliary_joint_calls':len(joint_records),'retained_joint_state_counts':dict(Counter(x['retained_states'] for x in joint_records)),
        'joint_graphs_with_component_warning':sum(x['warning_components']>0 for x in joint_records),
        'joint_graphs_all_exact':sum(x['all_components_exact'] for x in joint_records),'joint_records':joint_records,
        'conditioning_candidate_rows':dict(conditioning),'maximum_conditional_identity_residual':identity_error,
        'maximum_sigmoid_probability_reproduction_error':prob_error,'maximum_positive_conditional_bound_excess':positive_bound_excess,
        'sparse_reference_count_or_hash_errors':sparse_errors,'pairing_errors':pairing_errors,
        'conditional_algebra_checks_passed':identity_error<1e-10 and prob_error<1e-10 and positive_bound_excess<1e-10,
        'marginal_mc_comparisons_are_not_exact_theorem_tests':True}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    snapshot=args.output.parent/'analysis_sources'/(audit['script_sha256']+'.py');snapshot.parent.mkdir(exist_ok=True);snapshot.write_bytes(Path(__file__).read_bytes())
    print(json.dumps({k:v for k,v in audit.items() if k!='joint_records'},indent=2))


if __name__=='__main__':main()
