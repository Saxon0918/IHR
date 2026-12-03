"""Post-fit EVAL tables and lossless trace extraction, separate from estimation."""
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from ihr.stage4_s2_oracle import _read,_save,_csv
from ihr.io import sha256_file,write_json

ROOT=Path(__file__).resolve().parents[3]
REPORT=Path(__file__).resolve().parent
RUN=ROOT/'stage4_s2r_runs/r2_primary/5f5acf55d572/71c4872a74fe'


def distribution(a):
    a=np.asarray(a,float)
    if not len(a):return {'defined':0}
    return {'defined':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p90':float(np.quantile(a,.9)),'p99':float(np.quantile(a,.99)),'max':float(a.max())}


def main():
    rows=_read(RUN/'fit_rows.json.gz')
    import csv
    with (RUN/'historical_B0_rows.csv').open() as stream:
        old=list(csv.DictReader(stream))
    for row in old:
        row['n']=int(row['n']);row['legal_output']=row['legal_output']=='True'
        for p in ('b','a','c','v','tau'):
            for suffix in ('_hat','_error'):
                row[p+suffix]=float(row[p+suffix]) if row[p+suffix] else None
    combined=rows+old;parameters=[];boundaries=[];resources=[];candidates=[];traces=[]
    for n in (100,300):
        for method in ('B0','B1','N1','B3','S2-ORACLE-W','RE4-I','RE4-ORACLE-W'):
            group=[r for r in combined if r['n']==n and r['method']==method]
            assert len(group)==30
            for parameter in ('b','a','c','v','tau'):
                error=[r[parameter+'_error'] for r in group if r['legal_output'] and r[parameter+'_error'] is not None]
                a=np.asarray(error,float)
                parameters.append({'n':n,'method':method,'parameter':parameter,'planned':30,
                    **distribution(abs(a)),'bias':float(a.mean()) if len(a) else None,
                    'MAE':float(np.mean(abs(a))) if len(a)==30 else None,
                    'MSE':float(np.mean(a*a)) if len(a)==30 else None,
                    'RMSE':float(np.sqrt(np.mean(a*a))) if len(a)==30 else None,
                    'scope':'historical main strong-positive; all legal outputs including KKT failures; fixed CAL/source'})
            b=[r['b_hat'] for r in group if r['legal_output'] and r['b_hat'] is not None]
            boundaries.append({'n':n,'method':method,'planned':30,'defined':len(b),
                'exact_zero':sum(x==0 for x in b),'near_zero_1e8':sum(x<=1e-8 for x in b),
                'above_point1':sum(x>.1 for x in b),'scope':'strong-positive estimation diagnostic, not null/Type-I error'})
    for row in rows:
        path=Path(row['checkpoint'])
        if not path.exists():path=RUN/'graphs'/row['scenario_id']/f"{row['replicate']:05d}"/(row['method']+'.json.gz')
        assert sha256_file(path)==row['checkpoint_sha256']
        fit=_read(path)['fit'];identity={'graph_hash':row['graph_hash'],'n':row['n'],'method':row['method'],
            'scenario_id':row['scenario_id'],'replicate':row['replicate'],'weight_hash':row['weight_hash']}
        for candidate in fit['candidates']:candidates.append({**identity,**candidate})
        for i,trace in enumerate(fit['polish_trace']):traces.append({**identity,'trace_index':i,**trace})
        resources.append({**identity,**fit['resources'],'audit_complete':fit['quadrature_audit']['complete'],
            'Q64_Q128_gradient_delta':fit['quadrature_audit'].get('final_scaled_gradient_delta_inf'),
            'canonical_KKT':fit['kkt']['projected_gradient_inf'],'joint_quality':row['joint_quality']})
    _csv(REPORT/'r2_parameter_risk.csv',parameters)
    _csv(REPORT/'r2_strong_positive_near_zero.csv',boundaries)
    _save(REPORT/'candidate_rows.json.gz',candidates)
    _save(REPORT/'polish_trace.json.gz',traces)
    _save(REPORT/'budget_rows.json.gz',resources)
    aggregates=[]
    for method in sorted({r['method'] for r in resources}):
        group=[r for r in resources if r['method']==method]
        for key in ('population_calls','wall_seconds','cpu_seconds','population_cache_hits'):
            aggregates.append({'method':method,'resource':key,'planned':60,**distribution([r[key] for r in group])})
    _csv(REPORT/'r2_resource_summary.csv',aggregates)
    names=['r2_parameter_risk.csv','r2_strong_positive_near_zero.csv','candidate_rows.json.gz',
           'polish_trace.json.gz','budget_rows.json.gz','r2_resource_summary.csv']
    write_json(REPORT/'extraction_manifest.json',{'source_script_sha256':sha256_file(Path(__file__)),
        'input_artifact_manifest_sha256':sha256_file(RUN/'artifact_manifest.json'),
        'files':{n:sha256_file(REPORT/n) for n in names},'main_fits':360,
        'candidate_rows':len(candidates),'polish_trace_rows':len(traces),
        'postfit_only':True,'new_optimization_calls':0,'new_simulated_graphs':0})
    print('Extracted',len(candidates),'candidate rows and',len(traces),'polish trace rows',flush=True)


if __name__=='__main__':main()
