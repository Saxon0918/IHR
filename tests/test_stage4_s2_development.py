"""Conditional DEV controller contracts using synthetic fits/graphs only."""
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import pytest

from ihr.data import Graph, Hypergraph, project
from ihr.io import content_hash,write_json,sha256_file,jsonable
from ihr.stage4_s1_simulation import observed_statistics
from ihr.stage4_s2_bank import FrozenBank,validate_public_config,graph_only_hash
import ihr.stage4_s2_development as dev


def fake_fit(b=.3):
    return {'status':'ok','theta':np.array([0.,.25,b]),'estimate':{'c':0.,'v':.25,'b':b,
        'tau':.5,'alpha':-math.log(19),'a':3.},'legal_output':True,'native_legal_output':True,
        'fallback':None,'objective':.1,'kkt':{'status':'ok','projected_gradient_inf':0.},
        'quadrature_audit':{'complete':True},'resources':{'population_calls':3,'wall_seconds':.01},
        'moment_set':'EXT5-C10','pipeline_wall_seconds':.02}


def test_fixed_matrix_600_units_and_predeclared_subsets_no_generation(monkeypatch):
    monkeypatch.setattr(dev,'simulate_iid',lambda *a,**k:pytest.fail('Design must not simulate'))
    plan=dev.development_plan()
    assert len(plan)==18 and sum(p['R'] for p in plan)==600
    assert sum(p['R'] for p in plan if p['kind']=='core')==480
    assert sum(p['R'] for p in plan if p['kind']=='extra')==120
    assert sum(p['smoke_prefix_R'] for p in plan)==90
    assert sum(min(20,p['R']) for p in plan if p['kind']=='core' and p['scenario']['b']==1)==120
    assert sum(10 for p in plan if p['scenario']['tau']==1.5 and p['scenario']['b']==1)==20


def test_fit_seed_has_no_true_scenario_or_latent_inputs():
    graph=Graph(20,{(0,1),(1,2)});gh=graph_only_hash(graph)
    a=dev.graph_fit_seed(77,gh,'N2','version')
    assert a==dev.graph_fit_seed(77,gh,'N2','version')
    assert a!=dev.graph_fit_seed(77,gh,'B1','version')
    with pytest.raises(TypeError):dev.graph_fit_seed(77,gh,'N2','version',true_b=2)
    scenario={'n':20,'alpha':-2.,'tau':1.5,'b':1,'a_n':5,'id':'public-generation'}
    assert dev.development_seed(82,scenario,0)!=a


def _gate_rows():
    rows=[]
    for method in ('N1','N2'):
        for scene in range(15):
            for rep in range(40):
                rows.append({'method':method,'scenario_id':str(scene),'replicate':rep,
                    'native_legal_output':True,'legal_output':True,'kkt_status':'ok',
                    'quadrature_audit_complete':True,'fallback':None})
    return rows


def test_gate_native_and_quality_cannot_be_hidden_by_legal_fallback():
    rows=_gate_rows();out=dev.gate_D_decision(rows)
    assert out['gate_D']=='supported' and not out['S2e_authorized']
    for row in [r for r in rows if r['method']=='N2'][:40]:
        row.update(native_legal_output=False,fallback='pilot')
    out=dev.gate_D_decision(rows)
    assert out['gate_D']=='needs_review'
    assert out['methods']['N2']['pipeline_legal']==600 and out['methods']['N2']['native_legal']==560
    quality=_gate_rows()
    for row in [r for r in quality if r['method']=='N1' and r['scenario_id']=='0'][:6]:row['quadrature_audit_complete']=None
    assert dev.gate_D_decision(quality)['gate_D']=='needs_review'
    overrun=_gate_rows()
    for row in [r for r in overrun if r['method']=='N2' and r['scenario_id']=='0'][:6]:row['pipeline_wall_cap_exceeded']=True
    assert dev.gate_D_decision(overrun)['gate_D']=='needs_review'
    paused=_gate_rows()
    for row in paused:
        if row['method']=='N1':row['native_legal_output']=False
    paused_gate=dev.gate_D_decision(paused,paused_candidates=('N1',))
    assert paused_gate['gate_D']=='supported' and not paused_gate['methods']['N1']['eligible_for_promotion']
    assert not paused_gate['N1_may_replace_primary_N2']
    with pytest.raises(dev.DevelopmentIntegrityError):dev.gate_D_decision(rows[:-1])


def test_risk_failure_bounds_keep_full_denominator_and_pairing():
    s={'id':'s','n':20,'alpha':-2.,'tau':1.5,'b':1.,'a_n':5.};rows=[]
    for method in dev.MAIN_METHODS:
        for rep in range(4):
            missing=method=='N2' and rep==1;error=None if missing else 0. if method=='N2' else .5
            row={'scenario_id':'s','method':method,'replicate':rep,'b_error':error,
                'b_hat':None if missing else 1.+error,
                'legal_output':not missing,'fit_status':'failed' if missing else 'ok','fallback':None}
            rows.append(row)
    risks,pairs,bootstrap=dev._risks(rows,[{'scenario':s,'R':4}],100,82,validate_public_config())
    n2=next(r for r in risks if r['method']=='N2');pair=next(p for p in pairs if p['method']=='N2')
    assert n2['planned']==4 and n2['defined']==3 and n2['failed']==1
    assert n2['mae'] is None and n2['mae_upper']==pytest.approx(.75)
    assert pair['mae_difference_upper']==pytest.approx(.25)
    assert pair['mae_difference_lower']==pytest.approx(-.5)
    assert pair['mae_ratio_interval']['low']==0.
    assert pair['mae_ratio_interval']['high']>0.
    assert n2['b_distribution']['P_b_gt_0_1_lower']==.75
    assert n2['b_distribution']['P_b_gt_0_1_upper']==1.
    assert bootstrap['s']['indices'].shape==(100,4) and not bootstrap['s']['fits_refitted']


@pytest.fixture
def worker_fixtures(monkeypatch):
    calls=[];frozen=FrozenBank()
    monkeypatch.setattr(dev,'_state',lambda job:{'bank':frozen,'startup':{'pid':1,'wall_seconds':0.}})
    def record(s,seed,source):
        if s['b']>.2:truth=Hypergraph(s['n'],{(0,1,2)})
        else:truth=Hypergraph(s['n'],{(0,1),(0,2),(1,2)})
        graph,_=project(truth);g={'n':graph.n,'edges':sorted(graph.edges)};h={'n':truth.n,'hyperedges':sorted(truth.edges)}
        return {'scenario':s,'seed':seed,'source_sha256':source,'role':'DEV','seed_role':'S2-DEV',
            'graph':g,'truth':h,'graph_hash':content_hash(g),'truth_hash':content_hash(h),
            'N3':sum(len(e)==3 for e in truth.edges),'observed_moments':observed_statistics(graph),
            'generation':{'n':s['n'],'alpha':s['alpha'],'tau':s['tau'],'b':s['b'],'seed':seed,
                'intercept_calibrated_after_effects':False}}
    monkeypatch.setattr(dev,'_make_record',record)
    def common(graph,cfg,rng=None,*,moment_set='RE3',bank=None):
        validate_public_config(cfg);calls.append((moment_set,graph_only_hash(graph),int(rng.integers(2**32))));return fake_fit(.5)
    def ext3(graph,cfg,rng=None):
        validate_public_config(cfg);calls.append(('N1',graph_only_hash(graph),int(rng.integers(2**32))));return fake_fit(.2)
    def ext5(graph,cfg,bank=None,rng=None,*,evidence_dir=None):
        validate_public_config(cfg);calls.append(('N2',graph_only_hash(graph),int(rng.integers(2**32))))
        result=fake_fit(.3);result.update(pipeline_stages={'pilot':fake_fit(.4)},calibration=None,total_population_calls=8)
        return result
    def legacy(graph,cfg):
        assert not {'truth','scenario','true_b','N3'}&set(cfg)
        calls.append(('B0',graph_only_hash(graph),cfg['seed']));return fake_fit(.6)
    monkeypatch.setattr(dev,'fit_common',common);monkeypatch.setattr(dev,'fit_ext3',ext3)
    monkeypatch.setattr(dev,'fit_ext5',ext5);monkeypatch.setattr(dev,'_legacy',legacy)
    return calls


def _job(tmp_path,b=.1,name='a'):
    s={'id':name,'n':20,'alpha':-2.,'tau':1.5,'b':b,'a_n':5.,'lambda3':20*b/3}
    return {'scenario':s,'replicate':11,'generation_seed':dev.development_seed(82,s,11),
        'source_sha256':'7'*64,'config_hash':'cfg','public_config':validate_public_config(),
        'fingerprint':content_hash(s),'checkpoint':str(tmp_path/name/'fit.json.gz'),
        'record_path':str(tmp_path/name/'record.json.gz'),'direct_directory':str(tmp_path/'direct'),
        'deadline':time.monotonic()+600,'B2_planned':False,'limited_diagnostic_planned':False,
        'resource_admission_seconds':120}


def test_worker_reuses_actual_pilot_no_truth_seed_and_resumes_immutable_checkpoint(tmp_path,worker_fixtures):
    one=dev._run_dev_graph(_job(tmp_path,.1,'one'));two=dev._run_dev_graph(_job(tmp_path,.5,'two'))
    assert len(worker_fixtures)==8  # four actual APIs per graph, five outputs
    assert worker_fixtures[:4]==worker_fixtures[4:]  # same G, different H/theta labels
    p1=dev._read(one['checkpoint']);p2=dev._read(two['checkpoint'])
    assert p1['truth_hash']!=p2['truth_hash'] and p1['graph_hash']==p2['graph_hash']
    assert p1['fit_seeds']==p2['fit_seeds']
    assert p1['fits']['B3']['estimate']==p1['fits']['N2']['pipeline_stages']['pilot']['estimate']
    assert p1['fits']['B3']['estimate']['b']==.4 and p1['fits']['N2']['estimate']['b']==.3
    assert p1['B3_was_not_refitted'] and not p1['main_fits_received_target_truth']
    before=sha256_file(Path(one['checkpoint']));resumed=dev._run_dev_graph(_job(tmp_path,.1,'one'))
    assert resumed['resumed'] and len(worker_fixtures)==8 and sha256_file(Path(one['checkpoint']))==before
    Path(one['checkpoint']).write_bytes(Path(one['checkpoint']).read_bytes()+b'changed')
    with pytest.raises(dev.DevelopmentIntegrityError):dev._run_dev_graph(_job(tmp_path,.1,'one'))


def test_paused_N1_is_only_a_labeled_mechanism_output(tmp_path,worker_fixtures):
    job=_job(tmp_path);job['paused_candidates']=['N1']
    out=dev._run_dev_graph(job);payload=dev._read(out['checkpoint'])
    n1=next(r for r in payload['rows'] if r['method']=='N1')
    assert n1['candidate_paused'] and n1['candidate_use']=='paused_candidate_mechanism'
    assert payload['fits']['N1']['candidate_paused'] and payload['paused_candidates']==['N1']


def test_unrun_graph_keeps_every_planned_main_and_mechanism_row(tmp_path):
    job=_job(tmp_path);job.update(B2_planned=True,limited_diagnostic_planned=True)
    result=dev._not_run(job,'budget')
    assert len(result['rows'])==5 and len(result['mechanism_rows'])==3
    assert all(not r['legal_output'] and r['graph_hash'] is None for r in result['rows'])
    assert result['diagnostic']['status']=='planned_not_run'


def test_B2_weight_uses_actual_pilot_full_matrix_and_never_oracle(tmp_path,worker_fixtures,monkeypatch):
    def ext5(graph,cfg,bank=None,rng=None,*,evidence_dir=None):
        f=fake_fit();f.update(pipeline_stages={'pilot':fake_fit(.4)},
            calibration={'raw_covariance':np.eye(9)},total_population_calls=8)
        return f
    weights=[]
    def solve(n,X,name,weight,**kwargs):
        validate_public_config(kwargs['public_config']);weights.append(np.array(weight))
        assert name=='RE4' and np.shape(X)==(9,)
        assert 'true_theta' not in kwargs and 'oracle_start' not in kwargs
        return fake_fit(.7)
    monkeypatch.setattr(dev,'fit_ext5',ext5);monkeypatch.setattr(dev,'solve_box_minimum_distance',solve)
    job=_job(tmp_path);job['B2_planned']=True
    result=dev._run_dev_graph(job);payload=dev._read(result['checkpoint'])
    assert len(weights)==1 and np.diag(weights[0])==pytest.approx([49,4900,25,1_000_000])
    weighted=payload['mechanism_fits']['B2-RE4-PILOT-W']
    assert weighted['weight_anchor']=='actual graph-only EXT5 pilot'
    assert not weighted['target_truth_used_for_weight']
    assert result['native_fit_attempts']==4 and result['mechanism_fit_attempts']==2


def test_admission_requires_three_closed_same_source_gate_summaries(tmp_path):
    experiments=[]
    for phase,name,summary in [('s2a_validation','summary.json',{'gate_A_mathematical_harness_passed':True}),
            ('s2b_geometry','geometry_summary.json',{'gate_B':'needs_review','per_candidate':{
                'EXT5-C10':{'status':'supported'},'EXT3-C10':{'status':'needs_review'}}}),
            ('s2c_oracle','oracle_summary.json',{'Gate_C_statistical_screen_passed':True})]:
        directory=tmp_path/'runs'/phase;write_json(directory/name,summary)
        index={name:sha256_file(directory/name)};write_json(directory/'artifact_index.json',index)
        write_json(directory/'run_manifest.json',{'source_sha256':'frozen',
            'artifact_index_sha256':sha256_file(directory/'artifact_index.json')})
        experiments.append({'experiment':phase,'run_id':str(directory.relative_to(tmp_path)),
            'source_sha256':'frozen','status':'completed'})
    write_json(tmp_path/'reports/stage4/s2/results_manifest.json',{'experiments':experiments})
    assert not dev._admission(tmp_path,{'source_sha256':'frozen'})['eligible']
    write_json(tmp_path/'reports/stage4/s2/development_admission.json',{'source_sha256':'frozen',
        'approved_for_S2d':True,'reviewed_oracle_run_id':'runs/s2c_oracle',
        'reviewed_oracle_summary_sha256':sha256_file(tmp_path/'runs/s2c_oracle/oracle_summary.json'),
        'reason':'Synthetic controller expert check; no research executed'})
    admission=dev._admission(tmp_path,{'source_sha256':'frozen'})
    assert admission['eligible'] and admission['paused_candidates']==['N1']
    assert not dev._admission(tmp_path,{'source_sha256':'different-source'})['eligible']
    file=tmp_path/'runs/s2c_oracle/oracle_summary.json'
    file.write_text(file.read_text()+'corrupted')
    with pytest.raises(dev.DevelopmentIntegrityError):dev._admission(tmp_path,{'source_sha256':'frozen'})


def test_failed_gate_cannot_generate_bank_or_DEV(tmp_path,monkeypatch):
    monkeypatch.setattr(dev,'_admission',lambda *a:{'eligible':False,'reason':'Gate C pending','sources':{}})
    monkeypatch.setattr(dev,'_build_bank',lambda *a:pytest.fail('No bank before prerequisites'))
    monkeypatch.setattr(dev,'_make_record',lambda *a:pytest.fail('No DEV before prerequisites'))
    result=dev.run_development(tmp_path,tmp_path/'D',{'workers':1,'bootstrap_draws':10},{'source_sha256':'freeze'})
    assert result['status']=='pending_prerequisites' and result['generated_DEV_graphs']==0


def test_adaptive_summary_keeps_covariance_and_mean_terms_without_zero_bias_assumption():
    records=[]
    for w,e,R in (([1.,2.],[2.,1.],.1),([3.,1.],[-1.,2.],-.2)):
        noise=float(np.array(w)@e)
        records.append({'scenario_id':'s','diagnostic':{'status':'ok','adaptive_weight':w,'epsilon':e,
            'w_epsilon':noise,'w_R':R}})
    out=dev._adaptive_summary(records)[0]
    assert out['sample_covariance_identity_error']<1e-14
    assert out['mean_w_epsilon']!=0
    mse=out['mean_noise_squared']+out['mean_curvature_squared']+out['mean_noise_curvature_cross']
    assert mse==pytest.approx(np.mean([(4.+.1)**2,(-1.-.2)**2]))
    missing=dev._adaptive_summary([{'scenario_id':'u','diagnostic':{'status':'undefined_pilot_rank'}}])[0]
    assert missing['planned']==1 and missing['defined']==0 and missing['undefined']==1


def test_adaptive_and_nonlinear_error_identities_use_only_postfit_synthetic_algebra(monkeypatch):
    rng=np.random.default_rng(144);B=rng.normal(size=(9,3));curve=rng.normal(size=9)*.01
    def population(n,theta,name,Q):
        t=np.array(theta);values=B@t+curve*(t@t);J=B+2*curve[:,None]*t
        ix=list(range(9)) if name=='ALL9' else list(dev.MOMENT_SETS[name])
        return {'values':values[ix],'jacobian':J[ix]}
    monkeypatch.setattr(dev,'population_selected_moments',population)
    s={'id':'postfit','n':20,'alpha':.2-math.log(19),'tau':.5,'b':1.,'a_n':5.}
    truth=np.array([.2,.25,1.]);X=B@truth+curve*(truth@truth)+rng.normal(size=9)*.02
    n2=fake_fit(.8);n2['theta']=np.array([.1,.3,.8]);pilot=fake_fit(.6);pilot['theta']=np.array([0.,.2,.6])
    n2.update(pipeline_stages={'pilot':pilot},calibration={'weight_scaled':np.eye(5),'working_covariance_scaled':np.eye(5)})
    reference={'raw_covariance':np.diag(dev.SCALES**2),'calibration_source':{'role':'CAL','R':500,'fixture':True}}
    d=dev._adaptive_diagnostic(Graph(20,set()),X,s,n2,validate_public_config(),reference)
    assert d['status']=='ok' and d['postfit_only']
    assert d['proxy_identity_error']<1e-12
    assert d['exact_nonlinear_error_decomposition']['identity_max_error']<1e-12
    summary=dev._adaptive_summary([{'scenario_id':'postfit','diagnostic':d}])[0]
    assert abs(summary['six_term_sum_minus_subset_mse'])<1e-12
    assert summary['b_mse_on_decomposition_subset']==pytest.approx(.2**2)
    restored=json.loads(json.dumps(jsonable(d)))
    assert dev._adaptive_summary([{'scenario_id':'postfit','diagnostic':restored}])[0]==summary


def test_direct_closing_audit_counts_completed_attempted_and_planned_seed_units(tmp_path,monkeypatch):
    cfg=validate_public_config();directory=tmp_path/'contentkey';directory.mkdir()
    path=directory/'calibration_outcome.json.gz';path.write_bytes(b'synthetic checked-outcome fixture')
    checked={'identity':{'conditioning_graph_hash':'g','version':cfg['bank_version'],
        'master_seed':cfg['master_seed'],'R_planned':64,'time_limit':3.,'seeds_planned':list(range(64))},
        'completed_seeds':list(range(4)),'attempted_seeds':list(range(5)),
        'status':'resource_failure','node':None}
    monkeypatch.setattr(dev,'read_direct_calibration_outcome',lambda p:copy.deepcopy(checked))
    audit=dev._audit_direct_archives(tmp_path,cfg)
    assert len(audit['completed_seeds'])==4 and len(audit['attempted_seeds'])==5
    assert len(audit['planned_seeds'])==64 and audit['conditioning_graph_hashes']=={'g'}
    assert audit['nodes']==[]
    checked['identity']['time_limit']=4.
    with pytest.raises(dev.DevelopmentIntegrityError,match='undeclared'):
        dev._audit_direct_archives(tmp_path,cfg)
    checked['identity']['time_limit']=3.
    (directory/'calibration_node.json.gz').write_bytes(b'orphan not admissible')
    with pytest.raises(dev.DevelopmentIntegrityError,match='matching'):
        dev._audit_direct_archives(tmp_path,cfg)


def test_controller_records_all_600_pending_units_without_generating_any_data(tmp_path,monkeypatch):
    frozen=FrozenBank()
    monkeypatch.setattr(dev,'_admission',lambda *a:{'eligible':True,'reason':'synthetic gates','sources':{}})
    meta={'directory':str(tmp_path/'bank'),'manifest_sha256':'m','bank_hash':frozen.bank_hash,
        'complete':True,'public_SIM_CAL_graphs':0}
    monkeypatch.setattr(dev,'_build_bank',lambda *a:(frozen,meta))
    monkeypatch.setattr(dev,'_prepare_grid',lambda *a:([],{'hash':'public-grid'}))
    monkeypatch.setattr(dev,'_source_plan',lambda *a:(_ for _ in ()).throw(ValueError('no synthetic Oracle reference')))
    monkeypatch.setattr(dev.FrozenBank,'load',lambda path:frozen)
    monkeypatch.setattr(dev,'_run_jobs',lambda jobs,*a:[dev._not_run(job,'synthetic resource stop') for job in jobs])
    monkeypatch.setattr(dev,'_make_record',lambda *a:pytest.fail('No data in controller contract test'))
    result=dev.run_development(tmp_path,tmp_path/'D',{'workers':1,'bootstrap_draws':10},{'source_sha256':'freeze'})
    assert result['planned_DEV_graphs']==600 and result['generated_DEV_graphs']==0
    assert result['main_output_rows']==3000 and result['not_run_or_failed_graphs']==600
    assert result['mechanism_output_rows_including_Oracle']==260
    assert result['gate_D']=='needs_review' and not result['S2e_authorized']
    assert all(x['status']=='planned_not_run' for x in result['planned_not_run_diagnostics'])


def test_worker_failure_is_closed_and_not_retried(tmp_path,monkeypatch):
    job=_job(tmp_path)
    original=dev._worker_failure(job,RuntimeError('synthetic closed failure'))
    assert original['status']=='worker_failed'
    monkeypatch.setattr(dev,'_state',lambda *a:pytest.fail('Closed failure must not refit or simulate'))
    restored=dev._run_dev_graph(job)
    assert restored['resumed'] and restored['status']=='worker_failed'
    assert len(restored['rows'])==5


def test_resource_stop_still_recovers_already_closed_graphs(tmp_path,worker_fixtures):
    job=_job(tmp_path);dev._run_dev_graph(job);calls=len(worker_fixtures)
    pending=_job(tmp_path,.5,'pending')
    out=dev._run_jobs([pending,job],1,time.monotonic()-1,lambda:None)
    assert len(out)==2 and out[0]['status']=='not_run' and out[1]['resumed']
    assert len(worker_fixtures)==calls


def test_missing_closed_evidence_cannot_trigger_a_favorable_refit(tmp_path,worker_fixtures):
    job=_job(tmp_path);dev._run_dev_graph(job);calls=len(worker_fixtures)
    Path(job['checkpoint']).unlink()
    with pytest.raises(dev.DevelopmentIntegrityError,match='restore rather than refit'):
        dev._run_dev_graph(job)
    assert len(worker_fixtures)==calls
