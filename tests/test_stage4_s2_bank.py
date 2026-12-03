"""Technical covariance fixtures; no research bank or target samples are run."""
import copy
import dataclasses
import gzip
import itertools
import json
import signal
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ihr.data import Graph, Hypergraph, project
from ihr.io import content_hash
import ihr.stage4_s2_bank as bank


@pytest.fixture
def synthetic_records(monkeypatch):
    calls=[]
    def record(parameters,seed):
        calls.append((parameters,seed));rng=np.random.default_rng(seed)
        pairs={(i,i+1) for i in range(parameters.n-1) if rng.random()<.35}
        triples={(0,1,2)} if parameters.b>0 and seed%2 else set();truth=Hypergraph(parameters.n,pairs|triples);graph,_=project(truth)
        g={"n":graph.n,"edges":sorted(graph.edges)};h={"n":truth.n,"hyperedges":sorted(truth.edges)}
        # Independent synthetic numerical observations exercise matrix algebra.
        X=rng.normal(size=9)*np.sqrt(1+parameters.a+parameters.v+parameters.b)
        return {"graph":g,"truth":h,"graph_hash":content_hash(g),"truth_hash":content_hash(h),
            "N3":len(triples),"seed":int(seed),"observed_moments":X.tolist(),
            "public_simulation_parameters":parameters.to_dict(),"fixture":"technical_only"}
    monkeypatch.setattr(bank,"_calibration_record",record)
    return calls


def node(a=2.,v=0.,b=0.,n=20,**kwargs):
    return bank.build_calibration_node(bank.public_simulation_parameters(n,a,v,b),**kwargs)


def test_public_axes_and_grid_do_not_generate_samples(monkeypatch):
    monkeypatch.setattr(bank,"simulate_iid",lambda *a,**k:pytest.fail("Grid design must not sample"))
    assert len(list(itertools.product(*bank.public_bank_axes(100).values())))==72
    assert bank.public_bank_axes(300)["b"]==(0.,.01,.05,.25,1.,4.)
    grid=bank.legal_bank_grid(3)
    assert grid["nodes"]==() and grid["invalid_nodes"]
    assert not grid["simulation_started"]


def test_typed_node_retains_covariance_counts_original_graphs_and_seed_prefixes(synthetic_records):
    params=bank.public_simulation_parameters(20,2.,.25,1.)
    a=bank.build_calibration_node(params,{"calibration_R":32})
    b=bank.build_calibration_node(params,{"calibration_R":64})
    assert a.seeds==b.seeds[:32] and a.X==b.X[:32]
    assert len(a.records_json)==32 and len(b.records_json)==64
    assert np.array(a.covariance)==pytest.approx(np.cov(np.array(a.X),rowvar=False,ddof=1))
    assert a.to_dict()["information_regime"]=="public SIM-CAL"
    assert not a.to_dict()["covariance_is_true_population"]
    assert bank.CalibrationNode.from_dict(a.to_dict()).node_hash==a.node_hash
    with pytest.raises(dataclasses.FrozenInstanceError):a.version="modified"
    with pytest.raises(TypeError):bank.build_calibration_node({"n":20,"a":2,"v":0,"b":1})


def test_convex_multilinear_same_n_interpolation_is_order_invariant(synthetic_records):
    axes={20:{"a":[2.,5.],"v":[0.,.25],"b":[0.,1.]}}
    nodes=tuple(node(a,v,b) for a,v,b in itertools.product(axes[20]["a"],axes[20]["v"],axes[20]["b"]))
    one=bank.FrozenBank(nodes,axes);two=bank.FrozenBank(tuple(reversed(nodes)),axes)
    assert one.bank_hash==two.bank_hash
    query=one.lookup(20,3.5,.125,.5);expected=sum(np.array(n.covariance)/8 for n in nodes)
    assert query["status"]=="ok" and len(query["corners"])==8
    assert query["raw_covariance"]==pytest.approx(expected)
    assert query["weight_sum"]==pytest.approx(1.)
    assert all(c["weight"]==.125 for c in query["corners"])
    assert np.linalg.eigvalsh(query["raw_covariance"]).min()>0
    assert not query["bank_mutated"] and not query["nearest_clipping_used"]
    assert one.lookup(300,3.5,.125,.5)["reason"]=="no_same_n_bank"
    with pytest.raises(TypeError):one.axes_by_n[20]["a"]=(2.,9.)


def test_missing_illegal_corners_or_out_of_bank_pilot_require_direct_without_clip(synthetic_records):
    n=node();frozen=bank.FrozenBank((n,),{20:{"a":[2.,5.],"v":[0.,.25],"b":[0.,1.]}})
    exact=frozen.lookup(20,2.,0.,0.)
    assert exact["status"]=="ok" and len(exact["corners"])==1
    assert frozen.lookup(20,3.,.1,.2)["reason"]=="missing_or_illegal_corner"
    outside=frozen.lookup(20,1.9,0.,0.)
    assert outside["status"]=="needs_direct_calibration" and not outside["nearest_clipping_used"]
    assert frozen.lookup(20,2.,0.,-1.)["raw_covariance"] is None
    restricted={"parameter_bounds":{"lower":[n.parameters.c+.01,0.,0.],"upper":[5.,6.25,4.]}}
    assert frozen.lookup(20,2.,0.,0.,restricted)["reason"]=="illegal_corner_for_public_box"
    with pytest.raises(ValueError):frozen.lookup(True,2.,0.,0.)


def test_working_covariance_uses_selected_block_and_fixed_weak_ridge_or_identity():
    full=np.eye(9);full[8,8]=0.
    selected=bank.prepare_working_covariance(full,[0,4,5,2,7])
    assert selected["covariance_method"]=="RAW"  # unused ninth column rank does not matter
    assert selected["weight_scaled"]@selected["working_covariance_scaled"]==pytest.approx(np.eye(5))
    rank_one=np.ones((9,9));fit=bank.prepare_working_covariance(rank_one,[0,4,7])
    mean_diag=np.mean(np.diag(rank_one[np.ix_([0,4,7],[0,4,7])])/bank.SCALES[[0,4,7]]**2)
    assert fit["covariance_method"]=="WEAK-RIDGE"
    assert fit["ridge_epsilon_scaled"]==pytest.approx(1e-8*mean_diag)
    assert np.array_equal(fit["raw_covariance"],rank_one)
    zero=bank.prepare_working_covariance(np.zeros((9,9)),[0,4,7])
    assert zero["covariance_method"]=="IDENTITY" and zero["ridge_epsilon_scaled"]==0.
    assert zero["raw_covariance_available"] and not zero["raw_matrix_clipped_or_projected"]
    indefinite=np.eye(9);indefinite[4,4]=-1
    with pytest.raises(ValueError,match="indefinite"):bank.prepare_working_covariance(indefinite,[0,4,7])


def test_explicit_direct_calibration_is_per_graph_deterministic_cache_and_order_invariant(tmp_path,synthetic_records):
    empty=bank.FrozenBank();pilot=[0.,.25,.5]
    g1=bank.graph_only_hash(Graph(20,{(0,1)}));g2=bank.graph_only_hash(Graph(20,{(2,3)}))
    request=bank.lookup_pilot_covariance(pilot,20,empty,graph_hash=g1)
    assert request["status"]=="needs_direct_calibration" and len(synthetic_records)==0
    first=bank.lookup_pilot_covariance(pilot,20,empty,graph_hash=g1,allow_direct=True,evidence_dir=tmp_path)
    bank.lookup_pilot_covariance(pilot,20,empty,graph_hash=g2,allow_direct=True,evidence_dir=tmp_path)
    count=len(synthetic_records)
    again=bank.lookup_pilot_covariance(pilot,20,empty,graph_hash=g1,allow_direct=True,evidence_dir=tmp_path)
    assert count==128 and len(synthetic_records)==128
    assert first["node_hash"]==again["node_hash"]
    assert np.array_equal(first["weight_scaled"],again["weight_scaled"])
    assert first["direct_graphs"]==64 and first["direct_graph_cap_per_target"]==64
    assert not first["global_first_come_budget_used"]
    assert first["calibration_evidence_sha256"]==again["calibration_evidence_sha256"]
    assert empty.nodes==()


def test_direct_cap_falls_back_without_faking_a_sample_covariance(synthetic_records):
    frozen=bank.FrozenBank();config={"direct_max_graphs_per_target":0}
    result=bank.lookup_pilot_covariance([0.,.25,.5],20,frozen,config,allow_direct=True)
    assert result["covariance_method"]=="IDENTITY" and result["direct_graphs"]==0
    assert result["calibration_source"]=="fixed_scale_budget_fallback"
    assert result["raw_covariance"] is None and result["raw_spectral"] is None
    assert not result["raw_covariance_available"] and not synthetic_records


def test_direct_nodes_cannot_be_promoted_to_shared_bank(synthetic_records):
    p=bank.public_simulation_parameters(20,2.,.25,1.)
    n=bank.build_calibration_node(p,graph_hash=bank.graph_only_hash(Graph(20,{(0,1)})))
    assert n.seed_role=="S2-CAL-DIRECT"
    with pytest.raises(ValueError,match="shared"):
        bank.FrozenBank((n,),{20:{"a":[2.],"v":[.25],"b":[1.]}})


def test_frozen_bank_round_trip_integrity_and_no_overwrite(tmp_path,synthetic_records):
    n=node();frozen=bank.FrozenBank((n,),{20:{"a":[2.],"v":[0.],"b":[0.]}})
    saved=frozen.save(tmp_path);restored=bank.FrozenBank.load(tmp_path)
    assert saved["nodes"]==1 and restored.bank_hash==frozen.bank_hash
    assert restored.nodes[0].X==n.X
    assert frozen.save(tmp_path)==saved
    changed=bank.FrozenBank((),{20:{"a":[2.],"v":[0.],"b":[0.]}})
    with pytest.raises(ValueError,match="overwrite"):changed.save(tmp_path)
    before={str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*') if p.is_file()}
    alternate=bank.FrozenBank((node(5.),),{20:{"a":[5.],"v":[0.],"b":[0.]}})
    with pytest.raises(ValueError,match="overwrite"):alternate.save(tmp_path)
    assert {str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*') if p.is_file()}==before
    manifest=tmp_path/"bank_manifest.json.gz"
    with gzip.open(manifest,"rt") as f:value=json.load(f)
    path=tmp_path/value["nodes"][0]["path"]
    path.write_bytes(path.read_bytes()+b'corruption')
    with pytest.raises(ValueError,match="changed"):bank.FrozenBank.load(tmp_path)


def test_calibration_evidence_and_coordinate_consistency_are_checked(synthetic_records):
    with pytest.raises(ValueError,match="disagrees"):
        bank.PublicSimulationParameters(20,0.,.25,.5,2.)
    n=node();bad=n.to_dict();bad["parameters"]["alpha"]+=1.
    with pytest.raises(ValueError,match="changed"):bank.CalibrationNode.from_dict(bad)
    bad=copy.deepcopy(n.to_dict());record=json.loads(bad["records_json"][0]);record["seed"]+=1
    bad["records_json"]=list(bad["records_json"]);bad["records_json"][0]=json.dumps(record)
    with pytest.raises(ValueError,match="metadata"):bank.CalibrationNode.from_dict(bad)


def test_concurrent_same_graph_direct_cache_builds_exactly_one_calibration(tmp_path,synthetic_records):
    frozen=bank.FrozenBank();h=bank.graph_only_hash(Graph(20,{(1,2)}))
    def lookup(_):return bank.lookup_pilot_covariance([0.,.25,.5],20,frozen,graph_hash=h,
        allow_direct=True,evidence_dir=tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:a,b=list(pool.map(lookup,range(2)))
    assert len(synthetic_records)==64 and a['node_hash']==b['node_hash']
    assert np.array_equal(a['weight_scaled'],b['weight_scaled'])
    assert a['calibration_evidence_sha256']==b['calibration_evidence_sha256']


def test_direct_timeout_archives_partial_prefix_and_failure_is_not_retried(tmp_path,synthetic_records,monkeypatch):
    record=bank._calibration_record
    def slow(p,seed):
        time.sleep(.01);return record(p,seed)
    monkeypatch.setattr(bank,'_calibration_record',slow)
    h=bank.graph_only_hash(Graph(20,{(3,4)}));frozen=bank.FrozenBank()
    kwargs=dict(graph_hash=h,allow_direct=True,evidence_dir=tmp_path,time_limit=.045)
    first=bank.lookup_pilot_covariance([0.,.25,.5],20,frozen,**kwargs)
    assert first['calibration_status']=='resource_failure'
    assert first['calibration_source']=='fixed_scale_calibration_resource_failure_fallback'
    assert first['covariance_method']=='IDENTITY' and first['raw_covariance'] is None
    assert not first['incomplete_sample_covariance_used'] and first['direct_graphs']<64
    assert first['direct_attempted_graphs'] in (first['direct_graphs'],first['direct_graphs']+1)
    saved=bank.read_direct_calibration_outcome(first['calibration_outcome_path'])
    assert saved['completed_seeds']==saved['identity']['seeds_planned'][:first['direct_graphs']]
    assert len(saved['partial_records'])==first['direct_graphs'] and saved['node'] is None
    assert saved['budget']['deadline_mode']=='POSIX_interrupt'
    monkeypatch.setattr(bank,'_calibration_record',lambda *a:pytest.fail('A failed same-key calibration must stay closed'))
    again=bank.lookup_pilot_covariance([0.,.25,.5],20,frozen,**kwargs)
    assert again['calibration_cache_hit'] and again['calibration_status']=='resource_failure'
    assert again['calibration_budget']==first['calibration_budget']
    assert again['calibration_outcome_sha256']==first['calibration_outcome_sha256']
    assert not list(tmp_path.glob('*/calibration_node.json.gz'))


def test_direct_budget_key_includes_limit_and_completed_cache_keeps_original_budget(tmp_path,synthetic_records):
    h=bank.graph_only_hash(Graph(20,{(6,7)}));frozen=bank.FrozenBank()
    kwargs=dict(graph_hash=h,allow_direct=True,evidence_dir=tmp_path)
    first=bank.lookup_pilot_covariance([0.,.25,.5],20,frozen,**kwargs,time_limit=3.)
    count=len(synthetic_records)
    again=bank.lookup_pilot_covariance([0.,.25,.5],20,frozen,**kwargs,time_limit=3.)
    assert first['calibration_status']=='complete' and not first['calibration_cache_hit']
    assert again['calibration_cache_hit'] and len(synthetic_records)==count
    assert first['calibration_budget']==again['calibration_budget']
    other=bank.lookup_pilot_covariance([0.,.25,.5],20,frozen,**kwargs,time_limit=4.)
    assert other['calibration_cache_key']!=first['calibration_cache_key'] and len(synthetic_records)==count+64
    assert first['node_hash']==other['node_hash'] # fixed seeds; limit does not alter the SIM population
    before=signal.getsignal(signal.SIGALRM)
    assert signal.getitimer(signal.ITIMER_REAL)==(0.,0.) and before is signal.getsignal(signal.SIGALRM)


def test_direct_non_main_thread_deadline_keeps_complete_graphs_but_no_small_R_covariance(tmp_path,synthetic_records,monkeypatch):
    record=bank._calibration_record
    def slow(p,seed):time.sleep(.01);return record(p,seed)
    monkeypatch.setattr(bank,'_calibration_record',slow)
    kwargs=dict(graph_hash=bank.graph_only_hash(Graph(20,{(8,9)})),allow_direct=True,
        evidence_dir=tmp_path,time_limit=.025)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first=pool.submit(bank.lookup_pilot_covariance,[0.,.25,.5],20,bank.FrozenBank(),**kwargs).result()
    assert first['calibration_status']=='resource_failure' and first['raw_covariance'] is None
    assert first['calibration_budget']['deadline_mode']=='per_graph_deadline'
    assert first['direct_attempted_graphs']==first['direct_graphs']
    assert first['calibration_budget']['wall_seconds']>=.025


def test_direct_native_failure_is_cached_and_untimed_calls_keep_process_memory_evidence(synthetic_records,monkeypatch):
    h=bank.graph_only_hash(Graph(20,{(10,11)}));cfg={'seed':73731}
    def broken(*args):raise FloatingPointError('synthetic failure')
    monkeypatch.setattr(bank,'_calibration_record',broken)
    kwargs=dict(graph_hash=h,allow_direct=True)
    first=bank.lookup_pilot_covariance([0.,.25,.5],20,bank.FrozenBank(),cfg,**kwargs)
    assert first['calibration_status']=='calibration_failure' and first['direct_graphs']==0
    assert first['calibration_outcome']['failure']['type']=='FloatingPointError'
    assert first['calibration_cache_scope']=='process_memory'
    monkeypatch.setattr(bank,'_calibration_record',lambda *a:pytest.fail('Native failure must not retry'))
    again=bank.lookup_pilot_covariance([0.,.25,.5],20,bank.FrozenBank(),cfg,**kwargs)
    assert again['calibration_cache_hit'] and again['calibration_budget']==first['calibration_budget']


def test_direct_outcome_tampering_or_orphan_node_requires_review(tmp_path,synthetic_records):
    kwargs=dict(graph_hash=bank.graph_only_hash(Graph(20,{(12,13)})),allow_direct=True,
        evidence_dir=tmp_path,time_limit=3.)
    first=bank.lookup_pilot_covariance([0.,.25,.5],20,bank.FrozenBank(),**kwargs)
    path=bank.Path(first['calibration_outcome_path'])
    with gzip.open(path,'rt') as f:value=json.load(f)
    value['budget']['wall_seconds']+=1.
    bank._save_gzip(path,value)
    with pytest.raises(ValueError,match='checksum'):
        bank.lookup_pilot_covariance([0.,.25,.5],20,bank.FrozenBank(),**kwargs)
    path.unlink()
    with pytest.raises(ValueError,match='restore/review'):
        bank.lookup_pilot_covariance([0.,.25,.5],20,bank.FrozenBank(),**kwargs)


@pytest.mark.parametrize('seconds',[0,-1,float('nan'),True])
def test_direct_limit_is_strictly_positive(seconds):
    with pytest.raises(ValueError):
        bank.lookup_pilot_covariance([0.,.25,.5],20,bank.FrozenBank(),time_limit=seconds)
