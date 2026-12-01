"""Micro fixtures verify orchestration; these are not E1/E3 research results.

Research gates are bypassed only by the explicit ``micro_project`` fixture.
Gate rejection itself is tested independently without that monkeypatch.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import signal
import time

import numpy as np
import pytest
import yaml

from ihr import api, experiments
from ihr.data import Graph, Hypergraph, all_pairs, project
from ihr.io import content_hash, sha256_file, save_graph, save_truth, write_json
from ihr.provenance import source_version
from ihr.inference import posterior


@pytest.fixture
def micro_project(tmp_path,monkeypatch):
    root=tmp_path/"fixture_project"
    (root/"src").mkdir(parents=True)
    (root/"configs").mkdir()
    (root/"src/probe.py").write_text("FIXTURE = True\n")
    monkeypatch.setattr(experiments,"_check_gates",lambda config,root:None)
    return root


def config_file(root,experiment="e1",**overrides):
    config={"experiment":experiment,"max_order":3,"n":[6],"repetitions":2,"seed":91,"bootstrap":20,"smoke":True,"methods":["pairwise","triangles_residual"],"time_limit":5}
    if experiment=="e1": config.update(delta2=[-.4],delta3=[-.4])
    if experiment in ("e3","e4"):
        config.update(sigma_u=[.7],background_degree=[1.],higher_degree=[.5],pure_dyad=[False,True])
    config.update(overrides)
    path=root/"configs"/(experiment+"_fixture.yaml")
    path.write_text(yaml.safe_dump(config))
    return path,config


def rows_at(directory):
    return json.loads((directory/"records.json").read_text())


def test_e1_micro_run_shared_graph_oracle_isolation_and_resume(micro_project,monkeypatch):
    root=micro_project
    path,config=config_file(root,methods=["pairwise","triangles_residual","oracle_heterogeneous"])
    calls=[]; ordinary=experiments.reconstruct; oracle=experiments.oracle_reconstruct
    def spy(graph,public,rng):
        assert not {"truth","higher_edges","rho","pi","communities"}&set(public)
        calls.append(("ordinary",id(graph),frozenset(graph.edges)))
        return ordinary(graph,public,rng)
    def oracle_spy(graph,parameters,public,rng):
        assert set(parameters)=={"rho","pi","higher_edges"}
        calls.append(("oracle",id(graph),frozenset(graph.edges)))
        return oracle(graph,parameters,public,rng)
    monkeypatch.setattr(experiments,"reconstruct",spy)
    monkeypatch.setattr(experiments,"oracle_reconstruct",oracle_spy)
    directory=experiments.run_experiment(path,root)
    assert len(calls)==6
    for start in (0,3): assert len({entry[1] for entry in calls[start:start+3]})==1
    records=rows_at(directory)
    assert len({r["instance_id"] for r in records})==2
    assert all(r["information_regime"]=="graph_only" for r in records if r["method"]=="pairwise")
    assert all(r["information_regime"].startswith("oracle") for r in records if r["method"].startswith("oracle"))
    expected_source=source_version(root)["source_sha256"]
    for record in records:
        assert record["config_hash"]==content_hash(config)[:16]
        assert record["source_sha256"]==expected_source
        input_file=directory/"instances"/record["instance_id"]/"graph.json"
        assert record["input_sha256"]==sha256_file(input_file)
    previous=len(calls)
    assert experiments.run_experiment(path,root,resume=True)==directory
    assert len(calls)==previous
    assert rows_at(directory)==records
    assert json.loads((directory/"run_manifest.json").read_text())["generated_networks"]==2


def test_e3_micro_positive_pure_controls_share_background_seeds(micro_project):
    path,_=config_file(micro_project,"e3",methods=["pairwise","oracle_uniform","oracle_heterogeneous"])
    directory=experiments.run_experiment(path,micro_project)
    records=rows_at(directory)
    assert len({r["instance_id"] for r in records})==4
    assert all(r["status"]=="ok" for r in records)
    for instance in (directory/"instances").iterdir():
        truth=json.loads((instance/"truth.json").read_text())
        public=json.loads((instance/"graph.json").read_text())
        assert "metadata" not in public and "generator_pi" not in public
        assert truth["metadata"]["prior_given_to_oracle"]=="positive_control_prior_even_for_pure_dyad"
    positive={r["graph_seed"] for r in records if not r["pure_dyad"]}
    pure={r["graph_seed"] for r in records if r["pure_dyad"]}
    assert positive==pure


def test_failures_and_timeouts_are_saved_instead_of_dropped(micro_project,monkeypatch):
    ordinary=experiments.reconstruct
    def failing(graph,config,rng):
        if config["method"]=="explode": raise ValueError("intentional fixture failure")
        if config["method"]=="slow": raise TimeoutError("intentional fixture timeout")
        return ordinary(graph,config,rng)
    monkeypatch.setattr(experiments,"reconstruct",failing)
    path,_=config_file(micro_project,methods=["pairwise","explode","slow"])
    directory=experiments.run_experiment(path,micro_project)
    records=rows_at(directory)
    assert len(records)==6
    assert sorted(r["status"] for r in records)==["failed","failed","ok","ok","timeout","timeout"]
    assert all(r.get("error_reason") and r.get("traceback") for r in records if r["status"]!="ok")
    manifest=json.loads((directory/"run_manifest.json").read_text())
    assert manifest["status"]=="completed_with_failures" and manifest["failures"]==4
    assert len(list((directory/"instances").glob("*/explode/*/records.json")))==2


def test_invalid_generation_is_retained(micro_project):
    path,_=config_file(micro_project,c2=100.)
    directory=experiments.run_experiment(path,micro_project)
    failures=json.loads((directory/"generation_failures.json").read_text())
    assert len(failures)==2 and all(r["status"]=="generation_failed" for r in failures)
    manifest=json.loads((directory/"run_manifest.json").read_text())
    assert manifest["generated_networks"]==0 and manifest["generation_failures"]==2


def test_unknown_background_gate_is_required(tmp_path):
    root=tmp_path; (root/"src").mkdir(); (root/"src/probe.py").write_text("X=1\n")
    write_json(root/"reports/e0/run_manifest.json",{"status":"passed","source_sha256":source_version(root)["source_sha256"]})
    with pytest.raises(RuntimeError,match="Unknown-background"):
        experiments._check_gates({"methods":["estimated_degree"]},root)


def test_e0_source_gate_includes_tests_and_rejects_stale_sources(tmp_path):
    root=tmp_path; (root/"src").mkdir(); (root/"tests").mkdir()
    (root/"src/probe.py").write_text("X=1\n"); test=root/"tests/test_probe.py"; test.write_text("def test_x(): pass\n")
    version=source_version(root)
    assert "tests/test_probe.py" in version["source_files"]
    write_json(root/"reports/e0/run_manifest.json",{"status":"passed","source_sha256":version["source_sha256"]})
    test.write_text("def test_x(): assert True\n")
    assert source_version(root)["source_sha256"]!=version["source_sha256"]
    with pytest.raises(RuntimeError,match="changed since E0"):
        experiments._check_gates({"methods":["pairwise"]},root)


def test_stale_oracle_gate_cannot_authorize_unknown_background(tmp_path):
    root=tmp_path; (root/"src").mkdir(); (root/"src/probe.py").write_text("X=1\n")
    version=source_version(root)
    write_json(root/"reports/e0/run_manifest.json",{"status":"passed","source_sha256":version["source_sha256"]})
    write_json(root/"reports/oracle_gate.json",{"status":"passed_smoke","source_sha256":"stale"})
    with pytest.raises(RuntimeError,match="Oracle|oracle"):
        experiments._check_gates({"methods":["estimated_degree"]},root)


def test_e5_requires_real_prepared_input_and_projection_consistency(micro_project):
    path,_=config_file(micro_project,"e5",datasets=[],methods=["pairwise"])
    with pytest.raises(ValueError,match="actual prepared"):
        experiments.run_experiment(path,micro_project)
    graph_path=micro_project/"data/graph.json"; truth_path=micro_project/"data/truth.json"
    save_graph(graph_path,Graph(6,{(0,2)})); save_truth(truth_path,Hypergraph(6,{(0,1)}))
    spec={"dataset":{"id":"inconsistent_fixture","graph":str(graph_path),"truth":str(truth_path)}}
    with pytest.raises(ValueError,match="projection|project"):
        experiments.make_instance(spec,{"experiment":"e5","max_order":3},0)


def test_resume_rechecks_external_e5_input_hash(micro_project,monkeypatch):
    graph_path=micro_project/"data/graph.json"; truth_path=micro_project/"data/truth.json"
    def replace_input(pair):
        save_graph(graph_path,Graph(6,{pair})); save_truth(truth_path,Hypergraph(6,{pair}))
    replace_input((0,1))
    dataset={"id":"external_fixture","graph":str(graph_path),"truth":str(truth_path)}
    path,_=config_file(micro_project,"e5",datasets=[dataset],methods=["pairwise"],repetitions=1)
    calls=[]; ordinary=experiments.reconstruct
    def spy(graph,config,rng): calls.append(graph.edges); return ordinary(graph,config,rng)
    monkeypatch.setattr(experiments,"reconstruct",spy)
    directory=experiments.run_experiment(path,micro_project)
    first=rows_at(directory)[0]["input_sha256"]
    replace_input((0,2))
    same=experiments.run_experiment(path,micro_project,resume=True)
    assert same==directory and len(calls)==2
    second=rows_at(directory)[0]["input_sha256"]
    assert second!=first
    assert second==sha256_file(next((directory/"instances").glob("*/graph.json")))


def test_known_noise_public_parameters_exclude_true_projection(micro_project,monkeypatch):
    captured=[]; ordinary=experiments.reconstruct
    def spy(graph,config,rng): captured.append(config); return ordinary(graph,config,rng)
    monkeypatch.setattr(experiments,"reconstruct",spy)
    path,_=config_file(micro_project,"e4",methods=["pairwise"],repetitions=1,pure_dyad=[False],sensitivity=[.8],noise_ratio=[.05],noise_parameters_known=True)
    experiments.run_experiment(path,micro_project)
    assert captured
    noise=captured[0]["inference"]["noise"]
    assert "true_projection_edges" not in noise
    assert set(noise)<={"s","f","sensitivity","false_positive"}


def test_e4_feasible_evaluation_uses_common_full_small_graph_universe(tmp_path):
    graph=Graph(4,{(0,1)})
    truth=Hypergraph(4,{(0,1,2)})
    metadata={"noise":{"s":.8,"f":.1,"true_projection_edges":[(0,1),(0,2),(1,2)]}}
    out=tmp_path/"noisy_evaluation"
    records=experiments._execute(graph,truth,None,"pairwise",{"max_order":3,"time_limit":2},out,metadata,{"method_seed":1,"instance_id":"fixture","dataset_id":"fixture"})
    assert records[0]["status"]=="ok"
    feasible=json.loads((out/"metrics_feasible_set.json").read_text())
    assert feasible["per_order"]["2"]["universe_size"]==6
    assert feasible["per_order"]["3"]["universe_size"]==4


def test_estimated_api_fit_mapping_and_local_regime(monkeypatch):
    from ihr import background
    graph=Graph(6,{(0,1)})
    captured=[]
    def fit(graph,model,max_order,config,rng):
        captured.append(config)
        return SimpleNamespace(rho={a:.2 for a in all_pairs(6)},pi={3:.05},posterior=posterior(graph,.2,.05),diagnostics={"status":"engineering_converged","converged":True})
    monkeypatch.setattr(background,"fit_background",fit)
    settings={"method":"estimated_degree","pi_fixed":{3:.05},"prior_degree":.7,"fit":{"outer_iterations":2},"inference":{"exact_limit":7,"samples":9}}
    prediction=api.reconstruct(graph,settings,np.random.default_rng(1))
    assert captured[0]["pi"]=={3:.05}
    assert captured[0]["prior_expected_degree"]==.7
    assert captured[0]["inference"]==settings["inference"]
    assert captured[0]["outer_iterations"]==2 and prediction.information_regime=="estimated"
    prediction=api.reconstruct(graph,{**settings,"method":"local_estimated_degree"},np.random.default_rng(1))
    assert prediction.information_regime=="estimated"


def test_fit_nonconvergence_preserved_as_separate_quality_status(tmp_path,monkeypatch):
    graph=Graph(3,{(0,1)}); truth=Hypergraph(3,{(0,1)})
    prediction=api.Prediction({(0,1)},decisions={"set":{(0,1)}},diagnostics={"status":"complete","inference_kind":"exact","background_fit":{"status":"max_iterations","converged":False}},information_regime="estimated")
    monkeypatch.setattr(experiments,"reconstruct",lambda *args:prediction)
    rows=experiments._execute(graph,truth,None,"estimated_uniform",{"max_order":3,"time_limit":2},tmp_path/"out",{}, {"method_seed":1,"instance_id":"fixture","dataset_id":"fixture"})
    assert rows[0]["status"]=="ok"
    assert rows[0]["quality_status"]=="nonconverged"


def test_oracle_gate_requires_an_observed_pure_dyad_control(tmp_path):
    rows=[]
    for condition in ("a","b"):
        for instance in map(str,range(10)):
            for method,f1 in (("oracle_uniform",.3),("oracle_heterogeneous",.6)):
                rows.append({"condition_id":condition,"instance_id":instance,"method":method,"status":"ok","decision":"marginal_0.5","n":6,"sigma_u":1.,"pure_dyad":False,"metrics":{"per_order":{"3":{"f1":f1,"ap":f1,"recall":.8,"fp":1}}}})
    directory=tmp_path/"source_run"; write_json(directory/"records.json",rows)
    write_json(directory/"source_version.json",source_version(tmp_path))
    write_json(directory/"run_manifest.json",{"config_hash":"fixture"})
    result=experiments.assess_oracle_gate(directory,tmp_path,bootstrap=20)
    assert result["status"]!="passed_smoke"
    assert result.get("pure_dyad_control_observed",False) is False


@pytest.mark.parametrize("positive_networks,expected",[(10,"passed_smoke"),(1,"inconclusive_or_no_go")])
def test_oracle_gate_uses_networks_not_algorithm_seeds(tmp_path,positive_networks,expected):
    rows=[]
    for condition,pure,count in (("a",False,positive_networks),("b",False,positive_networks),("pure",True,10)):
        for instance in map(str,range(count)):
            for method,f1,fp in (("oracle_uniform",.3,3),("oracle_heterogeneous",.6,1)):
                for method_seed in range(10):
                    rows.append({"condition_id":condition,"instance_id":instance,"method_seed":method_seed,"method":method,"status":"ok","decision":"marginal_0.5","n":6,"sigma_u":1.,"pure_dyad":pure,"quality_status":"no_warning","metrics":{"per_order":{"3":{"f1":None if pure else f1,"ap":None if pure else f1,"recall":None if pure else .8,"fp":fp}}}})
    directory=tmp_path/"source_run"; write_json(directory/"records.json",rows)
    version=source_version(tmp_path)
    write_json(directory/"source_version.json",version)
    write_json(directory/"run_manifest.json",{"config_hash":"fixture"})
    result=experiments.assess_oracle_gate(directory,tmp_path,bootstrap=20)
    assert result["status"]==expected
    assert result["source_sha256"]==version["source_sha256"]
    assert all(row["paired_networks"]==positive_networks for row in result["comparisons"] if not row["pure_dyad"])


def test_budget_timer_restores_signal_handler():
    if not hasattr(signal,"setitimer"): pytest.skip("POSIX interval timer unavailable")
    before=signal.getsignal(signal.SIGALRM)
    with pytest.raises(TimeoutError):
        with experiments.monitored_budget(.01): time.sleep(.05)
    assert signal.getsignal(signal.SIGALRM)==before
