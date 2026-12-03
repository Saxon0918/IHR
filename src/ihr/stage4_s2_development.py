"""Conditionally admitted S2d graph-only development with immutable calibration.

All native fits receive only G/public settings/a frozen public bank. Generation
labels and S1 reference covariances are connected afterwards in EVAL diagnostics.
DEV is never EVAL2, and this controller cannot start S2e.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import copy
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

from .data import Graph, Hypergraph, project
from .io import content_hash,sha256_file,write_json
from .random_effects_generator import calibrate_population_intercept
from .stage4_s1_simulation import simulate_iid,observed_statistics
from .stage4_s2_bank import (FrozenBank,CalibrationNode,validate_public_config,public_bounds,
    legal_bank_grid,build_calibration_node,prepare_working_covariance,graph_only_hash,
    read_direct_calibration_outcome)
from .stage4_s2_estimators import fit_ext3,fit_ext5,fit_common
from .stage4_s2_population import MOMENT_SETS,SCALES,population_selected_moments
from .stage4_s2_solver import public_start_grid,solve_box_minimum_distance
from .stage4_s2_math import (fixed_weight_linear_map,covariance_mismatch_diagnostic,
    solve_local_constrained_quadratic,exact_error_decomposition)
from .stage4_s2_oracle import (_read as _source_read,_save,_csv,_legacy,_metric_row,_source_plan,
    _oracle_weight,_prepare_grid,_interval)


MAIN_METHODS=("B0","B1","N1","N2","B3")
B2_METHODS=("B2-RE4-I","B2-RE4-PILOT-W")
_WORKER={}


class DevelopmentIntegrityError(ValueError):pass


def _read(path,expected=None):
    try:return _source_read(path,expected)
    except Exception as exc:
        raise DevelopmentIntegrityError(f"Required closed/checkpoint artifact is unreadable or changed: {path}: {exc}") from exc


def development_plan():
    """480 core +120 extra, fixed before data; smoke is a reused prefix."""
    scenes=[]
    for n,t,b in [(n,t,b) for n in (100,300) for t in (0.,.5,1.5) for b in (0.,1.)]+[(n,1.5,b) for n in (100,300) for b in (.1,.5,2.)]:
        kind="core" if b in (0.,1.) else "extra"
        alpha=calibrate_population_intercept(n,5.,t,256)
        s={"n":n,"tau":t,"b":b,"alpha":alpha,"a_n":5.,
            "id":content_hash({"namespace":"S2-DEV","n":n,"a_n":5.,"tau":t,"b":b})[:16],
            "lambda3":n*b/3}
        scenes.append({"scenario":s,"kind":kind,"R":40 if kind=="core" else 20,"smoke_prefix_R":5})
    return scenes


def development_seed(master,scenario,replicate):
    return int(content_hash({"master":int(master),"role":"S2-DEV",
        "generation_parameters":scenario,"replicate":int(replicate)})[:16],16)


def graph_fit_seed(master,graph_hash,method,version):
    """Deliberately no scenario ID, target b, H hash, N3 or generation seed."""
    return int(content_hash({"master":int(master),"role":"S2-public-graph-fit",
        "graph_hash":graph_hash,"method":method,"version":version})[:16],16)


def _admission(root,version):
    path=Path(root)/"reports/stage4/s2/results_manifest.json"
    if not path.exists():return {"eligible":False,"reason":"S2a-c closed registry unavailable","sources":{}}
    registry=_read(path);sources={};issues=[];candidate_gates={};paused=[]
    for phase,name in (("s2a_validation","summary.json"),("s2b_geometry","geometry_summary.json"),("s2c_oracle","oracle_summary.json")):
        found=[r for r in registry["experiments"] if r["experiment"]==phase and r["source_sha256"]==version["source_sha256"] and r["status"]=="completed"]
        if len(found)!=1:issues.append(f"one completed same-source {phase} required");continue
        directory=(Path(root)/found[0]["run_id"]).resolve()
        if not directory.is_relative_to(Path(root).resolve()):raise DevelopmentIntegrityError("Predecessor run path escapes study root")
        manifest=_read(directory/"run_manifest.json")
        if manifest["source_sha256"]!=version["source_sha256"]:raise DevelopmentIntegrityError("Predecessor source mismatch")
        if manifest.get("run_id",found[0]["run_id"])!=found[0]["run_id"]:raise DevelopmentIntegrityError("Predecessor registry/run identity differs")
        if found[0].get("artifact_index_sha256",manifest["artifact_index_sha256"])!=manifest["artifact_index_sha256"]:
            raise DevelopmentIntegrityError("Predecessor registry/index hashes differ")
        index=_read(directory/"artifact_index.json",manifest["artifact_index_sha256"])
        if name not in index:raise DevelopmentIntegrityError("Predecessor gate summary missing from closed index")
        summary=_read(directory/name,index[name]);sources[phase]={"run_id":found[0]["run_id"],"summary_sha256":index[name]}
        if phase=="s2a_validation" and not summary.get("gate_A_mathematical_harness_passed",False):issues.append("Gate A not passed")
        if phase=="s2b_geometry":
            candidate_gates=summary.get("per_candidate",{})
            if candidate_gates.get("EXT5-C10",{}).get("status")!="supported":issues.append("EXT5 Gate B needs review")
            if candidate_gates.get("EXT3-C10",{}).get("status")!="supported":paused.append("N1")
        if phase=="s2c_oracle" and not summary.get("Gate_C_statistical_screen_passed",False):issues.append("Gate C not passed")
    expert_path=Path(root)/"reports/stage4/s2/development_admission.json";expert=None
    if not expert_path.exists():issues.append("controller expert review of closed C is pending")
    else:
        expert=_read(expert_path);c=sources.get("s2c_oracle",{})
        if expert.get("source_sha256")!=version["source_sha256"] or expert.get("approved_for_S2d") is not True:
            issues.append("expert review does not authorize this source")
        if not isinstance(expert.get("reason"),str) or not expert["reason"].strip():issues.append("expert review must state its evidence-based reason")
        if expert.get("reviewed_oracle_summary_sha256")!=c.get("summary_sha256") or expert.get("reviewed_oracle_run_id")!=c.get("run_id"):
            issues.append("expert review is not bound to the exact closed C evidence")
    return {"eligible":not issues,"reason":"; ".join(issues) if issues else "closed A-C gates passed",
        "sources":sources,"candidate_geometry_gates":candidate_gates,"paused_candidates":paused,
        "expert_review":expert,"expert_review_sha256":sha256_file(expert_path) if expert_path.exists() else None,
        "S2e_authorization":False}


def _failed(status,reason=None):
    return {"status":status,"reason":reason,"theta":None,"estimate":None,"legal_output":False,
        "native_legal_output":False,"fallback":None,"objective":None,"kkt":None,
        "quadrature_audit":{},"resources":{},"moment_set":None}


def _make_record(s,seed,source_hash):
    graph,truth,meta=simulate_iid(s["n"],s["alpha"],s["tau"],s["b"],seed)
    g={"n":graph.n,"edges":sorted(graph.edges)};h={"n":truth.n,"hyperedges":sorted(truth.edges)}
    return {"scenario":s,"graph":g,"truth":h,"graph_hash":content_hash(g),"truth_hash":content_hash(h),
        "generation":meta,"observed_moments":observed_statistics(graph),"N3":meta["N3"],
        "seed":seed,"role":"DEV","seed_role":"S2-DEV","source_sha256":source_hash,
        "intercept_fixed_before_latent_effects":True}


def _verify_record(record,s,seed,source_hash):
    if record["scenario"]!=s or record["seed"]!=seed or record["source_sha256"]!=source_hash or record["role"]!="DEV":
        raise DevelopmentIntegrityError("DEV record identity changed")
    meta=record["generation"]
    if any(meta.get(k)!=v for k,v in (("n",s["n"]),("alpha",s["alpha"]),("tau",s["tau"]),("b",s["b"]),("seed",seed))):
        raise DevelopmentIntegrityError("DEV generation metadata disagree with its fixed parameters")
    if meta.get("intercept_calibrated_after_effects",False):raise DevelopmentIntegrityError("GEN-IID alpha was adjusted per graph")
    graph=Graph(record["graph"]["n"],record["graph"]["edges"])
    truth=Hypergraph(record["truth"]["n"],record["truth"]["hyperedges"])
    if graph.n!=s["n"] or truth.n!=s["n"] or project(truth)[0]!=graph:
        raise DevelopmentIntegrityError("DEV G/H projection differs")
    if content_hash(record["graph"])!=record["graph_hash"] or content_hash(record["truth"])!=record["truth_hash"]:
        raise DevelopmentIntegrityError("DEV semantic G/H hash changed")
    if sum(len(e)==3 for e in truth.edges)!=record["N3"]:
        raise DevelopmentIntegrityError("DEV N3 differs from saved H")
    X=np.asarray(observed_statistics(graph),float)
    if not np.array_equal(X,np.asarray(record["observed_moments"],float)):
        raise DevelopmentIntegrityError("DEV graph-only X differs from saved matrix")
    return graph,X


def _state(job):
    key=(job["bank_manifest_sha256"],content_hash(job["public_config"]),job["source_sha256"])
    if _WORKER.get("key")!=key:
        started=time.monotonic();directory=Path(job["bank_directory"])
        if sha256_file(directory/"bank_manifest.json.gz")!=job["bank_manifest_sha256"]:
            raise DevelopmentIntegrityError("Frozen public bank manifest changed")
        try:bank=FrozenBank.load(directory)
        except Exception as exc:raise DevelopmentIntegrityError(f"Frozen bank evidence changed: {exc}") from exc
        if bank.bank_hash!=job["bank_hash"]:raise DevelopmentIntegrityError("Frozen public bank changed")
        grids={}
        for n in (100,300):
            rows=public_start_grid(n,job["public_config"]);grids[str(n)]=content_hash(rows)
            if grids[str(n)]!=job["public_grid_hashes"][str(n)]:raise DevelopmentIntegrityError("Worker public grid differs")
        _WORKER.clear();_WORKER.update(key=key,bank=bank,public_grid_hashes=grids,
            startup={"pid":os.getpid(),"wall_seconds":time.monotonic()-started,
                "public_grid_hashes":grids,"frozen_bank_loaded_once_per_worker":True})
    return _WORKER


def _row(method,fit,s,rep,record):
    row=_metric_row(method,fit,s,rep,None if record is None else record["graph_hash"])
    row.update(role="DEV",independent_new_graph=record is not None,
        native_legal_output=bool(fit.get("native_legal_output",fit.get("legal_output",False) and not fit.get("fallback"))),
        fallback=fit.get("fallback"),quadrature_audit_complete=(fit.get("quadrature_audit") or {}).get("complete"),
        pipeline_wall_seconds=fit.get("pipeline_wall_seconds"),
        pipeline_wall_cap_exceeded=bool(fit.get("pipeline_wall_cap_exceeded",False)),
        pipeline_stage_wall_cap_exceeded=bool(fit.get("pipeline_stage_wall_cap_exceeded",False)),
        N3=None if record is None else record["N3"],
        B3_reuses_actual_N2_pilot=method=="B3")
    if method=="N2":row["population_calls"]=fit.get("total_population_calls",row.get("population_calls"))
    if record is not None:
        row["realized_triple_intensity"]=3*record["N3"]/s["n"]
        row["b_error_vs_realized_intensity"]=row["b_hat"]-row["realized_triple_intensity"] if row.get("b_hat") is not None else None
    return row


def _adaptive_diagnostic(graph,X,s,n2,cfg,reference):
    """Post-fit only: exact pointwise adaptive proxy and reference diagnostics."""
    pilot=n2.get("pipeline_stages",{}).get("pilot",{});cal=n2.get("calibration") or {}
    if not pilot.get("legal_output") or cal.get("weight_scaled") is None:
        return {"status":"undefined_no_legal_pilot_or_weight","postfit_only":True}
    ix=list(MOMENT_SETS["EXT5-C10"]);scale=SCALES[ix];W=np.asarray(cal["weight_scaled"],float)
    theta=np.array([s["alpha"]+math.log(graph.n-1),s["tau"]**2,s["b"]]);p=np.asarray(pilot["theta"],float)
    truth=population_selected_moments(graph.n,theta,"ALL9",Q=cfg["quadrature_audit_order"])
    at_pilot=population_selected_moments(graph.n,p,"EXT5-C10",Q=cfg["quadrature_audit_order"])
    Jp=at_pilot["jacobian"]/scale[:,None];J=truth["jacobian"][ix]/scale[:,None]
    linear=fixed_weight_linear_map(Jp,W,rank_rtol=cfg["rcond"])
    if linear["status"]!="ok":return {"status":"undefined_pilot_rank","postfit_only":True,"linear":linear}
    w=linear["A"][2];epsilon=(X[ix]-truth["values"][ix])/scale
    R=(truth["values"][ix]-at_pilot["values"])/scale-Jp@(theta-p)
    noise=float(w@epsilon);curvature=float(w@R)
    proxy=float(p[2]+w@((X[ix]-at_pilot["values"])/scale))
    lower,upper=public_bounds(graph.n,cfg)
    local=fixed_weight_linear_map(J,W,epsilon,rank_rtol=cfg["rcond"])
    qp=solve_local_constrained_quadratic(J,W,epsilon,lower=lower-theta,upper=upper-theta,rank_rtol=cfg["rcond"])
    result={"status":"ok","postfit_only":True,"pilot_theta":p,"true_theta_for_diagnostic_only":theta,
        "adaptive_weight":w,"epsilon":epsilon,"taylor_remainder":R,"w_epsilon":noise,"w_R":curvature,
        "proxy_b":proxy,"proxy_error":proxy-s["b"],"proxy_identity_error":abs(proxy-s["b"]-noise-curvature),
        "noise_squared":noise*noise,"curvature_squared":curvature*curvature,"noise_curvature_cross":2*noise*curvature,
        "weights_depend_on_same_graph":True,"independent_SIM_does_not_remove_dependence":True,
        "unconstrained_true_J_local":local,"translated_box_QP":qp,
        "boundary_or_rank_switch_Taylor_global_validity_claim":False}
    if reference is not None:
        Sigma=np.asarray(reference["raw_covariance"])[np.ix_(ix,ix)]/scale[:,None]/scale[None,:]
        result["working_covariance_mismatch_at_fixed_true_J"]=covariance_mismatch_diagnostic(J,
            cal["working_covariance_scaled"],Sigma,rank_rtol=cfg["rcond"])
        result["reference_source"]={"role":"historical_S1_CAL_R500_Oracle_only",
            "source":reference["calibration_source"],"is_true_population_covariance":False,
            "not_input_to_actual_graph_only_estimator":True}
    final=n2.get("theta")
    if n2.get("legal_output") and final is not None:
        fitted=population_selected_moments(graph.n,final,"EXT5-C10",Q=cfg["quadrature_audit_order"])
        result["exact_nonlinear_error_decomposition"]=exact_error_decomposition(theta,final,X[ix]/scale,
            truth["values"][ix]/scale,fitted["values"]/scale,J,W,rank_rtol=cfg["rcond"])
    return result


def _checkpoint_result(path,payload,resumed=False):
    return {"checkpoint":str(path),"checkpoint_sha256":sha256_file(path),"fingerprint":payload["fingerprint"],
        "scenario_id":payload["scenario"]["id"],"replicate":payload["replicate"],"status":payload["status"],
        "rows":payload["rows"],"mechanism_rows":payload["mechanism_rows"],"diagnostic":payload["diagnostic"],
        "native_fit_attempts":payload["native_fit_attempts"],"mechanism_fit_attempts":payload["mechanism_fit_attempts"],
        "logical_direct_CAL_rows_on_closed_fit":int((payload.get("fits",{}).get("N2",{}).get("calibration") or {}).get("direct_graphs",0)),
        "worker_wall_seconds":payload["worker_wall_seconds"],"worker_startup":payload["worker_startup"],"resumed":resumed}


def _run_dev_graph(job):
    with threadpool_limits(limits=1):return _run_dev_graph_inner(job)


def _run_dev_graph_inner(job):
    path=Path(job["checkpoint"]);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(path.suffix+".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest=path.with_suffix(path.suffix+".manifest.json")
        failure_path=path.with_suffix(".failure.json")
        if failure_path.exists():
            previous=_read(failure_path)
            if previous.get("fingerprint")!=job["fingerprint"]:raise DevelopmentIntegrityError("Failed DEV checkpoint identity changed")
            return {**previous,"resumed":True,"checkpoint":str(failure_path),"checkpoint_sha256":sha256_file(failure_path)}
        if path.exists():
            if not manifest.exists():raise DevelopmentIntegrityError("Orphan fit checkpoint preserved for review")
            meta=_read(manifest);payload=_read(path,meta["sha256"])
            if payload["fingerprint"]!=job["fingerprint"]:raise DevelopmentIntegrityError("DEV fit checkpoint identity changed")
            return _checkpoint_result(path,payload,True)
        if manifest.exists():raise DevelopmentIntegrityError("Missing fit evidence with an existing checksum; restore rather than refit")
        started=time.monotonic();state=_state(job);cfg=job["public_config"];s=job["scenario"];rep=job["replicate"]
        record_path=Path(job["record_path"]);record_manifest=record_path.with_suffix(record_path.suffix+".manifest.json")
        if record_path.exists():
            if not record_manifest.exists():raise DevelopmentIntegrityError("Orphan graph checkpoint preserved for review")
            meta=_read(record_manifest);record=_read(record_path,meta["sha256"])
        else:
            if record_manifest.exists():raise DevelopmentIntegrityError("Missing DEV graph evidence with an existing checksum")
            record=_make_record(s,job["generation_seed"],job["source_sha256"])
            record["replicate"]=rep
            _save(record_path,record);write_json(record_manifest,{"sha256":sha256_file(record_path),"generation_seed":job["generation_seed"]})
        if record.get("replicate")!=rep:raise DevelopmentIntegrityError("DEV replicate differs from its checkpoint")
        graph,X=_verify_record(record,s,job["generation_seed"],job["source_sha256"])
        gh=graph_only_hash(graph);fits={};attempts=0;mechanism_attempts=0;mechanism={};fit_seeds={}
        def call(method,function):
            nonlocal attempts,mechanism_attempts
            if time.monotonic()+cfg["time_limit"]>job["deadline"]:
                return _failed("not_run_phase_budget","A complete predeclared method quota no longer fits")
            seed=graph_fit_seed(cfg["seed"],gh,method,job["source_sha256"])
            fit_seeds[method]=seed
            if method in MAIN_METHODS:attempts+=1
            else:mechanism_attempts+=1
            try:return function(np.random.default_rng(seed),seed)
            except Exception as exc:return {**_failed("numerical_exception",f"{type(exc).__name__}: {exc}"),"traceback":traceback.format_exc()}
        with threadpool_limits(limits=1):
            fits["B0"]=call("B0",lambda rng,seed:_legacy(graph,{"mode":"MOM-RE3","time_limit":30.,"seed":seed}))
            fits["B1"]=call("B1",lambda rng,seed:fit_common(graph,cfg,rng,moment_set="RE3"))
            fits["N1"]=call("N1",lambda rng,seed:fit_ext3(graph,cfg,rng))
            if "N1" in job.get("paused_candidates",()):
                fits["N1"].update(candidate_paused=True,candidate_use="paused_candidate_mechanism",
                    information_regime="graph_only paused-candidate mechanism")
            fits["N2"]=call("N2",lambda rng,seed:fit_ext5(graph,cfg,state["bank"],rng,evidence_dir=job["direct_directory"]))
            pilot=fits["N2"].get("pipeline_stages",{}).get("pilot")
            fits["B3"]={**copy.deepcopy(pilot if pilot is not None else _failed("not_run_no_actual_N2_pilot")),
                "method":"B3-actual-N2-pilot","reused_actual_N2_pilot":True,"independent_fit_attempts":0}
            if job["B2_planned"]:
                mechanism["B2-RE4-I"]=call("B2-RE4-I",lambda rng,seed:fit_common(graph,cfg,rng,moment_set="RE4"))
                cal=fits["N2"].get("calibration") or {};raw=cal.get("raw_covariance")
                if raw is None:mechanism["B2-RE4-PILOT-W"]=_failed("not_run_no_actual_pilot_covariance")
                else:
                    prepared=prepare_working_covariance(raw,MOMENT_SETS["RE4"],cfg)
                    mechanism["B2-RE4-PILOT-W"]=call("B2-RE4-PILOT-W",lambda rng,seed:solve_box_minimum_distance(
                        graph.n,X,"RE4",prepared["weight_scaled"],public_config=cfg,
                        starts=[mechanism["B2-RE4-I"]["theta"]] if mechanism["B2-RE4-I"].get("legal_output") else None))
                    mechanism["B2-RE4-PILOT-W"].update(weight_anchor="actual graph-only EXT5 pilot",
                        covariance_method=prepared["covariance_method"],target_truth_used_for_weight=False)
            diagnostic={"status":"not_planned","postfit_only":True}
            if job["limited_diagnostic_planned"]:
                if time.monotonic()+2.>job["deadline"]:diagnostic={"status":"planned_not_run_phase_budget","postfit_only":True}
                else:
                    try:diagnostic=_adaptive_diagnostic(graph,X,s,fits["N2"],cfg,job.get("oracle_reference"))
                    except Exception as exc:diagnostic={"status":"diagnostic_exception","reason":str(exc),"traceback":traceback.format_exc(),"postfit_only":True}
                ref=job.get("oracle_reference")
                if ref is None:mechanism["DEV-ORACLE-W"]=_failed("planned_not_run_reference_unavailable")
                else:
                    W=_oracle_weight(ref["raw_covariance"],"EXT5-C10",cfg["rcond"])
                    if W["status"]!="ok":mechanism["DEV-ORACLE-W"]=_failed("planned_not_run_Oracle_weight_unavailable",W["status"])
                    else:
                        mechanism["DEV-ORACLE-W"]=call("DEV-ORACLE-W",lambda rng,seed:solve_box_minimum_distance(graph.n,X,"EXT5-C10",W["W"],public_config=cfg))
                        mechanism["DEV-ORACLE-W"].update(information_regime="ORACLE diagnostic only",
                            real_parameter_initialization_used=False,true_theta_calibration_used_for_weight=True)
        rows=[_row(method,fits[method],s,rep,record) for method in MAIN_METHODS]
        for row in rows:
            row["candidate_paused"]=row["method"] in job.get("paused_candidates",())
            row["candidate_use"]="paused_candidate_mechanism" if row["candidate_paused"] else "candidate" if row["method"] in ("N1","N2") else "comparator"
        mechanism_rows=[_row(method,fit,s,rep,record) for method,fit in mechanism.items()]
        payload={"status":"complete","fingerprint":job["fingerprint"],"source_sha256":job["source_sha256"],
            "config_hash":job["config_hash"],"scenario":s,"replicate":rep,"graph_record_path":str(record_path),
            "graph_record_sha256":sha256_file(record_path),"graph_hash":gh,"truth_hash":record["truth_hash"],
            "N3":record["N3"],"observed_moments":X,"bank_hash":state["bank"].bank_hash,
            "public_config_hash":content_hash(cfg),"fits":fits,"mechanism_fits":mechanism,"diagnostic":diagnostic,
            "admission_hash":job.get("admission_hash"),"paused_candidates":list(job.get("paused_candidates",())),
            "rows":rows,"mechanism_rows":mechanism_rows,"native_fit_attempts":attempts,
            "fit_seeds":fit_seeds,
            "mechanism_fit_attempts":mechanism_attempts,"worker_startup":state["startup"],
            "worker_wall_seconds":time.monotonic()-started,"B3_was_not_refitted":True,
            "main_fits_received_target_truth":False,"main_fit_seed_inputs":"public master,G hash,method,source version"}
        _save(path,payload);write_json(manifest,{"sha256":sha256_file(path),"fingerprint":job["fingerprint"]})
        return _checkpoint_result(path,payload)


def _not_run(job,reason):
    fits={m:_failed("not_run",reason) for m in MAIN_METHODS}
    result={"status":"not_run","scenario_id":job["scenario"]["id"],"replicate":job["replicate"],
        "rows":[_row(m,f,job["scenario"],job["replicate"],None) for m,f in fits.items()],
        "mechanism_rows":[_row(m,_failed("not_run",reason),job["scenario"],job["replicate"],None) for m in
            ((*B2_METHODS,) if job["B2_planned"] else ()) + (("DEV-ORACLE-W",) if job["limited_diagnostic_planned"] else ())],
        "diagnostic":{"status":"planned_not_run" if job["limited_diagnostic_planned"] else "not_planned"},
        "native_fit_attempts":0,"mechanism_fit_attempts":0,"worker_wall_seconds":0.,"worker_startup":{},"resumed":False}
    for row in result["rows"]:
        row["candidate_paused"]=row["method"] in job.get("paused_candidates",())
        row["candidate_use"]="paused_candidate_mechanism" if row["candidate_paused"] else "candidate" if row["method"] in ("N1","N2") else "comparator"
    return result


def _worker_failure(job,exc):
    path=Path(job["checkpoint"]).with_suffix(".failure.json")
    if path.exists():
        result=_read(path)
        if result.get("fingerprint")!=job["fingerprint"]:raise DevelopmentIntegrityError("Worker failure fingerprint changed")
        return {**result,"resumed":True}
    result={**_not_run(job,f"worker_failed: {type(exc).__name__}: {exc}"),"status":"worker_failed",
        "fingerprint":job["fingerprint"],"source_sha256":job["source_sha256"],"traceback":traceback.format_exc()}
    write_json(path,result)
    return {**result,"checkpoint":str(path),"checkpoint_sha256":sha256_file(path)}


def _closed_or_orphan_fit(job):
    path=Path(job["checkpoint"])
    return path.exists() or path.with_suffix(".failure.json").exists() or path.with_suffix(path.suffix+".manifest.json").exists()


def _run_jobs(jobs,workers,deadline,on_progress):
    results=[];remaining=list(jobs)
    if workers==1:
        for job in remaining:
            if not _closed_or_orphan_fit(job) and time.monotonic()+job["resource_admission_seconds"]>deadline:results.append(_not_run(job,"phase_resource_budget"))
            else:
                try:results.append(_run_dev_graph(job))
                except DevelopmentIntegrityError:raise
                except Exception as exc:results.append(_worker_failure(job,exc))
            on_progress()
        return results
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        active={}
        while remaining or active:
            while remaining and len(active)<workers:
                job=remaining.pop(0)
                if not _closed_or_orphan_fit(job) and time.monotonic()+job["resource_admission_seconds"]>deadline:
                    results.append(_not_run(job,"phase_resource_budget"));continue
                active[pool.submit(_run_dev_graph,job)]=job
            if not active:break
            done,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
            for future in done:
                job=active.pop(future)
                try:results.append(future.result())
                except DevelopmentIntegrityError:raise
                except Exception as exc:
                    results.append(_worker_failure(job,exc))
            if done:on_progress()
            if done and len(results)%10==0:print(f"S2d: {len(results)}/{len(jobs)} graph checkpoints closed",flush=True)
    return results


def gate_D_decision(rows,planned=600,paused_candidates=()):
    methods={};issues=[]
    for method in ("N1","N2"):
        selected=[r for r in rows if r["method"]==method]
        if len(selected)!=planned:raise DevelopmentIntegrityError("Gate D requires all planned rows, including failures")
        native=sum(bool(r["native_legal_output"]) for r in selected);legal=sum(bool(r["legal_output"]) for r in selected)
        severe=[r for r in selected if r.get("kkt_status")!="ok" or r.get("quadrature_audit_complete") is not True
            or r.get("pipeline_wall_cap_exceeded",False) or r.get("pipeline_stage_wall_cap_exceeded",False)]
        scenes={}
        for sid in sorted({r["scenario_id"] for r in selected}):
            z=[r for r in selected if r["scenario_id"]==sid]
            scenes[sid]={"planned":len(z),"native_legal_fraction":sum(bool(r["native_legal_output"]) for r in z)/len(z),
                "severe_quality_fraction":sum(r in severe for r in z)/len(z)}
        good=native/planned>=.95 and len(severe)/planned<=.05 and all(z["native_legal_fraction"]>=.90 and z["severe_quality_fraction"]<=.10 for z in scenes.values())
        methods[method]={"planned":planned,"native_legal":native,"pipeline_legal":legal,"native_legal_fraction":native/planned,
            "fallback_or_no_native":planned-native,"severe_quality_count":len(severe),"per_scene":scenes,"supported":good,
            "candidate_paused_by_geometry":method in paused_candidates,"eligible_for_promotion":method not in paused_candidates}
        if not good and method not in paused_candidates:issues.append(f"{method}: native coverage or quality needs review")
    return {"gate_D":"supported" if not issues else "needs_review","methods":methods,"reasons":issues,
        "native_legal_required":.95,"scene_native_legal_required":.90,"severe_quality_max_fraction":.05,
        "scene_severe_quality_max_fraction":.10,"risk_improvement_is_not_selected_here":True,
        "paused_candidates":list(paused_candidates),"N1_may_replace_primary_N2":False,
        "S2e_authorized":False,"S2e_requires_separate_human_authorization":True}


def _risks(rows,scenes,draws,seed,cfg):
    risks=[];comparisons=[];bootstrap={}
    for entry in scenes:
        s=entry["scenario"];R=entry["R"];lo,hi=public_bounds(s["n"],cfg);maximum=max(s["b"]-lo[2],hi[2]-s["b"])
        boot_seed=int(content_hash({"seed":seed,"role":"S2-DEV-risk-bootstrap","scenario":s["id"]})[:16],16)
        rng=np.random.default_rng(boot_seed);indices=rng.integers(R,size=(draws,R));loss={}
        for method in MAIN_METHODS:
            selected=sorted([r for r in rows if r["scenario_id"]==s["id"] and r["method"]==method],key=lambda x:x["replicate"])
            if len(selected)!=R:raise DevelopmentIntegrityError("Missing/duplicate planned DEV method rows")
            error=np.array([r["b_error"] if r.get("b_error") is not None and r["legal_output"] else np.nan for r in selected]);valid=np.isfinite(error)
            absolute=abs(error);squared=error**2;lower=np.where(valid,absolute,0.);upper=np.where(valid,absolute,maximum)
            lower2=np.where(valid,squared,0.);upper2=np.where(valid,squared,maximum**2);loss[method]=(lower,upper,lower2,upper2)
            metrics={}
            for key in ("b","c","v","tau","alpha","a"):
                x=np.array([r[key+"_error"] for r in selected if r.get(key+"_error") is not None],float)
                metrics[key]={"defined":len(x),"undefined":R-len(x),"bias":float(x.mean()) if len(x) else None,
                    "mae":float(abs(x).mean()) if len(x) else None,"rmse":float(np.sqrt(np.mean(x*x))) if len(x) else None}
            bhat=np.array([r["b_hat"] for r in selected if r.get("b_hat") is not None and r["legal_output"]],float)
            positive=int(np.sum(bhat>.1));near=int(np.sum(bhat<=1e-8));missing=R-len(bhat)
            b_distribution={"defined":len(bhat),"undefined":missing,
                "median_on_defined_subset":float(np.median(bhat)) if len(bhat) else None,
                "p90_on_defined_subset":float(np.quantile(bhat,.9)) if len(bhat) else None,
                "exact_zero_count":int(np.sum(bhat==0)),"near_zero_count":near,
                "negative_count":int(np.sum(bhat<0)),"P_b_gt_0_1_lower":positive/R,
                "P_b_gt_0_1_upper":(positive+missing)/R,"P_near_zero_lower":near/R,
                "P_near_zero_upper":(near+missing)/R,"is_significance_or_detection_test":False}
            risks.append({"scenario":s,"method":method,"planned":R,"defined":int(valid.sum()),"failed":int((~valid).sum()),
                "candidate_paused":any(r.get("candidate_paused",False) for r in selected),
                "mae":float(absolute.mean()) if valid.all() else None,"mse":float(squared.mean()) if valid.all() else None,
                "mae_lower":float(lower.mean()),"mae_upper":float(upper.mean()),"mse_lower":float(lower2.mean()),"mse_upper":float(upper2.mean()),
                "metrics_on_defined_subset":metrics,"fallback_count":sum(bool(r.get("fallback")) for r in selected),
                "b_distribution":b_distribution,
                "observed_N3_zero_graphs":sum(r.get("N3")==0 for r in selected),
                "unobserved_N3_graphs":sum(r.get("N3") is None for r in selected),
                "status_counts":dict(Counter(r["fit_status"] for r in selected)),"all_planned_graphs_in_denominator":True})
        for method in MAIN_METHODS:
            if method=="B1":continue
            l,u,l2,u2=loss[method];bl,bu,bl2,bu2=loss["B1"]
            dlow=l-bu;dhigh=u-bl
            base_lo=bl[indices].mean(1);base_hi=bu[indices].mean(1)
            ratio_lo=np.divide(l[indices].mean(1),base_hi,out=np.full(draws,np.nan),where=base_hi>0)
            ratio_hi=np.divide(u[indices].mean(1),base_lo,out=np.full(draws,np.nan),where=base_lo>0)
            ratio_lower_interval=_interval(ratio_lo);ratio_upper_interval=_interval(ratio_hi)
            comparisons.append({"scenario":s,"method":method,"baseline":"B1","planned":R,
                "candidate_paused":any(r.get("candidate_paused",False) for r in rows if r["method"]==method),
                "mae_difference_lower":float(dlow.mean()),"mae_difference_upper":float(dhigh.mean()),
                "mae_difference_interval":{"low":_interval(dlow[indices].mean(1))["low"],"high":_interval(dhigh[indices].mean(1))["high"],"confidence":.95},
                "mae_ratio_lower":float(l.mean()/bu.mean()) if bu.mean()>0 else None,
                "mae_ratio_upper":float(u.mean()/bl.mean()) if bl.mean()>0 else None,
                "mae_ratio_interval":{"low":ratio_lower_interval["low"],"high":ratio_upper_interval["high"],
                    "confidence":.95,"defined_lower":ratio_lower_interval["defined"],"undefined_lower":ratio_lower_interval["undefined"],
                    "defined_upper":ratio_upper_interval["defined"],"undefined_upper":ratio_upper_interval["undefined"]},
                "mse_difference_lower":float((l2-bu2).mean()),"mse_difference_upper":float((u2-bl2).mean()),
                "mse_difference_interval":{"low":_interval((l2-bu2)[indices].mean(1))["low"],
                    "high":_interval((u2-bl2)[indices].mean(1))["high"],"confidence":.95},
                "DEV_exploratory_only":True,"missing_loss_sensitivity_included":True,"fixed_pipeline_whole_graph_pairs":True})
        bootstrap[s["id"]]={"seed":boot_seed,"indices":indices,"indices_hash":content_hash(indices),"shared_across_methods":True,"fits_refitted":False}
    return risks,comparisons,bootstrap


def _adaptive_summary(results):
    rows=[]
    for sid in sorted({r["scenario_id"] for r in results if r["diagnostic"].get("status")!="not_planned"}):
        planned=[r for r in results if r["scenario_id"]==sid and r["diagnostic"].get("status")!="not_planned"]
        selected=[r["diagnostic"] for r in planned if r["diagnostic"].get("status")=="ok"]
        if not selected:
            rows.append({"scenario_id":sid,"planned":len(planned),"defined":0,"undefined":len(planned),
                "mean_w_epsilon":None,"mean_w_R":None,"status":"no_defined_diagnostic"});continue
        W=np.array([d["adaptive_weight"] for d in selected]);E=np.array([d["epsilon"] for d in selected]);N=len(selected)
        noise=np.array([d["w_epsilon"] for d in selected]);curvature=np.array([d["w_R"] for d in selected])
        covariance_term=float(np.mean(np.sum((W-W.mean(0))*(E-E.mean(0)),axis=1)))
        finite_mean_term=float(W.mean(0)@E.mean(0))
        summary={"scenario_id":sid,"planned":len(planned),"defined":N,"undefined":len(planned)-N,
            "mean_w_epsilon":float(noise.mean()),"mean_w_R":float(curvature.mean()),
            "w_epsilon_mcse":float(noise.std(ddof=1)/math.sqrt(N)) if N>1 else None,
            "w_R_mcse":float(curvature.std(ddof=1)/math.sqrt(N)) if N>1 else None,
            "mean_noise_squared":float(np.mean(noise**2)),"mean_curvature_squared":float(np.mean(curvature**2)),
            "mean_noise_curvature_cross":float(np.mean(2*noise*curvature)),
            "empirical_weight_epsilon_covariance_sum_divisor_N":covariance_term,
            "finite_sample_mean_weight_dot_mean_epsilon":finite_mean_term,
            "sample_covariance_identity_error":abs(float(noise.mean())-covariance_term-finite_mean_term),
            "not_independent_of_target_graph":True,"not_a_formal_bias_significance_test":True}
        decompositions=[d["exact_nonlinear_error_decomposition"] for d in selected if d.get("exact_nonlinear_error_decomposition",{}).get("decomposition_defined")]
        summary["nonlinear_decomposition_defined"]=len(decompositions)
        if decompositions:
            terms=np.array([np.r_[np.asarray(d["squared_terms"])[:,2],np.asarray(d["cross_terms"])[:,2]] for d in decompositions])
            mse=float(np.mean([d["delta"][2]**2 for d in decompositions]));means=terms.mean(0)
            summary.update(six_b_squared_error_mean_terms=dict(zip(("linear_squared","curvature_squared","fit_squared",
                "linear_curvature_cross","linear_fit_cross","curvature_fit_cross"),map(float,means))),
                b_mse_on_decomposition_subset=mse,six_term_sum_minus_subset_mse=float(sum(means)-mse))
        rows.append(summary)
    return rows


def _audit_direct_archives(directory,cfg):
    """Include interrupted simulations in seed accounting; never retry them."""
    directory=Path(directory);outcomes=[];completed=set();attempted=set();planned=set();graphs=set();nodes=[]
    expected_node_paths=set();per_graph={}
    for path in directory.glob('*/calibration_outcome.json.gz'):
        try:outcome=read_direct_calibration_outcome(path)
        except Exception as exc:raise DevelopmentIntegrityError("Direct calibration outcome changed: "+str(path)) from exc
        identity=outcome['identity'];gh=identity['conditioning_graph_hash'];graphs.add(gh)
        if identity['version']!=cfg['bank_version'] or identity['master_seed']!=cfg['master_seed'] or identity['R_planned']!=64 or identity['time_limit']!=.1*cfg['time_limit']:
            raise DevelopmentIntegrityError("Direct calibration has an undeclared version/seed/R/time budget")
        outcomes.append(outcome);completed.update(outcome['completed_seeds']);attempted.update(outcome['attempted_seeds'])
        planned.update(identity['seeds_planned']);per_graph.setdefault(gh,set()).update(identity['seeds_planned'])
        if outcome['status']=='complete':
            nodes.append(CalibrationNode.from_dict(outcome['node']))
            expected_node_paths.add(path.parent/'calibration_node.json.gz')
    if set(directory.glob('*/calibration_node.json.gz'))!=expected_node_paths:
        raise DevelopmentIntegrityError("Direct node archive lacks a matching complete budget outcome")
    if any(len(seeds)>64 for seeds in per_graph.values()):raise DevelopmentIntegrityError("Per-G direct calibration seed cap exceeded")
    return {'outcomes':outcomes,'nodes':nodes,'completed_seeds':completed,'attempted_seeds':attempted,
        'planned_seeds':planned,'conditioning_graph_hashes':graphs}


def _build_bank(directory,cfg,version,deadline,on_progress):
    directory=Path(directory);identity={"source_sha256":version["source_sha256"],"public_config_hash":content_hash(cfg)}
    identity_path=directory/"bank_build_identity.json"
    if identity_path.exists() and _read(identity_path)!=identity:raise DevelopmentIntegrityError("Bank build belongs to a different source/config")
    if not identity_path.exists():write_json(identity_path,identity)
    frozen_path=directory/"frozen"/"bank_manifest.json.gz";freeze_path=directory/"bank_freeze.json"
    if frozen_path.exists() or freeze_path.exists():
        if not frozen_path.exists() or not freeze_path.exists():raise DevelopmentIntegrityError("Orphan frozen bank metadata preserved for review")
        bank=FrozenBank.load(directory/"frozen");meta=_read(freeze_path)
        if meta.get("bank_hash")!=bank.bank_hash or meta.get("manifest_sha256")!=sha256_file(frozen_path) or any(meta.get(k)!=v for k,v in identity.items()):
            raise DevelopmentIntegrityError("Frozen bank build evidence differs")
        return bank,{**meta,"resumed_frozen_bank":True}
    nodes=[];invalid=[];started=time.monotonic();planned=[]
    for n in (100,300):
        grid=legal_bank_grid(n,cfg);invalid.extend(grid["invalid_nodes"]);planned.extend(grid["nodes"])
    for p in planned:
        if time.monotonic()+1.>deadline:
            return None,{"complete":False,"planned_nodes":len(planned),"closed_nodes":len(nodes),"invalid_nodes":invalid,
                "reason":"phase_resource_budget_before_bank_freeze","new_DEV_graphs":0}
        nodes.append(build_calibration_node(p,cfg,output=directory/"node_cache"));on_progress()
    bank=FrozenBank(tuple(nodes),{n:legal_bank_grid(n,cfg)["axes"] for n in (100,300)},cfg["bank_version"])
    saved=bank.save(directory/"frozen")
    result={**saved,"complete":True,"planned_nodes":len(planned),"closed_nodes":len(nodes),"invalid_nodes":invalid,
        "public_SIM_CAL_graphs":sum(n.R for n in nodes),"wall_seconds":time.monotonic()-started,
        "built_before_any_DEV_graph":True,"no_true_scenario_covariance_used":True,
        "node_cache_and_frozen_copies_are_same_units_not_new_graphs":True}
    write_json(directory/"bank_freeze.json",{**identity,**result});return bank,result


def run_development(root,directory,config,version):
    """Conditionally execute the predeclared600 DEV graphs; never EVAL2."""
    root=Path(root);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/"development.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with threadpool_limits(limits=1):return _run_development(root,directory,config,version)


def _run_development(root,directory,config,version):
    started=time.monotonic();source=version["source_sha256"];cfg=validate_public_config(config.get("public_solver_config"))
    if cfg["include_zero_background"]:raise ValueError("S2d native solvers use the finite common box")
    workers=int(config.get("workers",4));seconds=float(config.get("phase_wall_budget_seconds",14400.));seed=int(config.get("seed",20261203082));draws=int(config.get("bootstrap_draws",2000))
    if workers not in (1,2,3,4) or int(config.get("native_threads",1))!=1 or not math.isfinite(seconds) or seconds<=0 or draws<2:
        raise ValueError("S2d requires1--4workers, native_threads1, positive phase budget and bootstrap>=2")
    if cfg["calibration_R"]!=64 or cfg["direct_calibration_R"]!=64 or cfg["direct_max_graphs_per_target"]!=64:
        raise ValueError("This first S2d freezes shared/per-target R64 and a per-target64 graph cap")
    identity={"source_sha256":source,"config_hash":content_hash(config)};identity_path=directory/"development_identity.json"
    if identity_path.exists() and _read(identity_path)!=identity:raise DevelopmentIntegrityError("DEV directory identity changed")
    if not identity_path.exists():write_json(identity_path,identity)
    admission=_admission(root,version);write_json(directory/"development_admission.json",admission)
    if not admission["eligible"]:
        result={"status":"pending_prerequisites","planned_DEV_graphs":600,"generated_DEV_graphs":0,"reason":admission["reason"],"S2e_authorized":False}
        write_json(directory/"development_summary.json",result);return result
    paused=tuple(admission.get("paused_candidates",()))
    previous=_read(directory/"development_budget_state.json") if (directory/"development_budget_state.json").exists() else {}
    elapsed=float(previous.get("elapsed_seconds",0.));close_reserve=min(30.,.01*seconds)
    deadline=started+max(0.,seconds-elapsed-close_reserve)
    def progress():write_json(directory/"development_budget_state.json",{**identity,"elapsed_seconds":elapsed+time.monotonic()-started,"phase_budget_seconds":seconds})
    scenes=development_plan();write_json(directory/"development_plan.json",{"scenarios":scenes,"planned_new_IID_DEV_graphs":600,
        "master_seed":seed,"generation_role":"S2-DEV","inference_seed_uses_G_only":True,"smoke_is_reused_prefix":True})
    bank,bank_meta=_build_bank(directory/"bank",cfg,version,deadline,progress)
    if bank is None:
        result={"status":"partial_bank_resource_budget","planned_DEV_graphs":600,"generated_DEV_graphs":0,"bank":bank_meta,"gate_D":"needs_review","S2e_authorized":False}
        write_json(directory/"development_summary.json",result);return result
    grid_hashes={};grid_costs={}
    for n in (100,300):
        _,cost=_prepare_grid(directory,n,cfg,source);grid_hashes[str(n)]=cost["hash"];grid_costs[str(n)]=cost
    references={};reference_status="available"
    try:
        old,_=_source_plan(root,{"first_evaluation_graphs":1})
        references={(s["scenario"]["n"],s["scenario"]["tau"],s["scenario"]["b"]):s for s in old}
    except Exception as exc:reference_status=f"planned_Oracle_reference_unavailable: {type(exc).__name__}: {exc}"
    jobs=[]
    for entry in scenes:
        s=entry["scenario"]
        for rep in range(entry["R"]):
            b2=entry["kind"]=="core" and s["b"]==1 and rep<20
            diagnostic=s["tau"]==1.5 and s["b"]==1 and rep<10
            generation_seed=development_seed(seed,s,rep)
            fingerprint=content_hash({**identity,"scenario":s,"replicate":rep,"generation_seed":generation_seed,
                "admission_hash":content_hash(admission),
                "bank_hash":bank.bank_hash,"public_grid_hash":grid_hashes[str(s["n"])],
                "Oracle_reference_sha256":references.get((s["n"],s["tau"],s["b"]),{}).get("calibration_source",{}).get("sha256") if diagnostic else None})
            jobs.append({"scenario":s,"replicate":rep,"generation_seed":generation_seed,
                "source_sha256":source,"config_hash":identity["config_hash"],"public_config":cfg,
                "bank_directory":bank_meta["directory"],"bank_manifest_sha256":bank_meta["manifest_sha256"],
                "bank_hash":bank.bank_hash,"public_grid_hashes":grid_hashes,"fingerprint":fingerprint,
                "record_path":str(directory/"records"/s["id"]/f"{rep:05d}.json.gz"),
                "checkpoint":str(directory/"fits"/s["id"]/f"{rep:05d}.json.gz"),
                "direct_directory":str(directory/"direct_calibration"),"deadline":deadline,
                "B2_planned":b2,"limited_diagnostic_planned":diagnostic,
                "paused_candidates":paused,"admission_hash":content_hash(admission),
                "oracle_reference":references.get((s["n"],s["tau"],s["b"])) if diagnostic else None,
                "resource_admission_seconds":cfg["time_limit"]*(4+2*int(b2)+int(diagnostic))})
    jobs.sort(key=lambda j:(j["replicate"]>=5,not(j["scenario"]["tau"]==1.5),j["scenario"]["n"],j["scenario"]["tau"],j["scenario"]["b"],j["replicate"]))
    results=_run_jobs(jobs,workers,deadline,progress);progress()
    rows=[r for result in results for r in result["rows"]];mechanism=[r for result in results for r in result["mechanism_rows"]]
    if len(rows)!=3000:raise DevelopmentIntegrityError("Every planned DEV graph needs all five method rows")
    risks,pairs,bootstrap=_risks(rows,scenes,draws,seed,cfg);gate=gate_D_decision(rows,paused_candidates=paused)
    adaptive=_adaptive_summary(results)
    # Recheck the complete frozen bank at close; loaded worker copies do not
    # excuse a later mutation of calibration evidence on disk.
    if FrozenBank.load(bank_meta["directory"]).bank_hash!=bank.bank_hash:raise DevelopmentIntegrityError("Bank changed during DEV")
    direct_audit=_audit_direct_archives(directory/"direct_calibration",cfg)
    direct_nodes=direct_audit['nodes'];direct_unique_seeds=direct_audit['completed_seeds']
    dev_seeds=set();dev_graphs=set();job_index={(j["scenario"]["id"],j["replicate"]):j for j in jobs};generated=0
    for path in (directory/"records").glob('*/*.json.gz'):
        manifest=_read(path.with_suffix(path.suffix+".manifest.json"));record=_read(path,manifest["sha256"])
        key=(record["scenario"]["id"],record["replicate"])
        if key not in job_index:raise DevelopmentIntegrityError("Unplanned DEV original found")
        j=job_index[key];_verify_record(record,j["scenario"],j["generation_seed"],source)
        if record["seed"] in dev_seeds:raise DevelopmentIntegrityError("DEV generation seed reused")
        dev_seeds.add(record["seed"]);dev_graphs.add(record["graph_hash"]);generated+=1
    bank_seeds={seed for node in bank.nodes for seed in node.seeds}
    if dev_seeds & (bank_seeds|direct_audit['planned_seeds']):raise DevelopmentIntegrityError("DEV and calibration seed namespaces collided")
    if not direct_audit['conditioning_graph_hashes']<=dev_graphs:raise DevelopmentIntegrityError("Direct calibration has no matching public DEV graph")
    diagnostic_status=Counter(r["diagnostic"].get("status") for r in results if r["diagnostic"].get("status")!="not_planned")
    native_attempts=sum(r["native_fit_attempts"] for r in results);mechanism_attempts=sum(r["mechanism_fit_attempts"] for r in results)
    closed=sum(r["status"]=="complete" for r in results);not_run=600-closed
    pending=[{"diagnostic":"D2 independent actual-pilot directR64 contrast","planned_graphs":20,"run_graphs":0,"status":"planned_not_run","reason":"not implemented in this first conditional development runner"},
        {"diagnostic":"D6 second weight refresh","planned_graphs":20,"run_graphs":0,"status":"planned_not_run","reason":"not implemented; primary remains one frozen-weight refit"},
        {"diagnostic":"D7 R32/R64/R128 and bank spacing sensitivity","planned_graphs":20,"run_graphs":0,"status":"planned_not_run","reason":"not implemented; no post-result R or node selection"}]
    complete=not_run==0 and generated==600
    result={"status":"completed" if complete else "partial_resource_or_worker_failure","source_sha256":source,
        "planned_DEV_graphs":600,"generated_DEV_graphs":generated,"graph_checkpoints_closed":closed,"not_run_or_failed_graphs":not_run,
        "planned_main_outputs":3000,"main_output_rows":len(rows),"native_fit_attempts":native_attempts,
        "B3_actual_pilots_reused_without_refit":sum(r["method"]=="B3" and r["fit_status"]!="not_run" for r in rows),
        "B2_planned_outputs":240,"mechanism_output_rows_including_Oracle":len(mechanism),"mechanism_fit_attempts":mechanism_attempts,
        "bank":bank_meta,"main_direct_CAL_graph_cap":38400,"archived_unique_direct_CAL_seeds":len(direct_unique_seeds),
        "archived_unique_direct_CAL_attempted_seeds":len(direct_audit['attempted_seeds']),
        "archived_unique_direct_CAL_planned_seeds":len(direct_audit['planned_seeds']),
        "direct_calibration_outcome_counts":dict(Counter(o['status'] for o in direct_audit['outcomes'])),
        "logical_direct_CAL_rows_on_closed_fits":sum(r.get("logical_direct_CAL_rows_on_closed_fit",0) for r in results),
        "CAL_DEV_seed_intersections":0,"completed_DEV_unique_seeds":len(dev_seeds),
        "calibration_counts_refer_to_completed_archived_seed_units":True,
        "actual_direct_calibration_nodes":len(direct_nodes),"shared_bank_mutated_by_DEV":False,
        "limited_diagnostic_status_counts":dict(diagnostic_status),"limited_diagnostics_planned_graphs":20,
        "planned_not_run_diagnostics":pending,"S1_Oracle_reference_status":reference_status,
        "fit_status_counts":dict(Counter(r["fit_status"] for r in rows)),"public_grid_cost":grid_costs,
        "worker_startup_costs":list({r["worker_startup"]["pid"]:r["worker_startup"] for r in results if r["worker_startup"]}.values()),
        "wall_seconds":elapsed+time.monotonic()-started,"workers":workers,"native_threads":1,
        "DEV_results_are_not_independent_internal_validation":True,"true_N3_zero_graphs_never_filtered":True,
        "paused_candidates_from_geometry":list(paused),"candidate_geometry_gates":admission.get("candidate_geometry_gates"),
        "expert_review_sha256":admission.get("expert_review_sha256"),
        "graph_only_fit_seed_uses_true_scenario":False,"all_failure_rows_in_planned_denominator":True,
        "declared_N2_stage_budget":{"pilot_wall_fraction":.4,"fixed_refit_wall_fraction":.5,
            "observation_and_calibration_wall_fraction":.1,"pipeline_wall_seconds":cfg["time_limit"],
            "pilot_population_calls":max(3,int(.4*cfg["max_population_calls"])),
            "fixed_refit_population_calls":cfg["max_population_calls"]-max(3,int(.4*cfg["max_population_calls"])),
            "cache_savings_do_not_increase_refit_quota":True},
        "gate_D_decision":gate,"gate_D":gate["gate_D"] if complete else "needs_review",
        "S2e_authorized":False,"S2e_automatically_run":False,"next_step":"review DEV, freeze candidates/config/bank, then separately authorize EVAL2"}
    _csv(directory/"development_fit_rows.csv",rows);_csv(directory/"development_mechanism_rows.csv",mechanism)
    _save(directory/"development_risk_summary.json.gz",risks);_save(directory/"development_paired_risk.json.gz",pairs)
    _save(directory/"development_bootstrap.json.gz",bootstrap);write_json(directory/"adaptive_weight_summary.json",adaptive)
    write_json(directory/"development_checkpoint_index.json",[{k:v for k,v in r.items() if k not in ("rows","mechanism_rows","diagnostic")} for r in results])
    write_json(directory/"development_summary.json",result);return result
