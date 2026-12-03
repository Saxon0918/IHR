"""S2c historical-graph Oracle runner; never an independent validation claim.

Public numerical fits receive Graph/observed moments and the common public
grid only. True parameters enter the separately named Oracle weights, starts,
restricted fits and post-fit diagnostics. No covariance is fitted from EVAL.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from dataclasses import asdict
import csv
import fcntl
import gzip
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import uuid

import numpy as np
from threadpoolctl import threadpool_limits

from .data import Graph
from .io import content_hash,jsonable,sha256_file,write_json
from .pooled_moments import fit_pooled_moments
from .stage4_s1_simulation import observed_statistics
from .stage4_s2_bank import validate_public_config,public_bounds,_reject_truth
from .stage4_s2_population import population_selected_moments,MOMENT_SETS,SCALES
from .stage4_s2_solver import solve_box_minimum_distance,solve_ext3_profile,public_start_grid
from .stage4_s2_math import (fixed_weight_linear_map,solve_local_constrained_quadratic,
    exact_error_decomposition)


METHODS=("B0","B1","N1","B3","S2-ORACLE-W","RE4-I","RE4-ORACLE-W")
MOMENTS={"B0":"RE3","B1":"RE3","N1":"EXT3-C10","B3":"EXT5-C10",
    "S2-ORACLE-W":"EXT5-C10","RE4-I":"RE4","RE4-ORACLE-W":"RE4"}
ORACLE_WEIGHT_METHODS={"S2-ORACLE-W","RE4-ORACLE-W"}


class OracleInputIntegrityError(ValueError):pass


def _read(path,expected=None):
    path=Path(path)
    if expected is not None and sha256_file(path)!=expected:
        raise OracleInputIntegrityError(f"Frozen source checksum changed: {path}")
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:return json.load(stream)


def _save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{uuid.uuid4().hex}.tmp")
    with tmp.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as stream:
        stream.write(json.dumps(jsonable(value),sort_keys=True,allow_nan=False).encode())
    tmp.replace(path)


def _inside(root,name):
    result=(Path(root)/name).resolve()
    if not result.is_relative_to(Path(root).resolve()):raise OracleInputIntegrityError("Source path escapes frozen run")
    return result


def _csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=sorted({key for row in rows for key in row})
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fields,lineterminator="\n");writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(jsonable(v),sort_keys=True) if isinstance(v,(dict,list,tuple,np.ndarray)) else v for k,v in jsonable(row).items()})


def _source_plan(root,config):
    root=Path(root);registry_path=root/"reports/stage4/s1/results_manifest.json";registry=_read(registry_path)
    runs=[r for r in registry["experiments"] if r["experiment"]=="s1b_covariance" and r["status"]=="completed"]
    requested=config.get("s1_covariance_run")
    if requested is not None:runs=[r for r in runs if r["run_id"]==requested]
    if len(runs)!=1:raise OracleInputIntegrityError("One completed frozen S1b source required")
    B=_inside(root,runs[0]["run_id"]);manifest=_read(B/"run_manifest.json")
    if manifest.get("experiment")!="s1b_covariance" or manifest.get("status")!="completed":
        raise OracleInputIntegrityError("Registry must reference a completed S1b run")
    index=_read(B/"artifact_index.json",manifest["artifact_index_sha256"])
    plan=_read(B/"core_plan.json",index["core_plan.json"]);first=int(config.get("first_evaluation_graphs",30))
    if first<1:raise ValueError("Positive predeclared EVAL prefix required")
    expected={(n,t,b) for n in (100,300) for t in (0.,.5,1.5) for b in (0.,1.)}
    actual={(int(p["scenario"]["n"]),float(p["scenario"]["tau"]),float(p["scenario"]["b"])) for p in plan.values()}
    if actual!=expected or len(plan)!=12:raise OracleInputIntegrityError("All twelve original core scenarios required")
    sources=[]
    for sid,entry in sorted(plan.items()):
        s=dict(entry["scenario"]);cal=next((c for c in entry["calibration"] if c["batch"]==0),None)
        if s["id"]!=sid:raise OracleInputIntegrityError("Scenario id and source-plan key disagree")
        if cal is None:raise OracleInputIntegrityError("Main independent calibration batch missing")
        rel=cal["weights"]
        if index[rel]!=cal["weights_sha256"]:raise OracleInputIntegrityError("Calibration plan and artifact index disagree")
        saved=_read(_inside(B,rel),index[rel]);fits=saved["fits"]
        raw={}
        for moment in ("RE3","RE4","EXT3-C10","EXT5-C10"):
            found=[f for f in fits.values() if f.get("moment_set")==moment and f.get("covariance_method")=="RAW" and
                f.get("calibration_R")==500 and f.get("batch",0)==0]
            if len(found)!=1:raise OracleInputIntegrityError("Unique R500 RAW calibration matrix required")
            raw[moment]=found[0]
        S=np.asarray(raw["RE3"]["calibration_covariance"],float)
        if S.shape!=(9,9) or not np.isfinite(S).all():raise OracleInputIntegrityError("Full nine-moment RAW covariance required")
        if any(not np.array_equal(np.asarray(f["calibration_covariance"]),S) for f in raw.values()):
            raise OracleInputIntegrityError("Saved RAW sets have different parent covariances")
        cal_manifest_path=f"{cal['directory']}/series_manifest.json"
        cal_manifest=_read(_inside(B,cal_manifest_path),index[cal_manifest_path])
        if cal_manifest["role"]!="CAL" or cal_manifest["R"]<500:
            raise OracleInputIntegrityError("Oracle weights must originate from independent CAL, never EVAL")
        ev_dir=entry["evaluation"]["directory"];ev_manifest_path=f"{ev_dir}/series_manifest.json"
        ev=_read(_inside(B,ev_manifest_path),index[ev_manifest_path])
        if ev["role"]!="EVAL" or ev["R"]<first:raise OracleInputIntegrityError("Original EVAL prefix is unavailable")
        records=[]
        for rep in range(first):
            rpath=f"{ev_dir}/records/{rep:05d}.json.gz"
            if index[rpath]!=ev["files"][f"records/{rep:05d}.json.gz"]:
                raise OracleInputIntegrityError("Original record checksums disagree")
            records.append({"path":str(_inside(B,rpath)),"relative_to_S1_run":rpath,"sha256":index[rpath],"replicate":rep})
        sources.append({"scenario_id":sid,"scenario":s,"raw_covariance":S,"frozen_fits":raw,"records":records,
            "calibration_source":{"path":str(_inside(B,rel)),"relative_to_S1_run":rel,"sha256":index[rel],"role":"CAL","R":500,
                "calibration_series":cal["series"],"series_manifest_sha256":index[cal_manifest_path]},
            "evaluation_source":{"directory":str(_inside(B,ev_dir)),"relative_to_S1_run":ev_dir,"role":"EVAL","original_R":ev["R"],
                "series_manifest_sha256":index[ev_manifest_path]},
            "S1_study_source_sha256":manifest["source_sha256"],"S1_run_manifest_sha256":sha256_file(B/"run_manifest.json")})
    return sources,{"B_run":str(B),"B_run_id":runs[0]["run_id"],"registry_sha256":sha256_file(registry_path),"manifest":manifest,
        "artifact_index_sha256":manifest["artifact_index_sha256"],"plan_sha256":index["core_plan.json"]}


def _oracle_weight(S,name,rcond):
    ix=list(MOMENT_SETS[name]);scales=SCALES[ix];raw=np.asarray(S)[np.ix_(ix,ix)]
    scaled=raw/scales[:,None]/scales[None,:];symmetric=(scaled+scaled.T)/2
    eigen=np.linalg.eigvalsh(symmetric);singular=np.linalg.svd(symmetric,compute_uv=False)
    rank=int(np.sum(singular>rcond*singular[0])) if singular[0]>0 else 0
    result={"status":"ok","covariance_raw_units":raw,"covariance_scaled":scaled,"indices":ix,
        "scales":scales,"rank":rank,"eigenvalues":eigen,"rcond":rcond,"W":None,
        "covariance_estimated_from_EVAL":False,"regularization_used":False,"population_covariance_known":False}
    if not np.allclose(scaled,scaled.T,rtol=1e-12,atol=1e-14):result["status"]="covariance_not_symmetric"
    elif eigen[0]<=0:result["status"]="covariance_not_positive_definite"
    elif rank<len(ix):result["status"]="covariance_numerically_rank_deficient"
    else:
        L=np.linalg.cholesky(symmetric);inverse_L=np.linalg.solve(L,np.eye(len(ix)))
        W=inverse_L.T@inverse_L;result["W"]=(W+W.T)/2
    return result


def _failed(status,reason=None):
    return {"theta":None,"estimate":None,"legal_output":False,"objective":None,"status":status,
        "kkt":None,"candidates":[],"quadrature_audit":{},"resources":{},"reason":reason}


def _legacy(graph,config):
    # Original B0 accepts only its unchanged public settings and a fixed public
    # RNG. It never receives this runner's scenario or calibration objects.
    estimate=fit_pooled_moments(graph,config,np.random.default_rng(int(config.get("seed",0))))
    d=estimate.diagnostics;finite_b=estimate.kappa3 is not None and math.isfinite(estimate.kappa3)
    closure=estimate.alpha==-math.inf
    legal=bool(finite_b and 0<=estimate.kappa3<=min(4.,math.comb(graph.n-1,2)) and
        (closure or estimate.alpha is not None and math.isfinite(estimate.alpha) and estimate.tau is not None and math.isfinite(estimate.tau)))
    fitted={"b":estimate.kappa3,"alpha":estimate.alpha,"tau":estimate.tau,"a":estimate.expected_dyad_degree,
        "c":estimate.alpha+math.log(graph.n-1) if estimate.alpha is not None and math.isfinite(estimate.alpha) else None,
        "v":estimate.tau**2 if estimate.tau is not None else None}
    theta=np.array([fitted[k] for k in ("c","v","b")],float) if all(fitted[k] is not None for k in ("c","v","b")) else None
    return {"theta":theta,"estimate":fitted,"legal_output":legal,"objective":d.get("objective"),
        "status":d.get("status"),"kkt":d.get("joint_stationarity"),"candidates":d.get("initializations",[]),
        "quadrature_audit":{"scaled_error":d.get("quadrature_scaled_error"),"warning":d.get("quadrature_warning")},
        "resources":{"wall_seconds":d.get("wall_seconds"),"time_limit":config["time_limit"]},
        "boundary":d.get("boundary",{}),"legacy_fit":asdict(estimate),"zero_background_closure":closure,
        "historical_solver_and_tau_coordinates_unchanged":True,"oracle_initialization_used":False}


def _metric_row(method,fit,scenario,rep,graph_hash,kind="main"):
    estimate=fit.get("estimate") or {};legal=bool(fit.get("legal_output",False));theta=fit.get("theta")
    truth={"c":scenario["alpha"]+math.log(scenario["n"]-1),"v":scenario["tau"]**2,
        "tau":scenario["tau"],"alpha":scenario["alpha"],"a":scenario["a_n"],"b":scenario["b"]}
    row={"scenario_id":scenario["id"],"n":scenario["n"],"true_tau":scenario["tau"],"true_b":scenario["b"],
        "method":method,"kind":kind,"replicate":rep,"graph_hash":graph_hash,"moment_set":MOMENTS.get(method,fit.get("moment_set")),
        "fit_status":fit.get("status"),"legal_output":legal,"objective":fit.get("objective"),
        "reason":fit.get("reason"),
        "kkt_status":(fit.get("kkt") or {}).get("status"),
        "kkt_projected_gradient":(fit.get("kkt") or {}).get("projected_gradient_inf",(fit.get("kkt") or {}).get("projected_gradient_inf_norm")),
        "population_calls":(fit.get("resources") or {}).get("population_calls"),
        "wall_seconds":(fit.get("resources") or {}).get("wall_seconds"),
        "exact_b_zero":estimate.get("b")==0 if legal else None,
        "near_b_zero":estimate.get("b",math.inf)<=1e-8 if legal else None,
        "zero_background_closure":fit.get("zero_background_closure",False),
        "global_optimum_certified":False,"independent_new_graph":False}
    for key,value in truth.items():
        result=estimate.get(key)
        finite=legal and result is not None and math.isfinite(result)
        row[key+"_hat"]=float(result) if finite else None
        row[key+"_error"]=float(result-value) if finite else None
    row["theta_finite"]=theta is not None and bool(np.isfinite(theta).all())
    return row


def _linear_diagnostic(n,X,reference,theta,W,lower,upper,raw_covariance,name,rcond):
    ix=list(MOMENT_SETS[name]);scales=SCALES[ix];g=np.asarray(reference["values"])[ix]
    J=np.asarray(reference["jacobian"])[ix]/scales[:,None];epsilon=(X[ix]-g)/scales
    covariance=np.asarray(raw_covariance)[np.ix_(ix,ix)]/scales[:,None]/scales[None,:]
    linear=fixed_weight_linear_map(J,W,epsilon,covariance,rank_rtol=rcond)
    out={"linear":linear,"moment_set":name,"weight":W,"population_Q":reference["Q"],
        "S1_RAW_covariance_reference_only":True,"is_deployable_estimator":False}
    if linear["status"]!="ok":return out
    shifted=solve_local_constrained_quadratic(J,W,epsilon,lower=lower-theta,upper=upper-theta,rank_rtol=rcond)
    active_lower=np.flatnonzero(np.isclose(theta,lower,rtol=0,atol=1e-10)).tolist()
    active_upper=np.flatnonzero(np.isclose(theta,upper,rtol=0,atol=1e-10)).tolist()
    cone=solve_local_constrained_quadratic(J,W,epsilon,{"kind":"cone","active_lower":active_lower,"active_upper":active_upper},rank_rtol=rcond)
    out.update(unconstrained_estimate=theta+linear["linear_error"],translated_box=shifted,tangent_cone=cone,
        translated_box_estimate=theta+shifted["solution"] if shifted["status"]=="ok" else None,
        tangent_cone_estimate=theta+cone["solution"] if cone["status"]=="ok" else None,
        tangent_cone_and_translated_box_are_distinct=True)
    return out


def _checkpoint_result(path,payload,resumed=False):
    return {"checkpoint":str(path),"checkpoint_sha256":sha256_file(path),"fingerprint":payload["fingerprint"],
        "scenario_id":payload["scenario"]["id"],"replicate":payload["replicate"],"rows":payload["rows"],
        "diagnostic_rows":payload["diagnostic_rows"],"main_fit_attempts":payload["main_fit_attempts"],
        "extra_fit_attempts":payload["extra_fit_attempts"],"worker_wall_seconds":payload["worker_wall_seconds"],
        "resumed":resumed,"status":payload["status"]}


def _run_graph(job):
    path=Path(job["checkpoint"]);path.parent.mkdir(parents=True,exist_ok=True)
    # Workers touch only their own graph checkpoint. Global run registration
    # remains the controller's responsibility.
    with path.with_suffix(path.suffix+".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            previous=_read(path)
            if previous.get("fingerprint")!=job["fingerprint"]:
                raise OracleInputIntegrityError("Existing graph checkpoint has different source/config/input")
            return _checkpoint_result(path,previous,True)
        started=time.monotonic();s=job["scenario"];rep=job["record"]["replicate"]
        original=_read(job["record"]["path"],job["record"]["sha256"])
        if original["role"]!="EVAL" or original["replicate"]!=rep or original["scenario"]!=s:
            raise OracleInputIntegrityError("Original historical record metadata disagree")
        graph=Graph(original["graph"]["n"],original["graph"]["edges"])
        if content_hash({"n":graph.n,"edges":sorted(graph.edges)})!=original["graph_hash"]:
            raise OracleInputIntegrityError("Original graph semantic hash changed")
        X=np.asarray(observed_statistics(graph),float)
        if not np.allclose(X,np.asarray(original["observed_moments"]),rtol=0,atol=1e-12):
            raise OracleInputIntegrityError("Graph-only observed statistics differ from saved X")
        cfg=job["public_config"];lower,upper=public_bounds(graph.n,cfg)
        weights={name:_oracle_weight(job["raw_covariance"],name,cfg["rcond"]) for name in ("RE3","RE4","EXT3-C10","EXT5-C10")}
        fits={};rows=[];diagnostic_rows=[];extras={};main_attempts=0;extra_attempts=0
        def fit(method,name,oracle=False,fixed=None,true_start=False):
            nonlocal main_attempts,extra_attempts
            if time.monotonic()>=job["deadline"]-cfg["time_limit"]:
                return _failed("not_run_phase_time_budget","A full declared per-method budget no longer fits")
            if oracle and weights[name]["status"]!="ok":return _failed("oracle_weight_unavailable",weights[name]["status"])
            if method in METHODS:main_attempts+=1
            else:extra_attempts+=1
            try:
                if method=="B0":return _legacy(graph,job["legacy_config"])
                if method=="N1":return solve_ext3_profile(graph.n,X[list(MOMENT_SETS[name])],cfg,start_grid=job["start_grid"])
                return solve_box_minimum_distance(graph.n,X,name,weight=weights[name]["W"] if oracle else None,
                    starts=[theta] if true_start else None,public_config=cfg,start_grid=job["start_grid"],
                    fixed_coordinates=fixed,oracle_start=true_start)
            except Exception as exc:
                return {**_failed("numerical_exception",f"{type(exc).__name__}: {exc}"),"traceback":traceback.format_exc()}
        with threadpool_limits(limits=1):
            # The seven primary numerical fits do not receive the true start.
            for method in METHODS:
                name=MOMENTS[method];fits[method]=fit(method,name,method in ORACLE_WEIGHT_METHODS)
            diagnostics_started=time.monotonic();postfit_calls=1
            theta=np.array([s["alpha"]+math.log(graph.n-1),s["tau"]**2,s["b"]])
            reference=population_selected_moments(graph.n,theta,"ALL9",Q=128)
            linear={}
            for method,result in fits.items():
                name=MOMENTS[method];oracle=method in ORACLE_WEIGHT_METHODS;W=weights[name]["W"] if oracle else np.eye(len(MOMENT_SETS[name]))
                if W is None:diagnostic={"status":"oracle_weight_unavailable"}
                else:
                    key=name+"|"+("RAW-ORACLE" if oracle else "I")
                    if key not in linear:linear[key]=_linear_diagnostic(graph.n,X,reference,theta,W,lower,upper,job["raw_covariance"],name,cfg["rcond"])
                    diagnostic={"linear_reference":key,"exact_decomposition":{"status":"undefined_no_finite_legal_estimate"}}
                    estimated=result.get("theta")
                    if result.get("legal_output") and estimated is not None and np.isfinite(estimated).all():
                        try:
                            postfit_calls+=1
                            fitted=population_selected_moments(graph.n,estimated,name,Q=128)
                            ix=list(MOMENT_SETS[name]);scale=SCALES[ix]
                            diagnostic["exact_decomposition"]=exact_error_decomposition(theta,estimated,X[ix]/scale,
                                reference["values"][ix]/scale,fitted["values"]/scale,reference["jacobian"][ix]/scale[:,None],W,
                                rank_rtol=cfg["rcond"])
                        except Exception as exc:diagnostic["exact_decomposition"]={"status":"diagnostic_exception","reason":str(exc)}
                result["oracle_postfit_diagnostic"]=diagnostic
                row=_metric_row(method,result,s,rep,original["graph_hash"])
                row.update(N3=original["N3"],realized_triple_intensity=3*original["N3"]/graph.n,
                    b_error_vs_realized_count=row["b_hat"]-3*original["N3"]/graph.n if row["b_hat"] is not None else None)
                decomposition=diagnostic.get("exact_decomposition",{})
                row["decomposition_status"]=decomposition.get("status")
                row["decomposition_identity_error"]=decomposition.get("identity_max_error")
                if decomposition.get("decomposition_defined"):
                    for j,key in enumerate(("linear","curvature","fit")):row[key+"_squared"]=float(decomposition["squared_terms"][j,2])
                    for j,key in enumerate(decomposition["cross_term_names"]):row[key+"_cross"]=float(decomposition["cross_terms"][j,2])
                rows.append(row)
            postfit_resources={"wall_seconds":time.monotonic()-diagnostics_started,"population_calls":postfit_calls,
                "population_call_cap":1+len(METHODS),"Q":128,"separate_from_main_fit_search_budgets":True,
                "included_in_total_worker_and_phase_wall_time":True}
            strong_positive=s["tau"]==1.5 and s["b"]==1
            if strong_positive and rep<job["oracle_start_graphs"]:
                method="S2-ORACLE-START";extras[method]=fit(method,"EXT5-C10",True,true_start=True)
                diagnostic_rows.append(_metric_row(method,extras[method],s,rep,original["graph_hash"],"true_start_oracle"))
            if strong_positive and rep<job["restricted_graphs"]:
                for name in ("RE3","EXT5-C10"):
                    for oracle in (False,True):
                        method=f"RESTRICTED-{name}-{'ORACLE-W' if oracle else 'I'}"
                        extras[method]=fit(method,name,oracle,fixed={"c":theta[0],"v":theta[1]})
                        diagnostic_rows.append(_metric_row(method,extras[method],s,rep,original["graph_hash"],"true_background_restricted_oracle"))
            frozen_linear={}
            for name,f in job["frozen_fits"].items():
                w=f.get("weights")
                if w is None:frozen_linear[name]={"status":"frozen_weight_unavailable"};continue
                w=np.asarray(w);frozen_linear[name]={"status":"ok","b_estimate":float(s["b"]+w@(X-reference["values"])),
                    "weight_hash":f.get("weight_hash"),"current_target_response":float(w@reference["jacobian"][:,2]),
                    "source":"saved S1 R500 RAW contrast; S2 Q128 numerical population anchor",
                    "is_deployable_estimator":False}
        payload={"schema_version":1,"status":"complete","fingerprint":job["fingerprint"],
            "source_sha256":job["source_sha256"],"config_hash":job["config_hash"],"scenario":s,"replicate":rep,
            "original_record":original,"original_record_path":job["record"]["path"],"original_record_sha256":job["record"]["sha256"],
            "original_record_relative_to_S1_run":job["record"]["relative_to_S1_run"],
            "calibration_source":job["calibration_source"],"evaluation_source":job["evaluation_source"],
            "public_grid_hash":job["public_grid_hash"],"observed_moments_recomputed_from_G":X,
            "fits":fits,"extra_oracle_fits":extras,"linear_diagnostics":linear,"S1_frozen_linear_diagnostics":frozen_linear,
            "population_true_reference":reference,"oracle_weights":weights,"rows":rows,"diagnostic_rows":diagnostic_rows,
            "main_fit_attempts":main_attempts,"extra_fit_attempts":extra_attempts,"worker_wall_seconds":time.monotonic()-started,
            "postfit_diagnostics_resources":postfit_resources,
            "no_new_graphs":True,"covariance_from_EVAL":False,"primary_fits_received_true_initialization":False}
        _save(path,payload)
        return _checkpoint_result(path,payload)


def _not_run_rows(job,reason,status="not_run"):
    return [_metric_row(m,_failed(status,reason),job["scenario"],job["record"]["replicate"],None) for m in METHODS]


def _run_jobs(jobs,workers,deadline):
    completed=[];not_run=[];remaining=list(jobs)
    if workers==1:
        for job in remaining:
            if time.monotonic()>=deadline:not_run.append(job)
            else:completed.append(_run_graph(job))
        return completed,not_run
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        active={}
        while remaining or active:
            while remaining and len(active)<workers and time.monotonic()<deadline:
                job=remaining.pop(0);active[pool.submit(_run_graph,job)]=job
            if not active:
                not_run.extend(remaining);break
            done,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
            for future in done:
                job=active.pop(future)
                try:completed.append(future.result())
                except OracleInputIntegrityError:raise
                except Exception as exc:
                    failure={"status":"worker_failed","reason":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc(),
                        "rows":_not_run_rows(job,"worker_failed",status="worker_failed"),"diagnostic_rows":[],"main_fit_attempts":0,"extra_fit_attempts":0,
                        "worker_wall_seconds":0.,"scenario_id":job["scenario"]["id"],"replicate":job["record"]["replicate"]}
                    write_json(Path(job["checkpoint"]).with_suffix(".failure.json"),failure);completed.append(failure)
            if done and len(completed)%10==0:print(f"S2c: {len(completed)}/{len(jobs)} historical graph checkpoints closed",flush=True)
    return completed,not_run


def _interval(values,confidence=.95):
    values=np.asarray(values,float);valid=values[np.isfinite(values)]
    return {"low":float(np.quantile(valid,(1-confidence)/2)) if len(valid) else None,
        "high":float(np.quantile(valid,(1+confidence)/2)) if len(valid) else None,
        "confidence":confidence,"defined":len(valid),"undefined":len(values)-len(valid)}


def _risk(rows,scenario,first,indices,lower,upper):
    risks={};loss={};summaries=[]
    maximum=max(scenario["b"]-lower[2],upper[2]-scenario["b"])
    for method in METHODS:
        selected=sorted([r for r in rows if r["method"]==method],key=lambda r:r["replicate"])
        if len(selected)!=first:raise OracleInputIntegrityError("Every planned graph must appear once per method")
        error=np.array([r["b_error"] if r.get("b_error") is not None and r["legal_output"] else np.nan for r in selected])
        valid=np.isfinite(error);absolute=np.abs(error);squared=error*error
        lo=np.where(valid,absolute,0.);hi=np.where(valid,absolute,maximum)
        mlo=np.where(valid,squared,0.);mhi=np.where(valid,squared,maximum*maximum)
        loss[method]=(lo,hi,mlo,mhi)
        result={"scenario":scenario,"method":method,"planned":first,"defined":int(valid.sum()),"failed_or_not_run":int((~valid).sum()),
            "mae":float(absolute.mean()) if valid.all() else None,"mse":float(squared.mean()) if valid.all() else None,
            "mae_on_defined_subset":float(absolute[valid].mean()) if valid.any() else None,
            "mse_on_defined_subset":float(squared[valid].mean()) if valid.any() else None,
            "bias_on_defined_subset":float(error[valid].mean()) if valid.any() else None,
            "mae_lower":float(lo.mean()),"mae_upper":float(hi.mean()),"mse_lower":float(mlo.mean()),"mse_upper":float(mhi.mean()),
            "public_b_range":[float(lower[2]),float(upper[2])],"missing_loss_upper":maximum,
            "status_counts":dict(Counter(r["fit_status"] for r in selected)),
            "kkt_status_counts":dict(Counter(str(r.get("kkt_status")) for r in selected)),
            "all_statuses_in_planned_denominator":True}
        parameter_metrics={}
        for parameter in ("c","v","tau","alpha","a","b"):
            values=np.asarray([r[parameter+"_error"] for r in selected if r.get(parameter+"_error") is not None],float)
            parameter_metrics[parameter]={"defined":len(values),"undefined":first-len(values),
                "bias":float(values.mean()) if len(values) else None,
                "mae":float(np.abs(values).mean()) if len(values) else None,
                "rmse":float(np.sqrt(np.mean(values*values))) if len(values) else None,
                "mae_mcse":float(np.std(np.abs(values),ddof=1)/math.sqrt(len(values))) if len(values)>1 else None,
                "defined_subset_only":len(values)!=first}
        result["parameter_metrics"]=parameter_metrics
        if valid.all():result["rmse"]=math.sqrt(result["mse"])
        risks[method]=result;summaries.append(result)
    comparisons=[]
    for method in METHODS:
        if method=="B1":continue
        lo,hi,mlo,mhi=loss[method];blo,bhi,bmlo,bmhi=loss["B1"]
        lower_difference=lo-bhi;upper_difference=hi-blo
        boot_lower=lower_difference[indices].mean(1);boot_upper=upper_difference[indices].mean(1)
        ratio_upper=float(hi.mean()/blo.mean()) if blo.mean()>0 else None
        ratio_lower=float(lo.mean()/bhi.mean()) if bhi.mean()>0 else None
        complete=risks[method]["defined"]==first and risks["B1"]["defined"]==first
        bootstrap_new_lower=lo[indices].mean(1);bootstrap_base_upper=bhi[indices].mean(1)
        bootstrap_new_upper=hi[indices].mean(1);bootstrap_base_lower=blo[indices].mean(1)
        ratios_lower=np.divide(bootstrap_new_lower,bootstrap_base_upper,out=np.full(len(indices),np.nan),where=bootstrap_base_upper>0)
        ratios_upper=np.divide(bootstrap_new_upper,bootstrap_base_lower,out=np.full(len(indices),np.nan),where=bootstrap_base_lower>0)
        rlo,rhi=_interval(ratios_lower),_interval(ratios_upper)
        rci={"low":rlo["low"],"high":rhi["high"],"confidence":.95,
            "defined_lower":rlo["defined"],"undefined_lower":rlo["undefined"],
            "defined_upper":rhi["defined"],"undefined_upper":rhi["undefined"],
            "lower_uses_best_new_and_worst_baseline_loss":True,
            "upper_uses_worst_new_and_best_baseline_loss":True}
        dci={"low":_interval(boot_lower)["low"],"high":_interval(boot_upper)["high"],"confidence":.95}
        mse_ci={"low":_interval((mlo-bmhi)[indices].mean(1))["low"],"high":_interval((mhi-bmlo)[indices].mean(1))["high"],"confidence":.95}
        comparisons.append({"scenario":scenario,"method":method,"baseline":"B1","planned_graph_pairs":first,
            "both_complete":complete,"mae_difference":float(lower_difference.mean()) if complete else None,
            "mae_difference_lower":float(lower_difference.mean()),"mae_difference_upper":float(upper_difference.mean()),
            "mae_ratio":ratio_upper if complete else None,"mae_ratio_lower":ratio_lower,"mae_ratio_upper":ratio_upper,
            "mae_difference_interval":dci,"mae_ratio_interval":rci,
            "mse_difference_lower":float((mlo-bmhi).mean()),"mse_difference_upper":float((mhi-bmlo).mean()),
            "mse_difference_interval":mse_ci,"missing_outputs_use_public_range_loss_sensitivity":not complete,
            "shared_whole_graph_resamples":True,"is_independent_new_validation":False})
    return summaries,comparisons


def _prepare_grid(directory,n,public,source_hash):
    path=Path(directory)/"public_start_grids"/f"n{n}.json.gz"
    if path.exists():
        saved=_read(path)
        if (saved.get("source_sha256")!=source_hash or content_hash(saved["public_config"])!=content_hash(public) or
                content_hash(saved["grid"])!=saved["cost"]["hash"]):
            raise OracleInputIntegrityError("Saved public start grid has different source/config/content")
        return saved["grid"],saved["cost"]
    clock=time.monotonic();grid=public_start_grid(n,public)
    cost={"wall_seconds":time.monotonic()-clock,"points":len(grid),"hash":content_hash(grid),
        "public_parameters_only":True,"simulation_graphs":0,"construction_cost_charged_once":True}
    _save(path,{"grid":grid,"cost":cost,"public_config":public,"source_sha256":source_hash})
    return grid,cost


def run_oracle(root,directory,config,version):
    """Run frozen S2c fits on prespecified original S1 EVAL prefixes only."""
    started=time.monotonic();directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    workers=int(config.get("workers",4));seconds=float(config.get("phase_wall_budget_seconds",14400.))
    if workers not in (1,2,3,4) or int(config.get("native_threads",1))!=1 or not math.isfinite(seconds) or seconds<=0:
        raise ValueError("S2c requires one to four workers, native_threads=1 and positive phase budget")
    deadline=started+seconds;public=validate_public_config(config.get("public_solver_config"))
    if public["include_zero_background"]:raise ValueError("New common solver uses the finite public box; B0 closure is separate")
    legacy={"mode":"MOM-RE3","time_limit":30.,**dict(config.get("legacy_re3_config",{}))}
    _reject_truth(legacy)
    if legacy.get("mode")!="MOM-RE3" or legacy.get("pilot_compatibility",False):raise ValueError("B0 must be unchanged original MOM-RE3")
    legacy["time_limit"]=30.
    sources,provenance=_source_plan(root,config);first=int(config.get("first_evaluation_graphs",30));config_hash=content_hash(config)
    grids={};grid_cost={}
    with threadpool_limits(limits=1):
        for n in (100,300):
            grids[n],grid_cost[str(n)]=_prepare_grid(directory,n,public,version["source_sha256"])
    jobs=[]
    for source in sources:
        s=source["scenario"];n=s["n"]
        for record in source["records"]:
            fingerprint=content_hash({"source_sha256":version["source_sha256"],"config_hash":config_hash,
                "record_sha256":record["sha256"],"calibration_sha256":source["calibration_source"]["sha256"],
                "grid_hash":grid_cost[str(n)]["hash"],"S1_manifest_sha256":source["S1_run_manifest_sha256"]})
            jobs.append({**{k:v for k,v in source.items() if k!="records"},"record":record,
                "checkpoint":str(directory/"graphs"/s["id"]/f"{record['replicate']:05d}.json.gz"),
                "fingerprint":fingerprint,"source_sha256":version["source_sha256"],"config_hash":config_hash,
                "public_config":public,"legacy_config":legacy,"start_grid":grids[n],"public_grid_hash":grid_cost[str(n)]["hash"],
                "deadline":deadline,"oracle_start_graphs":int(config.get("oracle_start_graphs",5)),
                "restricted_graphs":int(config.get("restricted_graphs",10))})
    p1=[j for j in jobs if j["scenario"]["tau"]==1.5 or j["scenario"]["tau"]==0 and j["scenario"]["b"]==1]
    p2=[j for j in jobs if not(j["scenario"]["tau"]==1.5 or j["scenario"]["tau"]==0 and j["scenario"]["b"]==1)]
    p1.sort(key=lambda j:(j["scenario"]["n"],j["scenario"]["tau"],j["scenario"]["b"],j["record"]["replicate"]))
    p2.sort(key=lambda j:(j["scenario"]["n"],j["scenario"]["tau"],j["scenario"]["b"],j["record"]["replicate"]))
    completed,not_run=_run_jobs(p1,workers,deadline)
    average=sum(r["worker_wall_seconds"] for r in completed)/len(completed) if completed else math.inf
    projected=average*len(p2)/workers;remaining=deadline-time.monotonic()
    admission=bool(not not_run and projected<=remaining)
    write_json(directory/"P2_resource_admission.json",{"admitted":admission,"P1_graphs_closed":len(completed),
        "P2_planned_graphs":len(p2),"mean_graph_worker_seconds":average,"workers":workers,"projected_P2_wall_seconds":projected,
        "remaining_phase_seconds":remaining,"performance_or_risk_used":False})
    if admission:
        more,omitted=_run_jobs(p2,workers,deadline);completed.extend(more);not_run.extend(omitted)
    else:not_run.extend(p2)
    rows=[row for item in completed for row in item["rows"]]
    diagnostic_rows=[row for item in completed for row in item["diagnostic_rows"]]
    for job in not_run:rows.extend(_not_run_rows(job,"P2 resource admission or phase deadline"))
    summaries=[];comparisons=[];bootstrap={}
    draws=int(config.get("bootstrap_draws",2000))
    if draws<2:raise ValueError("At least two fixed paired bootstrap draws required")
    for source in sources:
        s=source["scenario"];scene_rows=[r for r in rows if r["scenario_id"]==s["id"]]
        seed=int(content_hash({"master":config.get("seed",20261203061),"role":"S2c-paired-bootstrap","scenario":s["id"]})[:16],16)
        rng=np.random.default_rng(seed);indices=rng.integers(first,size=(draws,first));lo,hi=public_bounds(s["n"],public)
        risks,pairs=_risk(scene_rows,s,first,indices,lo,hi);summaries.extend(risks);comparisons.extend(pairs)
        bootstrap[s["id"]]={"seed":seed,"draws":draws,"indices":indices,"indices_hash":content_hash(indices),
            "all_methods_share_graph_resamples":True,"whole_graphs_are_units":True,"weights_or_fits_recomputed":False}
    primary=[r for r in comparisons if r["scenario"]["tau"]==1.5 and r["scenario"]["b"]==1 and r["method"]=="S2-ORACLE-W"]
    support=[r for r in primary if r["mae_ratio_upper"] is not None and r["mae_ratio_upper"]<=.9 and
        r["mae_difference_interval"]["high"] is not None and r["mae_difference_interval"]["high"]<0]
    alarms=[r for r in comparisons if r["method"]=="S2-ORACLE-W" and r["mae_ratio_upper"] is not None and r["mae_ratio_upper"]>1.10]
    primary_alarms=[r for r in alarms if r in primary]
    both_no_gain=all(r["mae_difference_upper"]>=0 for r in primary)
    fully_executed=not not_run and all(r["status"]=="complete" for r in completed) and not any(str(r["fit_status"]).startswith("not_run") for r in rows)
    summary={"status":"completed" if fully_executed else "partial_resource_or_worker_failure","scenarios":12,
        "planned_graphs":len(jobs),"historical_graphs_checkpointed":sum(r["status"]=="complete" for r in completed),
        "new_independent_graphs":0,"is_independent_performance_validation":False,"source_scope":"reused original S1 EVAL prefixes",
        "main_fits_planned":len(jobs)*len(METHODS),"main_fits_attempted":sum(r["main_fit_attempts"] for r in completed),
        "extra_oracle_fits_attempted":sum(r["extra_fit_attempts"] for r in completed),"planned_rows":len(rows),
        "not_run_graphs":len(not_run),"fit_status_counts":dict(Counter(r["fit_status"] for r in rows)),
        "legal_output_counts":dict(Counter(r["method"] for r in rows if r["legal_output"])),
        "primary_mae_comparisons":primary,"primary_supported_scenes":len(support),"both_primary_scenes_no_improvement":both_no_gain,
        "oracle_weight_alarm_scenes":alarms,"Gate_C_statistical_screen_passed":bool(fully_executed and support and not primary_alarms and not both_no_gain),
        "S2d_automatically_authorized":False,"Gate_C_is_exploratory_not_independent_confirmation":True,
        "MSE_is_auxiliary":True,"main_bootstrap_confidence":.95,"bootstrap_draws":draws,
        "all_planned_statuses_enter_loss_denominators":True,"public_range_missing_loss_sensitivity":True,
        "public_grid_cost":grid_cost,"wall_seconds":time.monotonic()-started,"workers":workers,"native_threads":1,
        "covariance_estimated_from_EVAL":False,"primary_fits_received_true_initialization":False,
        "checkpoints_resumed":sum(bool(r.get("resumed")) for r in completed),"source_provenance":provenance}
    _csv(directory/"oracle_fit_rows.csv",rows);_csv(directory/"oracle_extra_diagnostic_rows.csv",diagnostic_rows)
    _csv(directory/"oracle_risk_summary.csv",summaries);_csv(directory/"oracle_paired_risk.csv",comparisons)
    _save(directory/"oracle_risk_summary.json.gz",summaries);_save(directory/"oracle_paired_bootstrap.json.gz",bootstrap)
    write_json(directory/"oracle_checkpoint_index.json",[{k:v for k,v in r.items() if k not in ("rows","diagnostic_rows")} for r in completed])
    write_json(directory/"oracle_summary.json",summary)
    return summary
