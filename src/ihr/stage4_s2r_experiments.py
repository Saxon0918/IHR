"""Immutable S2r technical and paired historical experiments.

The controller may read EVAL labels; the estimator receives only n, observed
moments, a frozen numerical W and public configuration/grid. Old truth-start
diagnostics are never passed to a new fit.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import yaml

from .data import Graph
from .io import content_hash, jsonable, sha256_file, write_json
from .provenance import environment, utc_now
from .stage4_s1_simulation import observed_statistics
from .stage4_s2_bank import public_bounds, validate_public_config
from .stage4_s2_oracle import _read, _save, _csv, _metric_row, MOMENTS, ORACLE_WEIGHT_METHODS
from .stage4_s2_population import (population_selected_moments, alpha_for_background_a,
                                  background_mean, MOMENT_SETS, SCALES)
from .stage4_s2r_math import canonical_box_kkt, canonical_objective_gradient
from .stage4_s2r_solver import solve_s2r_fixed_weight, solve_ext3_profile_s2r

BASELINE_COMMIT = "fd0092c729a4bcbf7139e2ba618902ae90bda382"
OLD_SOURCE = "06191bc53d66fcce2b90e73225bded773bae87d02393e0dd6ecaebdfd45f18f8"
OLD_RUN = "stage4_s2_runs/s2c_oracle/dc1e28426d86/06191bc53d66"
METHODS = ("B1", "N1", "B3", "S2-ORACLE-W", "RE4-I", "RE4-ORACLE-W")


def _immutable_plan(path,value):
    path=Path(path)
    if path.exists():
        old=_read(path)
        if content_hash({k:v for k,v in old.items() if k!="created_at"})!=content_hash({k:v for k,v in value.items() if k!="created_at"}):
            raise ValueError("Existing run plan conflicts; prior evidence preserved")
        return old
    write_json(path,value)
    return value


def s2r_version(root):
    root = Path(root)
    names = {p for base in ("src", "tests", "configs") for p in (root/base).rglob("*")
             if p.is_file() and p.suffix in (".py", ".yaml", ".toml")}
    names.update(root/p for p in ("pyproject.toml", "docs/stage4_s2r_protocol.md",
                                 "reports/stage4/s2r/preregistration.md"))
    names.update((root/"scripts").glob("*s2r*.py"))
    files = {str(p.relative_to(root)): sha256_file(p) for p in sorted(names)}
    return {"source_sha256": content_hash(files), "source_files": files,
            "baseline_commit": BASELINE_COMMIT, "baseline_numerical_source": OLD_SOURCE}


def freeze_after_r1(root):
    """Create an immutable admission from actual, matching R0/R1 evidence."""
    root=Path(root);report=root/"reports/stage4/s2r";version=s2r_version(root)
    technical=_read(report/"r1_technical_summary.json")
    tests=_read(report/"r1_source_tests.json")
    legacy=_read(report/"r1_legacy_mathematical_checks.json")
    r0=_read(report/"r0_summary.json")
    if tests["source_sha256"]!=version["source_sha256"] or technical["source_sha256"]!=version["source_sha256"]:
        raise ValueError("R1 tests/technical source differs from current source")
    counts=tests["counts"]
    if tests["status"]!="passed" or any(counts[k] for k in ("failures","errors","skipped")):
        raise ValueError("Complete regression with no failures/errors/skips required")
    for name,key in (("r1_full_pytest.log","pytest_log_sha256"),("r1_full_tests.xml","junit_sha256")):
        if sha256_file(report/name)!=tests[key]:raise ValueError("Regression evidence changed")
    if not legacy["gate_A_mathematical_harness_passed"] or sum(s["comparisons"] for s in legacy["sections"].values())!=321:
        raise ValueError("Original complete 321-check harness required")
    if r0["status"]!="passed_read_only_evidence_audit":raise ValueError("Closed R0 audit required")
    if any(v["illegal"] for v in technical["scores"].values()):
        raise ValueError("Illegal technical output must be resolved before R1 admission")
    value={**version,"primary_path":technical["primary_path"],"R1_gate":"supported",
        "regression":tests,"environment":environment(),"created_at":utc_now(),
        "evidence_sha256":{name:sha256_file(report/name) for name in
            ("r0_summary.json","r0_artifact_manifest.json","r1_technical_summary.json","r1_legacy_mathematical_checks.json","r1_source_tests.json")},
        "parameter_scales":[1.,1.,1.],"KKT_tolerance":1e-6,"tie_tolerance":1e-10,
        "production_order":128,"global_certified":False,"fresh_R5_used":False,
        "technical_pressure_failures_retained":True,"R2_authorized":True,"S2d_authorized":False}
    value["allowed_config_hashes"]={str(p.relative_to(root)):content_hash(yaml.safe_load(p.read_text()))
        for p in sorted((root/"configs/stage4").glob("s2r_*.yaml"))}
    path=report/"source_freeze.json"
    if path.exists():
        old=_read(path)
        if any(old.get(k)!=value.get(k) for k in ("source_sha256","primary_path","evidence_sha256","allowed_config_hashes")):
            raise ValueError("Existing S2r freeze/evidence cannot be replaced")
        return old
    write_json(path,value)
    return value


def historical_inputs(baseline_root):
    old = Path(baseline_root)/OLD_RUN
    manifest = _read(old/"run_manifest.json")
    index = _read(old/"artifact_index.json", manifest["artifact_index_sha256"])
    checkpoints = _read(old/"oracle_checkpoint_index.json", index["oracle_checkpoint_index.json"])
    rows = []
    for entry in sorted(checkpoints, key=lambda e: (e["scenario_id"], e["replicate"])):
        rel = f"graphs/{entry['scenario_id']}/{entry['replicate']:05d}.json.gz"
        if index[rel] != entry["checkpoint_sha256"]:
            raise ValueError("Old checkpoint manifest disagreement")
        path = old/rel
        payload = _read(path, index[rel])
        if payload["source_sha256"] != OLD_SOURCE:
            raise ValueError("Wrong old numerical source")
        rows.append({"path": str(path), "sha256": index[rel], "scenario": payload["scenario"],
                     "replicate": payload["replicate"], "graph_hash": payload["original_record"]["graph_hash"]})
    grids = {}
    for n in (100, 300):
        rel = f"public_start_grids/n{n}.json.gz"
        saved = _read(old/rel, index[rel])
        if content_hash(saved["grid"]) != saved["cost"]["hash"]:
            raise ValueError("Old public grid content changed")
        grids[n] = saved
    if len(rows) != 360 or len({(r['scenario']['id'], r['replicate']) for r in rows}) != 360:
        raise ValueError("Exactly 360 distinct original graph units required")
    return rows, grids, {"path": OLD_RUN, "run_manifest_sha256": sha256_file(old/"run_manifest.json"),
                         "artifact_index_sha256": manifest["artifact_index_sha256"]}


def _failure(exc):
    return {"status": "numerical_exception", "reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(), "legal_output": False, "theta": None,
            "estimate": None, "objective": None, "resources": {}, "kkt": None,
            "quadrature_audit": {}, "global_certified": False}


def quality(fit):
    legal = bool(fit.get("legal_output"))
    kkt = bool((fit.get("kkt") or {}).get("status") == "ok")
    quad = fit.get("quadrature_audit") or {}
    resources = fit.get("resources") or {}
    canonical_order = fit.get("canonical_order")==128
    audit = bool(quad.get("complete", False) and canonical_order)
    budget_known = all(resources.get(k) is not None for k in
                       ("wall_seconds", "time_limit", "population_calls", "max_population_calls"))
    budget = bool(budget_known and resources["wall_seconds"] <= resources["time_limit"]
                  and resources["population_calls"] <= resources["max_population_calls"])
    conflict = bool(quad.get("integration_uncertain", False) or quad.get("serious_integration_conflict", False))
    return {"joint_quality": legal and kkt and audit and budget and not conflict,
            "legal_quality": legal, "kkt_quality": kkt, "audit_quality": audit,
            "budget_quality": budget if budget_known else None, "severe_integration_conflict": conflict,
            "canonical_order_quality":canonical_order,
            "wall_overage_seconds": max(0., resources["wall_seconds"]-resources["time_limit"]) if budget_known else None}


def _fit_public(n, X, method, weight, cfg, grid, path):
    if method == "N1":
        return solve_ext3_profile_s2r(n, X, cfg, start_grid=grid, path=path)
    return solve_s2r_fixed_weight(n, X, MOMENTS[method], weight=weight,
                                 public_config=cfg, start_grid=grid, path=path)


def _finish_fit(fit, n, name, W, observed, route, started, calls, events):
    """Independent same-Q128 reference/old-point record, no dual-Q certification."""
    theta = fit.get("theta")
    if theta is None:
        return {**fit, "legal_output": False, "estimate": None, "resources":
                {"wall_seconds": time.monotonic()-started, "population_calls": calls}, "events": events}
    theta = np.asarray(theta, float)
    lo, hi = public_bounds(n)
    kkt = canonical_box_kkt(theta, fit["gradient_full"], lo, hi)
    scalar_started=time.monotonic()
    a = background_mean(n, theta[0], theta[1], Q=128)
    scalar_wall=time.monotonic()-scalar_started
    return {**fit, "kkt": kkt, "legal_output": bool(kkt["feasible"]),
            "estimate": {"c": theta[0], "v": theta[1], "b": theta[2], "tau": math.sqrt(theta[1]),
                         "alpha": theta[0]-math.log(n-1), "a": a},
            "resources": {"wall_seconds": time.monotonic()-started, "population_calls": calls,
                          "scalar_background_calls":1,"scalar_background_wall_seconds":scalar_wall},
            "moment_set": name, "weight": W, "route": route, "events": events,
            "information_regime": "separate_fixed_weight_numerical_diagnostic",
            "quadrature_order": 128, "global_certified": False}


def diagnostic_fit(n, observed, name, W, cfg, grid, *, route="REF", start=None,
                   time_limit=120., call_limit=1000):
    """REF public multistart L-BFGS-B, or explicitly old-point-only polish.

    This separate allowance can never enter the main deployment candidate pool.
    Every attempted population evaluation, including interrupted failures, counts.
    """
    from .stage4_s2r_polish import polish_fixed_q128
    lo, hi = public_bounds(n, cfg)
    ix = list(MOMENT_SETS[name]); scale = SCALES[ix]
    x = np.asarray(observed, float)[ix]/scale
    W = np.asarray(W, float); R = np.linalg.cholesky(W).T
    started = time.monotonic(); cache = {}; events = []; calls = 0
    def evaluate(theta, source=None):
        nonlocal calls
        theta = np.asarray(theta, float); key = tuple(theta)
        if key in cache:
            return cache[key]
        if calls >= call_limit or time.monotonic()-started >= time_limit:
            raise TimeoutError("independent diagnostic budget exhausted")
        calls += 1
        event = {"theta": theta.copy(), "Q": 128, "attempt": calls, "completed": False}
        events.append(event)
        pop = population_selected_moments(n, theta, name, Q=128)
        r = x-pop["values"]/scale; J = pop["jacobian"]/scale[:, None]
        candidate = {"theta": theta.copy(), "objective": float(r@W@r), "gradient_full": -2*J.T@W@r,
                     "values": pop["values"], "jacobian": pop["jacobian"], "scaled_residual": r,
                     "whitened_residual": R@r, "whitened_jacobian": R@J, "Q": 128,
                     "source": route}
        cache[key] = candidate; event.update(completed=True, objective=candidate["objective"])
        return candidate
    candidates = []; stops = []
    if route == "REF":
        ranked = sorted(grid, key=lambda g: (np.linalg.norm(R@(x-np.asarray(g["values"])[ix]/scale)), tuple(g["theta"])))
        starts = [np.asarray(g["theta"], float) for g in ranked[:4]]
        starts += [np.asarray(cfg["tie_center"], float), np.asarray(cfg["initializations"][0], float)]
        for j, point in enumerate(starts):
            if calls >= call_limit or time.monotonic()-started >= time_limit:
                break
            def fun(t):
                row = evaluate(t)
                return row["objective"], row["gradient_full"]
            try:
                result = minimize(fun, np.clip(point, lo, hi), jac=True, bounds=list(zip(lo, hi)),
                                  method="L-BFGS-B", options={"ftol": 0., "gtol": 1e-10,
                                  "maxiter": max(1, (call_limit-calls)//(len(starts)-j)), "maxls": 20})
                candidate = evaluate(result.x)
                candidates.append(candidate)
                stops.append({"start": j, "status": int(result.status), "message": str(result.message),
                              "success": bool(result.success), "nfev": int(result.nfev)})
            except Exception as exc:
                stops.append({"start": j, "stop": f"{type(exc).__name__}: {exc}"})
    else:
        try:
            result = polish_fixed_q128(np.asarray(start, float), evaluate, lo, hi, path="R-HYBRID")
            candidates.extend([result["candidate"]] if result.get("candidate") is not None else [])
            stops.append(result)
        except Exception as exc:
            stops.append({"stop": f"{type(exc).__name__}: {exc}"})
    # Any feasible evaluated point can be a diagnostic reference; exact minimum
    # Q is used here and the reference is never promoted to the public estimator.
    candidates.extend(cache.values())
    chosen = min(candidates, key=lambda r: (r["objective"], tuple(r["theta"]))) if candidates else {"theta": None}
    result = _finish_fit(chosen, n, name, W, observed, route, started, calls, events)
    result.update(stops=stops, time_limit=time_limit, call_limit=call_limit,
                  status="ok" if (result.get("kkt") or {}).get("status")=="ok" else "approximate_reference",
                  is_deployment_output=False, no_global_reference_certificate=True)
    result["resources"].update(time_limit=time_limit, max_population_calls=call_limit)
    return result


def _run_historical_graph(job):
    directory = Path(job["output"]); directory.mkdir(parents=True, exist_ok=True)
    original = _read(job["input"]["path"], job["input"]["sha256"])
    record = original["original_record"]; s = original["scenario"]
    graph = Graph(record["graph"]["n"], record["graph"]["edges"])
    if content_hash({"n": graph.n, "edges": sorted(graph.edges)}) != record["graph_hash"]:
        raise ValueError("Historical G semantic hash changed")
    clock = time.monotonic(); X = np.asarray(observed_statistics(graph), float)
    observe_wall = time.monotonic()-clock
    if not np.allclose(X, original["observed_moments_recomputed_from_G"], rtol=0., atol=1e-12):
        raise ValueError("Historical graph-only X changed")
    cfg = validate_public_config(job["public_config"]); rows = []; mechanisms = []
    with threadpool_limits(limits=1):
        for method in job["methods"]:
            name = MOMENTS[method]
            W = np.asarray(original["oracle_weights"][name]["W"], float) if method in ORACLE_WEIGHT_METHODS else np.eye(len(MOMENT_SETS[name]))
            fingerprint = content_hash({"source": job["source"], "config": job["config_hash"],
                "input": job["input"]["sha256"], "method": method, "W": W, "path": job["primary_path"]})
            path = directory/f"{method}.json.gz"
            if path.exists():
                saved = _read(path)
                if saved["fingerprint"] != fingerprint:
                    raise ValueError("Existing S2r checkpoint conflicts with frozen job")
                fit = saved["fit"]
            else:
                try:
                    fit = _fit_public(graph.n, X, method, W, cfg, job["grid"], job["primary_path"])
                except Exception as exc:
                    fit = _failure(exc)
                saved = {"fingerprint": fingerprint, "source_sha256": job["source"],
                         "config_hash": job["config_hash"], "input_sha256": job["input"]["sha256"],
                         "graph_hash": record["graph_hash"], "weight_hash": content_hash(W), "fit": fit}
                _save(path, saved)
            row = _metric_row(method, fit, s, original["replicate"], record["graph_hash"])
            row.update(quality(fit), stage=job["stage"], source_sha256=job["source"],
                config_hash=job["config_hash"], weight_hash=content_hash(W), observe_wall_seconds=observe_wall,
                information_regime="frozen_CAL_Oracle_weight" if method in ORACLE_WEIGHT_METHODS else "graph_only",
                checkpoint=str(path), checkpoint_sha256=sha256_file(path),
                N3=record["N3"], is_new_independent_graph=False)
            rows.append(row)
            if original["replicate"] < job["mechanism_prefix"] and method in ORACLE_WEIGHT_METHODS:
                old = original["fits"][method]
                resources = old.get("resources") or {}
                routes = [("alternate_path", None, cfg["time_limit"], cfg["max_population_calls"]),
                    ("old_point_fixed", old["theta"], 8., 75),
                    ("old_point_remaining", old["theta"], max(0., cfg["time_limit"]-resources.get("wall_seconds",cfg["time_limit"])),
                     max(0, cfg["max_population_calls"]-resources.get("population_calls",cfg["max_population_calls"]))),
                    ("REF", None, 120., 1000)]
                for route, start, limit, cap in routes:
                    mp = directory/f"{method}__{route}.json.gz"
                    mfp = content_hash({"main": fingerprint, "route": route, "limit": limit, "cap": cap})
                    if mp.exists():
                        extra = _read(mp)
                        if extra["fingerprint"] != mfp:
                            raise ValueError("Mechanism checkpoint conflict")
                        diagnostic = extra["fit"]
                    else:
                        try:
                            if route == "alternate_path":
                                alt = "R-TRF" if job["primary_path"] == "R-HYBRID" else "R-HYBRID"
                                diagnostic = _fit_public(graph.n, X, method, W, cfg, job["grid"], alt)
                            else:
                                diagnostic = diagnostic_fit(graph.n, X, name, W, cfg, job["grid"], route=route,
                                                            start=start, time_limit=limit, call_limit=cap)
                        except Exception as exc:
                            diagnostic = _failure(exc)
                        _save(mp, {"fingerprint": mfp, "fit": diagnostic, "graph_hash": record["graph_hash"],
                                   "source_sha256": job["source"], "main_fingerprint": fingerprint})
                    mr = _metric_row(method, diagnostic, s, original["replicate"], record["graph_hash"], route)
                    mr.update(checkpoint=str(mp), checkpoint_sha256=sha256_file(mp), is_deployment_output=False)
                    mechanisms.append(mr)
    return {"rows": rows, "mechanism_rows": mechanisms, "input": job["input"]}


def _comparison_bounds(first,second):
    """Per-graph box-loss intervals, using every planned unit even if missing."""
    if len(first)!=len(second) or not first:raise ValueError("Complete planned pair lists required")
    ranges=[];complete=True
    for a,b in zip(first,second):
        if a["graph_hash"]!=b["graph_hash"]:raise ValueError("Graph hashes disagree")
        limits=[]
        for row in (a,b):
            if row["legal_output"] and row.get("b_error") is not None:
                loss=abs(row["b_error"]);limits.append((loss,loss,loss**2,loss**2))
            else:
                top=max(abs(row["true_b"]),abs(4.-row["true_b"]))
                limits.append((0.,top,0.,top**2));complete=False
        x,y=limits
        ranges.append((x[0]-y[1],x[1]-y[0],x[2]-y[3],x[3]-y[2]))
    mean=np.mean(ranges,axis=0)
    return {"planned":len(first),"complete_pairs":complete,
            "MAE_difference_full_denominator_lower":float(mean[0]),
            "MAE_difference_full_denominator_upper":float(mean[1]),
            "MSE_difference_full_denominator_lower":float(mean[2]),
            "MSE_difference_full_denominator_upper":float(mean[3])}


def paired_summary(rows, old_rows, *, draws=2000, seed=20261204092):
    """Whole-graph paired descriptive CI, fixed CAL/source, full denominators."""
    by = {(r["graph_hash"], r["method"]): r for r in rows}
    old = {(r["graph_hash"], r["method"]): r for r in old_rows}
    if len(by) != len(rows) or len(old) != len(old_rows):
        raise ValueError("Duplicate graph/method pairing")
    risks = []; deltas = []; comparisons = []
    rng = np.random.default_rng(seed)
    for sid in sorted({r["scenario_id"] for r in rows}):
        selected = [r for r in rows if r["scenario_id"] == sid]
        hashes = sorted({r["graph_hash"] for r in selected})
        N = len(hashes); indices = rng.integers(0, N, size=(draws, N))
        for method in METHODS:
            method_rows = [by.get((h,method)) for h in hashes]
            valid = [r for r in method_rows if r and r["legal_output"] and r["b_error"] is not None]
            values = np.array([r["b_error"] for r in valid])
            b0 = next(r["true_b"] for r in selected); maxloss = max(abs(b0), abs(4.-b0))
            risks.append({"scenario_id": sid, "method": method, "planned": N, "defined": len(values),
                "failed": N-len(values), "MAE": float(np.mean(abs(values))) if len(values)==N else None,
                "MSE": float(np.mean(values**2)) if len(values)==N else None,
                "MAE_defined_outputs":float(np.mean(abs(values))) if len(values) else None,
                "MSE_defined_outputs":float(np.mean(values**2)) if len(values) else None,
                "bias": float(np.mean(values)) if len(values) else None,
                "MAE_full_denominator_lower": float(np.sum(abs(values))/N),
                "MAE_full_denominator_upper": float((np.sum(abs(values))+(N-len(values))*maxloss)/N),
                "MSE_full_denominator_lower": float(np.sum(values**2)/N),
                "MSE_full_denominator_upper": float((np.sum(values**2)+(N-len(values))*maxloss**2)/N),
                **{k:sum(bool(r and r.get(k)) for r in method_rows) for k in
                   ("joint_quality","legal_quality","kkt_quality","audit_quality","budget_quality")},
                "risk_scope": "all_legal_outputs_including_KKT_failures_with_full_denominator_missing_bounds", "CI_scope": "historical_conditional_frozen_CAL_source"})
            paired=[]
            for h in hashes:
                new, prior = by.get((h,method)), old.get((h,method))
                if new is None or prior is None:
                    raise ValueError("Missing planned old/new graph pair")
                delta={"graph_hash":h,"scenario_id":sid,"method":method,"old_kkt":prior.get("kkt_status"),
                       "new_kkt":new.get("kkt_status"),"new_joint_quality":new["joint_quality"]}
                if new["legal_output"] and prior["legal_output"]:
                    db=new["b_hat"]-prior["b_hat"]; eo=prior["b_error"]; en=new["b_error"]
                    identity=en**2-eo**2-2*eo*db-db**2
                    if abs(identity)>1e-10 or abs(abs(en)-abs(eo))>abs(db)+1e-12:
                        raise ValueError("Paired displacement identity failed")
                    delta.update(delta_b=db,delta_Q=new["objective"]-prior["objective"],
                        Q_worsened_alarm=new["objective"]-prior["objective"]>max(1e-10,1e-8*max(1.,abs(prior["objective"]))),
                        absolute_loss_change=abs(en)-abs(eo),squared_loss_change=en**2-eo**2,
                        equation18_identity_error=identity)
                    for param in ("a","c","v","tau"):
                        delta["delta_"+param]=new[param+"_hat"]-prior[param+"_hat"]
                    paired.append((eo,en,db))
                deltas.append(delta)
            bounds=_comparison_bounds([by[(h,method)] for h in hashes],[old[(h,method)] for h in hashes])
            if len(paired)==N:
                eo,en,db=np.asarray(paired).T
                mae_delta=abs(en)-abs(eo); mse_delta=en**2-eo**2
                comparisons.append({"scenario_id":sid,"method":method,"comparison":"new_minus_old_same_method",
                    **bounds,"defined":N,"MAE_difference":float(np.mean(mae_delta)),
                    "MSE_difference":float(np.mean(mse_delta)),
                    "MAE_difference_CI95":np.quantile(np.mean(mae_delta[indices],axis=1),[.025,.975]),
                    "MSE_difference_CI95":np.quantile(np.mean(mse_delta[indices],axis=1),[.025,.975]),
                    "mean_abs_delta_b":float(np.mean(abs(db))),"RMS_delta_b":float(np.sqrt(np.mean(db**2))),
                    "abs_delta_b_quantiles":np.quantile(abs(db),[.5,.9,.99,1.]),
                    "MAE_displacement_bound":float(np.mean(abs(db))),
                    "MSE_displacement_bound":float(2*np.sqrt(np.mean(eo**2)*np.mean(db**2))+np.mean(db**2))})
            else:
                comparisons.append({"scenario_id":sid,"method":method,"comparison":"new_minus_old_same_method",
                    **bounds,"defined":len(paired),"MAE_difference":None,"MSE_difference":None,
                    "CI_status":"not_defined_missing_planned_outputs","displacement_bounds_status":"not_applied_to_incomplete_sample"})
        for method in ("N1","B3","S2-ORACLE-W","RE4-I","RE4-ORACLE-W"):
            pairs=[(by[(h,method)],by[(h,"B1")]) for h in hashes]
            bounds=_comparison_bounds([a for a,b in pairs],[b for a,b in pairs])
            if all(a["legal_output"] and b["legal_output"] for a,b in pairs):
                first=np.array([a["b_error"] for a,b in pairs]); base=np.array([b["b_error"] for a,b in pairs])
                mae=abs(first)-abs(base); mse=first**2-base**2
                comparisons.append({"scenario_id":sid,"method":method,"comparison":"repaired_vs_repaired_B1",
                    **bounds,"defined":N,"MAE_ratio":float(np.mean(abs(first))/np.mean(abs(base))) if np.mean(abs(base)) else None,
                    "MAE_difference":float(np.mean(mae)),"MSE_difference":float(np.mean(mse)),
                    "MAE_difference_CI95":np.quantile(np.mean(mae[indices],axis=1),[.025,.975]),
                    "MSE_difference_CI95":np.quantile(np.mean(mse[indices],axis=1),[.025,.975])})
            else:
                comparisons.append({"scenario_id":sid,"method":method,"comparison":"repaired_vs_repaired_B1",**bounds,
                    "defined":sum(a["legal_output"] and b["legal_output"] for a,b in pairs),
                    "MAE_difference":None,"MSE_difference":None,"MAE_ratio":None,
                    "CI_status":"not_defined_missing_planned_outputs"})
        if all((h,"B0") in old for h in hashes):
            b0rows=[old[(h,"B0")] for h in hashes]
            error=np.array([r["b_error"] for r in b0rows if r["legal_output"]])
            risks.append({"scenario_id":sid,"method":"B0","planned":N,"defined":len(error),"failed":N-len(error),
                "MAE":float(np.mean(abs(error))) if len(error)==N else None,"MSE":float(np.mean(error**2)) if len(error)==N else None,
                "bias":float(np.mean(error)) if len(error) else None,"joint_quality":None,"kkt_quality":None,
                "audit_quality":None,"budget_quality":None,"record_kind":"unchanged_historical_B0",
                "new_schema_quality":"not_applicable_legacy_schema"})
            for method in METHODS:
                first=[by[(h,method)] for h in hashes]
                comparison={"scenario_id":sid,"method":method,"comparison":"repaired_vs_historical_B0",**_comparison_bounds(first,b0rows)}
                if all(r["legal_output"] for r in first) and len(error)==N:
                    e=np.array([r["b_error"] for r in first]);mae=abs(e)-abs(error);mse=e**2-error**2
                    comparison.update(defined=N,MAE_difference=float(np.mean(mae)),MSE_difference=float(np.mean(mse)),
                        MAE_difference_CI95=np.quantile(np.mean(mae[indices],axis=1),[.025,.975]),
                        MSE_difference_CI95=np.quantile(np.mean(mse[indices],axis=1),[.025,.975]))
                else:comparison.update(CI_status="not_defined_missing_planned_outputs")
                comparisons.append(comparison)
    return risks,deltas,comparisons


def run_historical(root, baseline_root, config_path, *, stage="R2"):
    root=Path(root); config=yaml.safe_load(Path(config_path).read_text())
    frozen=_read(root/"reports/stage4/s2r/source_freeze.json")
    version=s2r_version(root)
    if frozen["source_sha256"]!=version["source_sha256"]:
        raise ValueError("S2r source changed after R1 freeze")
    if frozen["R1_gate"]!="supported": raise ValueError("R1 gate required")
    if content_hash(config) not in frozen["allowed_config_hashes"].values():raise ValueError("Configuration is not frozen")
    if config.get("experiment")!="s2r_r2_primary":raise ValueError("R2 configuration required")
    if stage!="R2": raise ValueError("R3–R5 require separate supported admission; no automatic expansion")
    all_inputs, grids, provenance=historical_inputs(baseline_root)
    inputs=[r for r in all_inputs if r["scenario"]["tau"]==1.5 and r["scenario"]["b"]==1.]
    if len(inputs)!=60: raise ValueError("Exactly 60 predeclared historical strong-positive graphs required")
    cfghash=content_hash(config); source=version["source_sha256"]
    directory=root/"stage4_s2r_runs"/"r2_primary"/cfghash[:12]/source[:12]
    directory.mkdir(parents=True,exist_ok=True)
    _immutable_plan(directory/"run_plan.json",{"source":version,"config":config,"baseline":provenance,
        "inputs":inputs,"primary_path":frozen["primary_path"],"historical_graphs":60,"planned_main_fits":360,
        "planned_mechanism_fits":80,"new_independent_graphs":0,"created_at":utc_now()})
    bootstrap_rng=np.random.default_rng(config["seed"])
    bootstrap={}
    for sid in sorted({r["scenario"]["id"] for r in inputs}):
        hashes=sorted(r["graph_hash"] for r in inputs if r["scenario"]["id"]==sid)
        bootstrap[sid]={"graph_hashes":hashes,"indices":bootstrap_rng.integers(0,len(hashes),size=(config["bootstrap_draws"],len(hashes)))}
    bootpath=directory/"paired_bootstrap.json.gz"
    if bootpath.exists():
        if content_hash(_read(bootpath))!=content_hash(bootstrap):raise ValueError("Bootstrap plan changed")
    else:_save(bootpath,bootstrap)
    jobs=[]
    for row in sorted(inputs,key=lambda r:(r["replicate"]>=5,r["scenario"]["n"],r["replicate"])):
        jobs.append({"input":row,"output":str(directory/"graphs"/row["scenario"]["id"]/f"{row['replicate']:05d}"),
            "public_config":config["public_solver_config"],"methods":METHODS,
            "grid":grids[row["scenario"]["n"]]["grid"],"primary_path":frozen["primary_path"],
            "mechanism_prefix":config["mechanism_prefix"],"stage":stage,"source":source,"config_hash":cfghash})
    results=[];started=time.monotonic()
    prefix=[j for j in jobs if j["input"]["replicate"]<config["smoke_prefix"]]
    rest=[j for j in jobs if j["input"]["replicate"]>=config["smoke_prefix"]]
    for batch in (prefix,rest):
        with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
            futures={pool.submit(_run_historical_graph,job):job for job in batch}
            for future in as_completed(futures):
                results.append(future.result())
                print(f"S2r R2: {len(results)}/60 graph checkpoints complete",flush=True)
        if batch is prefix:
            smoke_rows=[r for result in results for r in result["rows"]]
            write_json(directory/"smoke_prefix_checkpoint.json",{"graphs":len(prefix),"main_fits":len(smoke_rows),
                "status":"technical_prefix_closed","legal":sum(r["legal_output"] for r in smoke_rows),
                "KKT_passed":sum(r["kkt_quality"] for r in smoke_rows),
                "included_in_full_matrix":True,"expanded_based_on_risk":False})
    if s2r_version(root)["source_sha256"]!=source:
        raise ValueError("Source changed during historical experiment; checkpoints preserved without admission")
    rows=sorted([r for d in results for r in d["rows"]],key=lambda r:(r["scenario_id"],r["replicate"],r["method"]))
    extra=[r for d in results for r in d["mechanism_rows"]]
    oldrows=[r for inp in inputs for r in _read(inp["path"],inp["sha256"])["rows"]]
    _csv(directory/"historical_B0_rows.csv",[r for r in oldrows if r["method"]=="B0"])
    risks,deltas,paired=paired_summary(rows,oldrows,draws=config["bootstrap_draws"],seed=config["seed"])
    for name,data in (("fit_rows",rows),("mechanism_rows",extra),("paired_risk",risks),("numerical_delta",deltas),("paired_comparisons",paired)):
        _csv(directory/(name+".csv"),data);_save(directory/(name+".json.gz"),data)
    numerical={}
    for method in METHODS:
        subset=[r for r in rows if r["method"]==method]
        required=54 if method=="RE4-ORACLE-W" else 57
        total=sum(r["joint_quality"] for r in subset)
        per_n={n:sum(r["joint_quality"] for r in subset if r["n"]==n) for n in (100,300)}
        needed=method in ("B1","N1","B3","S2-ORACLE-W","RE4-ORACLE-W")
        numerical[method]={"planned":60,"joint_quality":total,"per_n":per_n,"required_total":required,
            "required_each_n":27,"required_for_R2_gate":needed,
            "status":"supported" if total>=required and min(per_n.values())>=27 else "failed",
            **{key:sum(bool(r.get(key)) for r in subset) for key in ("legal_quality","kkt_quality","audit_quality","budget_quality")}}
    stat=[r for r in paired if r["method"]=="S2-ORACLE-W" and r["comparison"]=="repaired_vs_repaired_B1"]
    screen=(len(stat)==2 and all(r.get("MAE_ratio") is not None and r.get("MAE_difference_CI95") is not None for r in stat)
        and any(r["MAE_ratio"]<=.9 and r["MAE_difference_CI95"][1]<0 for r in stat) and all(r["MAE_ratio"]<=1.1 for r in stat))
    alarms=[]
    for row in paired:
        if row["method"]=="S2-ORACLE-W" and row["comparison"]=="new_minus_old_same_method":
            prior=[r for r in oldrows if r["scenario_id"]==row["scenario_id"] and r["method"]=="S2-ORACLE-W"]
            mae=np.mean([abs(r["b_error"]) for r in prior]);mse=np.mean([r["b_error"]**2 for r in prior])
            if row.get("MAE_difference") is None or row["MAE_difference"]>.03 or row["MAE_difference"]>.1*mae or row["MSE_difference"]>.1*mse:
                alarms.append(row["scenario_id"])
    numerical_ok=all(v["status"]=="supported" for v in numerical.values() if v["required_for_R2_gate"])
    objective_alarms=sum(bool(r.get("Q_worsened_alarm")) for r in deltas)
    admitted=bool(numerical_ok and screen and not alarms and objective_alarms==0)
    gate={"stage":"R2","status":"supported" if admitted else "failed",
        "numerical_gate":numerical,"statistical_screen":bool(screen),"statistical_protection_alarms":alarms,
        "same_objective_Q_worsening_alarms":objective_alarms,
        "objective_admission_status":"supported_no_material_alarm" if objective_alarms==0 else "uncertain_requires_explanation",
        "R3_R5_admitted":admitted,"S2d_admitted":False,
        "main_fits":len(rows),"mechanism_fits":len(extra),"historical_graphs":60,"new_graphs":0,
        "source_sha256":source,"config_hash":cfghash,"primary_path":frozen["primary_path"],
        "wall_seconds":time.monotonic()-started,"old_Gate_C_unchanged":True,
        "R3":"not_run_pending_gate","R4":"not_run_pending_gate","R5":"not_run_pending_gate",
        "S2d":"not_authorized","S2e":"not_authorized","S3_S6":"not_authorized"}
    if not gate["R3_R5_admitted"]:
        gate.update(R3="not_run_R2_gate_failed",R4="not_run_R2_gate_failed",R5="not_run_R2_gate_failed")
    write_json(directory/"gate_decision.json",gate)
    write_json(root/"reports/stage4/s2r/gate_decision.json",gate)
    index={str(p.relative_to(directory)):sha256_file(p) for p in sorted(directory.rglob("*"))
           if p.is_file() and p.name!="artifact_manifest.json" and not p.name.endswith(".tmp")}
    write_json(directory/"artifact_manifest.json",index)
    return directory,gate


def _technical_job(job):
    """Noiseless known-input target, no true start and no parameter-risk ranking."""
    path=Path(job["checkpoint"])
    fingerprint=content_hash({k:v for k,v in job.items() if k!="checkpoint"})
    if path.exists():
        saved=_read(path)
        if saved["fingerprint"]!=fingerprint:raise ValueError("Technical checkpoint conflict")
        return saved["row"]
    with threadpool_limits(limits=1):
        n=job["point"]["n"];name=job["moment_set"]
        try:
            fit=solve_s2r_fixed_weight(n,job["observed"],name,weight=job["weight"],
                public_config=job["public_config"],start_grid=job["grid"],path=job["path"])
        except Exception as exc:fit=_failure(exc)
    row={"public_point":job["point"],"moment_set":name,"path":job["path"],
         "weight_kind":job["weight_kind"],"status":fit["status"],"objective":fit.get("objective"),
         "calls":(fit.get("resources") or {}).get("population_calls"),
         "wall_seconds":(fit.get("resources") or {}).get("wall_seconds"),
         "kkt":(fit.get("kkt") or {}).get("projected_gradient_inf"),
         "tied_pass_exists":fit.get("tied_KKT_pass_exists"),**quality(fit),
         "noiseless_numerical_target":True,"is_statistical_sample":False,
         "true_start_supplied":False,"checkpoint":str(path)}
    row["known_public_target_distance_postfit_only"]=(float(np.max(np.abs(np.asarray(fit["theta"])-job["reference_theta"])))
        if fit.get("legal_output") else None)
    _save(path,{"fingerprint":fingerprint,"row":row,"fit":fit})
    return row


def run_technical(root,baseline_root,config_path):
    root=Path(root);config=yaml.safe_load(Path(config_path).read_text());version=s2r_version(root)
    inputs,grids,provenance=historical_inputs(baseline_root)
    cfg=validate_public_config(config["public_solver_config"])
    directory=root/"stage4_s2r_runs"/"r1_technical"/content_hash(config)[:12]/version["source_sha256"][:12]
    directory.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for n in (100,300):
        for a,v,b in config["technical_points_per_n"]:
            point={"n":n,"a":a,"v":v,"b":b}
            alpha=alpha_for_background_a(n,a,v,Q=128)
            target=np.array([alpha+math.log(n-1),v,b])
            observed=population_selected_moments(n,target,"ALL9",Q=128)["values"]
            modes=[(name,np.eye(len(MOMENT_SETS[name])),"identity") for name in config["moment_sets"]]
            if a==5. and v==2.25 and b in (0.,1.):
                inp=next(i for i in inputs if i["scenario"]["n"]==n and i["scenario"]["tau"]==1.5 and i["scenario"]["b"]==b)
                old=_read(inp["path"],inp["sha256"])
                modes.append(("EXT5-C10",np.asarray(old["oracle_weights"]["EXT5-C10"]["W"]),"frozen_CAL_Oracle"))
            for name,W,kind in modes:
                for path in config["paths"]:
                    key=content_hash({"point":point,"moment":name,"weight":kind,"path":path})[:16]
                    jobs.append({"point":point,"moment_set":name,"weight":W,"weight_kind":kind,
                        "path":path,"observed":observed,"reference_theta":target,"public_config":cfg,"grid":grids[n]["grid"],
                        "checkpoint":str(directory/"targets"/(key+".json.gz"))})
    _immutable_plan(directory/"run_plan.json",{"config":config,"source":version,"baseline":provenance,
        "public_points":16,"planned_fits":len(jobs),"performance_graphs":0,
        "selection_uses_parameter_loss":False,"created_at":utc_now()})
    rows=[]
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        for future in as_completed([pool.submit(_technical_job,j) for j in jobs]):
            rows.append(future.result())
            if len(rows)%8==0:print(f"S2r R1: {len(rows)}/{len(jobs)} technical fits",flush=True)
    if s2r_version(root)["source_sha256"]!=version["source_sha256"]:
        raise ValueError("Source changed during R1 technical experiment; preserve targets and refreeze")
    _csv(directory/"technical_rows.csv",rows)
    scores={}
    for path in config["paths"]:
        subset=[r for r in rows if r["path"]==path]
        objectives=[r["objective"] for r in subset if r["objective"] is not None]
        calls=[r["calls"] for r in subset if r["calls"] is not None]
        scores[path]={"planned":len(subset),"joint_passes":sum(r["joint_quality"] for r in subset),
            "kkt_passes":sum(r["kkt_quality"] for r in subset),"illegal":sum(not r["legal_quality"] for r in subset),
            "median_objective":float(np.median(objectives)) if objectives else None,
            "median_calls":float(np.median(calls)) if calls else None}
    def key(path):
        s=scores[path]
        return (-s["joint_passes"],-s["kkt_passes"],s["illegal"],
                s["median_objective"] if s["median_objective"] is not None else math.inf,
                s["median_calls"] if s["median_calls"] is not None else math.inf,path!="R-TRF")
    chosen=min(config["paths"],key=key)
    summary={"source_sha256":version["source_sha256"],"directory":str(directory),"scores":scores,
        "primary_path":chosen,"selection_rule":"preregistered_numerical_lexicographic",
        "parameter_risk_used_for_selection":False,"technical_targets":16,"new_performance_graphs":0}
    write_json(directory/"summary.json",summary)
    write_json(root/"reports/stage4/s2r/r1_technical_summary.json",summary)
    index={str(p.relative_to(directory)):sha256_file(p) for p in sorted(directory.rglob("*"))
           if p.is_file() and p.name!="artifact_manifest.json" and not p.name.endswith(".tmp")}
    write_json(directory/"artifact_manifest.json",index)
    return directory,summary
