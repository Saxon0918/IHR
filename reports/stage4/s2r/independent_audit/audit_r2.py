#!/usr/bin/env python3
"""Independent read-only R2 audit; writes only beside this audit script.

The canonical arithmetic, selection, quality gates, losses and bootstrap are
implemented here without calling the estimator or its aggregation helpers.
Optional Q64 re-evaluation calls the frozen population formula only, with no
optimization, simulation, truth start or change to a deployment output.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

METHODS = ("B1", "N1", "B3", "S2-ORACLE-W", "RE4-I", "RE4-ORACLE-W")
ORACLES = ("S2-ORACLE-W", "RE4-ORACLE-W")
SETS = {"B1": [0, 1, 2], "N1": [0, 4, 7], "B3": [0, 4, 5, 2, 7],
        "S2-ORACLE-W": [0, 4, 5, 2, 7], "RE4-I": [0, 1, 2, 3], "RE4-ORACLE-W": [0, 1, 2, 3]}
NAMES = {"B1": "RE3", "N1": "EXT3-C10", "B3": "EXT5-C10", "S2-ORACLE-W": "EXT5-C10",
         "RE4-I": "RE4", "RE4-ORACLE-W": "RE4"}
SCALE = np.array([7., 70., 5., 1000., 1., 1., 5., 5., 5.])
CENTER = np.array([0., 1., .5])
LOWER, UPPER = np.array([-8., 0., 0.]), np.array([5., 6.25, 4.])
ROUTES = ("alternate_path", "old_point_fixed", "old_point_remaining", "REF")


def plain(value):
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [plain(v) for v in value]
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, Path): return str(value)
    return value


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def chash(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path):
    path = Path(path)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f: return json.load(f)


def save(path, value):
    Path(path).write_text(json.dumps(plain(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def csvsave(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, sorted({k for r in rows for k in r}), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(plain(v), sort_keys=True) if isinstance(v, (list, dict, tuple, np.ndarray)) else v
                             for k, v in plain(r).items()})


class Checks:
    def __init__(self): self.rows = []; self.maxima = defaultdict(float)
    def check(self, name, passed, **context):
        self.rows.append({"check": name, "passed": bool(passed), **context})
    def close(self, name, observed, expected, atol=1e-10, **context):
        a, b = np.asarray(observed, float), np.asarray(expected, float)
        error = float(np.max(np.abs(a-b), initial=0.)) if a.shape == b.shape else math.inf
        self.maxima[name] = max(self.maxima[name], error)
        self.check(name, a.shape == b.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and error <= atol,
                   error=error, tolerance=atol, **context)


def canonical(theta, values, jacobian, X, W, scales, fixed=()):
    theta, W = np.asarray(theta, float), np.asarray(W, float)
    residual = (np.asarray(X, float)-np.asarray(values, float))/scales
    J = np.asarray(jacobian, float)/scales[:, None]
    # Independent association: production uses -2 J.T @ W @ r.
    gradient = -2*(J.T@(W@residual))
    q = float(residual@(W@residual))
    mapping = theta-np.minimum(np.maximum(theta-gradient, LOWER), UPPER)
    mapping[list(fixed)] = 0.
    norm = float(np.max(np.abs(mapping)))
    legal = bool(np.isfinite(theta).all() and np.all(theta >= LOWER) and np.all(theta <= UPPER))
    return {"Q": q, "gradient": gradient, "mapping": mapping, "KKT": norm,
            "KKT_passed": bool(legal and norm <= 1e-6), "legal": legal, "residual": residual}


def loss_intervals(rows):
    result = []
    for r in rows:
        if r["legal_output"] and r.get("b_error") is not None:
            e = r["b_error"]; result.append((abs(e), abs(e), e*e, e*e))
        else:
            B = max(abs(r["true_b"]), abs(4.-r["true_b"]))
            result.append((0., B, 0., B*B))
    return np.asarray(result)


def difference_bounds(a, b):
    if [r["graph_hash"] for r in a] != [r["graph_hash"] for r in b]: raise ValueError("Hash pairing differs")
    x, y = loss_intervals(a), loss_intervals(b)
    return np.column_stack((x[:, 0]-y[:, 1], x[:, 1]-y[:, 0], x[:, 2]-y[:, 3], x[:, 3]-y[:, 2])).mean(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--q64", action="store_true")
    args = parser.parse_args(); root = args.root.resolve(); output = Path(__file__).resolve().parent
    if not root.joinpath("src/ihr").is_dir(): raise ValueError("Use --root to identify the IHR checkout")
    freeze = read(root/"reports/stage4/s2r/source_freeze.json")
    candidates = list((root/"stage4_s2r_runs/r2_primary").glob("*/"+freeze["source_sha256"][:12]))
    run = args.run.resolve() if args.run else candidates[0] if len(candidates) == 1 else None
    if run is None or not (run/"gate_decision.json").exists() or not (run/"artifact_manifest.json").exists():
        print("R2 is not closed; no audit results written", flush=True); return 2
    started = time.monotonic(); checks = Checks()
    plan, gate, artifacts = read(run/"run_plan.json"), read(run/"gate_decision.json"), read(run/"artifact_manifest.json")
    source = freeze["source_sha256"]; config_hash = chash(plan["config"])
    checks.check("source_freeze_digest", chash(freeze["source_files"]) == source)
    for rel, digest in freeze["source_files"].items(): checks.check("frozen_source_file", sha(root/rel) == digest, file=rel)
    checks.check("plan_source", plan["source"]["source_sha256"] == source)
    checks.check("gate_source_config", gate["source_sha256"] == source and gate["config_hash"] == config_hash)
    checks.check("frozen_allowed_config", config_hash in freeze["allowed_config_hashes"].values())
    artifact_before = sha(run/"artifact_manifest.json")
    for rel, digest in artifacts.items(): checks.check("run_artifact_hash", sha(run/rel) == digest, file=rel)
    checks.check("manifest_no_self_hash", "artifact_manifest.json" not in artifacts)
    checks.check("full_plan_denominator", len(plan["inputs"]) == 60 and plan["planned_main_fits"] == 360 and plan["planned_mechanism_fits"] == 80)
    rows, mechanics = read(run/"fit_rows.json.gz"), read(run/"mechanism_rows.json.gz")
    risks, deltas, comparisons = read(run/"paired_risk.json.gz"), read(run/"numerical_delta.json.gz"), read(run/"paired_comparisons.json.gz")
    boot = read(run/"paired_bootstrap.json.gz")
    checks.check("closed_output_counts", len(rows) == 360 and len(mechanics) == 80 and len(deltas) == 360)
    checks.check("complete_risk_comparison_rows", len(risks) == 14 and len(comparisons) == 34)
    mechanism_by = {(r["scenario_id"], r["replicate"], r["method"], r["kind"]): r for r in mechanics}
    checks.check("unique_80_mechanism_pairs", len(mechanism_by) == 80)
    by = {(r["scenario_id"], r["replicate"], r["method"]): r for r in rows}
    checks.check("unique_360_main_pairs", len(by) == 360)
    index_inputs = {(r["scenario"]["id"], r["replicate"]): r for r in plan["inputs"]}
    checks.check("unique_60_graphs", len(index_inputs) == 60 and len({r["graph_hash"] for r in plan["inputs"]}) == 60)
    old_by = {}; original_by = {}; fits = {}; audited_rows = []; mechanism_audits = []; grid_cache = {}
    if args.q64:
        sys.path.insert(0, str(root/"src"))
        from ihr.stage4_s2_population import population_selected_moments
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    pop_calls = 0
    for (sid, rep), inp in sorted(index_inputs.items()):
        original = read(inp["path"])
        checks.check("original_input_bytes", sha(inp["path"]) == inp["sha256"], scenario=sid, rep=rep)
        original_by[(sid, rep)] = original
        record, s = original["original_record"], original["scenario"]
        checks.check("graph_semantic_hash", chash({"n": record["graph"]["n"], "edges": sorted(map(tuple, record["graph"]["edges"]))}) == inp["graph_hash"], scenario=sid, rep=rep)
        for r in original["rows"]: old_by[(sid, rep, r["method"])] = r
        for method in METHODS:
            context = {"scenario_id": sid, "replicate": rep, "method": method}
            row = by[(sid, rep, method)]; path = run/f"graphs/{sid}/{rep:05d}/{method}.json.gz"
            payload = read(path); fit = payload["fit"]; fits[(sid, rep, method)] = fit
            ix = SETS[method]; scales = SCALE[ix]; X = np.asarray(original["observed_moments_recomputed_from_G"])[ix]
            W = np.asarray(original["oracle_weights"][NAMES[method]]["W"]) if method in ORACLES else np.eye(len(ix))
            fingerprint = chash({"source": source, "config": config_hash, "input": inp["sha256"], "method": method,
                                 "W": W, "path": freeze["primary_path"]})
            checks.check("main_fingerprint_and_provenance", payload["fingerprint"] == fingerprint and payload["source_sha256"] == source
                and payload["config_hash"] == config_hash and payload["input_sha256"] == inp["sha256"]
                and payload["graph_hash"] == inp["graph_hash"] and payload["weight_hash"] == chash(W), **context)
            checks.check("row_provenance", row["source_sha256"] == source and row["config_hash"] == config_hash and row["weight_hash"] == chash(W)
                and row["graph_hash"] == inp["graph_hash"] and row["checkpoint_sha256"] == sha(path), **context)
            checks.check("fit_target_unchanged", np.array_equal(fit.get("weight"), W) and fit.get("moment_set") == NAMES[method], **context)
            checks.check("no_truth_start_or_global_claim", fit.get("oracle_start") is False and fit.get("global_certified") is False
                and not fit.get("fixed_coordinates"), **context)
            for candidate in fit.get("candidates", []):
                ca = canonical(candidate["theta"], candidate["values"], candidate["jacobian"], X, W, scales)
                checks.close("saved_candidate_Q", candidate["objective"], ca["Q"], atol=1e-9,
                             order=candidate["Q"], candidate_source=candidate["source"], **context)
                checks.close("saved_candidate_gradient", candidate["gradient_full"], ca["gradient"], atol=1e-8,
                             order=candidate["Q"], candidate_source=candidate["source"], **context)
            resources, quad = fit.get("resources") or {}, fit.get("quadrature_audit") or {}
            for polish in fit.get("polish_runs", []):
                if polish.get("candidate") is not None:
                    checks.check("polish_same_Q128_target", polish["candidate"]["Q"] == 128, **context)
                    checks.check("polish_return_nonincrease", polish["candidate"]["objective"] <= polish["initial_objective"], **context)
                for trial in polish.get("trace", []):
                    if trial.get("accepted") is True and "objective_before" in trial and "objective_after" in trial:
                        checks.check("accepted_trial_nonincrease", trial["objective_after"] <= trial["objective_before"], **context)
            known = all(resources.get(k) is not None for k in ("wall_seconds", "time_limit", "population_calls", "max_population_calls"))
            budget = bool(known and resources["wall_seconds"] <= resources["time_limit"] and resources["population_calls"] <= resources["max_population_calls"])
            events = resources.get("attempted_evaluations", [])
            if known:
                checks.check("attempts_counted", len(events) == resources["population_calls"] and
                    sum(bool(e["completed"]) for e in events) == resources["completed_population_calls"], **context)
                completed_events = [e for e in events if e["completed"]]
                checks.check("exact_cache_no_repeated_completed_key", len({(e["Q"], e["moment_set"], *e["theta"]) for e in completed_events}) == len(completed_events), **context)
                checks.check("phase_calls_sum", sum(r["calls"] for r in resources["phase_records"].values()) == resources["population_calls"], **context)
                checks.check("strict_overrun_recorded", resources["wall_cap_exceeded_measured"] == (resources["wall_seconds"] > resources["time_limit"]), **context)
            audit_complete = bool(quad.get("complete") and fit.get("canonical_order") == 128)
            conflict = bool(quad.get("integration_uncertain") or quad.get("serious_integration_conflict"))
            out = {**context, "graph_hash": inp["graph_hash"], "old_status": original["fits"][method]["status"],
                   "n": s["n"], "old_KKT_passed": original["fits"][method]["kkt"]["status"] == "ok",
                   "new_status": fit.get("status"), "budget_passed": budget, "audit_complete": audit_complete,
                   "conflict": conflict, "calls": resources.get("population_calls"), "wall": resources.get("wall_seconds"),
                   "chosen_failed_despite_tied_pass": fit.get("chosen_failed_despite_tied_pass"),
                   "stop_reasons": [p["stop_reason"] for p in fit.get("polish_runs", [])]}
            if fit.get("legal_output"):
                target = fit["chosen_candidate"]
                a = canonical(fit["theta"], target["values"], target["jacobian"], X, W, scales)
                checks.close("main_Q", a["Q"], fit["objective"], **context)
                checks.close("main_gradient", a["gradient"], fit["gradient_full"], atol=1e-9, **context)
                checks.close("main_KKT", a["KKT"], fit["kkt"]["projected_gradient_inf"], atol=1e-9, **context)
                checks.check("main_KKT_classification", a["KKT_passed"] == (fit["kkt"]["status"] == "ok"), **context)
                checks.close("main_observation", fit["observed_moments"], X, atol=0., **context)
                checks.close("selected_arrays_consistent", fit["population_moments"], target["values"], atol=0., **context)
                pool = [c for c in fit["candidates"] if c["Q"] == 128]
                qmin = min(c["objective"] for c in pool); ties = [c for c in pool if c["objective"] <= qmin+1e-10]
                chosen = min(ties, key=lambda c: (np.linalg.norm(np.asarray(c["theta"])-CENTER), tuple(c["theta"])))
                checks.close("original_tie_selection", fit["theta"], chosen["theta"], atol=0., **context)
                tied_pass = any(canonical(c["theta"], c["values"], c["jacobian"], X, W, scales)["KKT_passed"] for c in ties)
                evaluated_ties = [c for polish in fit.get("polish_runs", []) for c in polish.get("candidates", [])
                    if c.get("Q") == 128 and abs(c.get("objective", math.inf)-qmin) <= 1e-10]
                any_evaluated_tied_pass = tied_pass or any(canonical(c["theta"], c["values"], c["jacobian"], X, W, scales)["KKT_passed"] for c in evaluated_ties)
                out.update(evaluated_tied_KKT_pass_anywhere=any_evaluated_tied_pass,
                           evaluated_tied_pass_omitted_from_final_pool=bool(any_evaluated_tied_pass and not tied_pass))
                checks.check("tied_pass_flag", tied_pass == fit["tied_KKT_pass_exists"] and
                    fit["chosen_failed_despite_tied_pass"] == (not a["KKT_passed"] and tied_pass), **context)
                if args.q64:
                    low = population_selected_moments(s["n"], fit["theta"], NAMES[method], Q=64); pop_calls += 1
                    la = canonical(fit["theta"], low["values"], low["jacobian"], X, W, scales)
                    md = float(np.max(np.abs(np.asarray(target["values"])-low["values"])/scales))
                    gd = float(np.max(np.abs(a["gradient"]-la["gradient"])))
                    if quad.get("final_scaled_moment_delta_inf") is not None:
                        checks.close("independent_dual_Q_moment", md, quad["final_scaled_moment_delta_inf"], atol=1e-11, **context)
                        checks.close("independent_dual_Q_gradient", gd, quad["final_scaled_gradient_delta_inf"], atol=1e-9, **context)
                        checks.check("dual_Q_conflict_classification", bool(md > 1e-5 or gd > 1e-5) == conflict, **context)
                    out.update(Q64_Q128_moment_delta=md, Q64_Q128_gradient_delta=gd)
                joint = bool(a["legal"] and a["KKT_passed"] and audit_complete and budget and not conflict)
                checks.check("independent_joint_quality", joint == row["joint_quality"] == fit["joint_quality"], **context)
                checks.check("row_KKT_and_legal", row["kkt_quality"] == a["KKT_passed"] and row["legal_quality"] == a["legal"], **context)
                b = float(fit["theta"][2]); error = b-s["b"]
                checks.close("EVAL_b_error", row["b_error"], error, atol=1e-14, **context)
                out.update(Q=a["Q"], KKT=a["KKT"], KKT_passed=a["KKT_passed"], joint_quality=joint,
                           delta_b=b-original["fits"][method]["estimate"]["b"],
                           delta_Q=a["Q"]-original["fits"][method]["objective"], tie_count=len(ties))
            else:
                checks.check("illegal_not_joint", not row["joint_quality"], **context)
                out.update(KKT_passed=False, joint_quality=False)
            audited_rows.append(out)
            if rep < 5 and method in ORACLES:
                for route in ROUTES:
                    mp = run/f"graphs/{sid}/{rep:05d}/{method}__{route}.json.gz"; payload_m = read(mp); f = payload_m["fit"]
                    mrow = mechanism_by[(sid, rep, method, route)]
                    checks.check("mechanism_row_provenance", mrow["graph_hash"] == inp["graph_hash"] and
                                 mrow["checkpoint_sha256"] == sha(mp) and mrow["is_deployment_output"] is False, route=route, **context)
                    old_res = original["fits"][method]["resources"]
                    limit, cap = ((30., 300) if route == "alternate_path" else (8., 75) if route == "old_point_fixed" else
                        (max(0., 30.-old_res["wall_seconds"]), max(0, 300-old_res["population_calls"])) if route == "old_point_remaining" else (120., 1000))
                    expected = chash({"main": fingerprint, "route": route, "limit": limit, "cap": cap})
                    checks.check("mechanism_provenance", payload_m["fingerprint"] == expected and payload_m["source_sha256"] == source
                        and payload_m["graph_hash"] == inp["graph_hash"] and payload_m["main_fingerprint"] == fingerprint,
                        route=route, **context)
                    checks.check("mechanism_no_global_claim", not f.get("global_certified", False), route=route, **context)
                    rr = f.get("resources") or {}; mr = {**context, "n": s["n"], "route": route, "status": f.get("status"),
                        "legal": f.get("legal_output"), "wall": rr.get("wall_seconds"), "calls": rr.get("population_calls"),
                        "declared_limit": limit, "declared_call_cap": cap,
                        "actual_algorithm": f.get("path", f.get("route")),
                        "bounded_GN_trials": sum(t.get("algorithm") == "bounded_GN" for t in f.get("polish_trace", [])),
                        "projected_Armijo_trials": sum(t.get("algorithm") == "projected_armijo" for t in f.get("polish_trace", [])),
                        "independent_of_primary_TRF_route": route == "REF"}
                    if route == "alternate_path":
                        checks.check("alternate_frozen_path", f.get("path") == ("R-HYBRID" if freeze["primary_path"] == "R-TRF" else "R-TRF"), **context)
                    else:
                        checks.check("separate_reference_not_deployment", f.get("is_deployment_output") is False and f.get("quadrature_order") == 128
                            if f.get("legal_output") else f.get("is_deployment_output") is False, route=route, **context)
                        checks.close("mechanism_caps", [rr.get("time_limit"), rr.get("max_population_calls")], [limit, cap], atol=1e-12, route=route, **context)
                        events_m = f.get("events", [])
                        checks.check("mechanism_attempts_counted", len(events_m) == rr.get("population_calls"), route=route, **context)
                        if route.startswith("old_point") and events_m:
                            checks.close("old_point_initialization_only", events_m[0]["theta"], original["fits"][method]["theta"], atol=0., route=route, **context)
                        if route == "REF" and events_m:
                            if s["n"] not in grid_cache:
                                gp = Path(inp["path"]).parents[2]/f"public_start_grids/n{s['n']}.json.gz"
                                grid_cache[s["n"]] = read(gp)["grid"]
                            R = np.linalg.cholesky(W).T
                            public_ranked = sorted(grid_cache[s["n"]], key=lambda g:
                                (np.linalg.norm(R@(X/scales-np.asarray(g["values"])[ix]/scales)), tuple(g["theta"])))
                            checks.close("REF_first_public_start", events_m[0]["theta"], np.clip(public_ranked[0]["theta"], LOWER, UPPER), atol=0., **context)
                            checks.check("REF_public_start_indices", all(0 <= e["start"] < 6 for e in f.get("stops", []) if "start" in e), **context)
                    if f.get("legal_output"):
                        checks.check("mechanism_target_weight", np.array_equal(f["weight"], W), route=route, **context)
                        c = f.get("chosen_candidate", f)
                        ca = canonical(f["theta"], c["values"], c["jacobian"], X, W, scales)
                        checks.close("mechanism_Q", ca["Q"], f["objective"], route=route, **context)
                        checks.close("mechanism_KKT", ca["KKT"], f["kkt"]["projected_gradient_inf"], atol=1e-9, route=route, **context)
                        checks.close("mechanism_EVAL_b_error", mrow["b_error"], f["estimate"]["b"]-s["b"], atol=1e-14, route=route, **context)
                        mr.update(Q=ca["Q"], KKT=ca["KKT"], KKT_passed=ca["KKT_passed"],
                                  delta_b_vs_main=float(f["theta"][2]-fit["theta"][2]), delta_Q_vs_main=ca["Q"]-fit["objective"])
                    mechanism_audits.append(mr)
    # Full-denominator risk and exact graph bootstrap indices, without using
    # production aggregation functions or generating another resample stream.
    comparison_by = {(r["scenario_id"], r["method"], r["comparison"]): r for r in comparisons}
    delta_by = {(r["scenario_id"], r["graph_hash"], r["method"]): r for r in deltas}
    recomputed_comparisons = {}; independent_bootstrap_rng = np.random.default_rng(plan["config"]["seed"])
    for sid in sorted(boot):
        hashes = boot[sid]["graph_hashes"]; indices = np.asarray(boot[sid]["indices"], int)
        checks.check("bootstrap_complete_whole_graphs", len(hashes) == 30 and indices.shape == (2000, 30) and len(set(hashes)) == 30
            and np.all(indices >= 0) and np.all(indices < 30))
        checks.check("bootstrap_frozen_seed_indices", np.array_equal(indices, independent_bootstrap_rng.integers(0, 30, size=(2000, 30))))
        checks.check("bootstrap_hash_roster", hashes == sorted(r["graph_hash"] for r in plan["inputs"] if r["scenario"]["id"] == sid))
        new = {(r["graph_hash"], r["method"]): r for r in rows if r["scenario_id"] == sid}
        old = {(r["graph_hash"], r["method"]): r for (ss, rep, m), r in old_by.items() if ss == sid}
        for method in (*METHODS, "B0"):
            target = [old[(h, method)] if method == "B0" else new[(h, method)] for h in hashes]
            saved_risk = next(r for r in risks if r["scenario_id"] == sid and r["method"] == method)
            valid = [r for r in target if r["legal_output"] and r.get("b_error") is not None]
            checks.check("risk_complete_denominator", saved_risk["planned"] == 30 and saved_risk["defined"] == len(valid)
                and saved_risk["failed"] == 30-len(valid), scenario=sid, method=method)
            if len(valid) == 30:
                errors = np.array([r["b_error"] for r in valid])
                checks.close("MAE_independent", saved_risk["MAE"], np.mean(abs(errors)), scenario=sid, method=method)
                checks.close("MSE_independent", saved_risk["MSE"], np.mean(errors**2), scenario=sid, method=method)
            if method == "B0":
                checks.check("B0_new_quality_NA", all(saved_risk[k] is None for k in ("joint_quality", "kkt_quality", "audit_quality", "budget_quality")), scenario=sid)
                continue
            for kind, other in (("new_minus_old_same_method", [old[(h, method)] for h in hashes]),
                                ("repaired_vs_historical_B0", [old[(h, "B0")] for h in hashes]),
                                *(([("repaired_vs_repaired_B1", [new[(h, "B1")] for h in hashes])]) if method != "B1" else [])):
                saved_cmp = comparison_by[(sid, method, kind)]; bounds = difference_bounds(target, other)
                fields = ("MAE_difference_full_denominator_lower", "MAE_difference_full_denominator_upper",
                          "MSE_difference_full_denominator_lower", "MSE_difference_full_denominator_upper")
                checks.close("missing_box_difference_bounds", [saved_cmp[k] for k in fields], bounds,
                             scenario=sid, method=method, comparison=kind)
                if all(r["legal_output"] and r.get("b_error") is not None for r in target+other):
                    e1, e0 = np.array([r["b_error"] for r in target]), np.array([r["b_error"] for r in other])
                    d1, d2 = abs(e1)-abs(e0), e1**2-e0**2
                    ratio = float(np.mean(abs(e1))/np.mean(abs(e0))) if np.mean(abs(e0)) else None
                    ci = np.quantile(d1[indices].mean(1), [.025, .975])
                    recomputed_comparisons[(sid, method, kind)] = {"MAE_ratio": ratio, "MAE_difference_CI95": ci,
                        "MAE_difference": float(d1.mean()), "MSE_difference": float(d2.mean()),
                        "old_MAE": float(np.mean(abs(e0))), "old_MSE": float(np.mean(e0**2))}
                    checks.close("paired_MAE_difference", saved_cmp["MAE_difference"], d1.mean(), scenario=sid, method=method, comparison=kind)
                    checks.close("paired_MSE_difference", saved_cmp["MSE_difference"], d2.mean(), scenario=sid, method=method, comparison=kind)
                    if kind == "repaired_vs_repaired_B1" and ratio is not None:
                        checks.close("paired_MAE_ratio", saved_cmp["MAE_ratio"], ratio, scenario=sid, method=method)
                    checks.close("paired_MAE_CI", saved_cmp["MAE_difference_CI95"], np.quantile(d1[indices].mean(1), [.025, .975]), scenario=sid, method=method, comparison=kind)
                    checks.close("paired_MSE_CI", saved_cmp["MSE_difference_CI95"], np.quantile(d2[indices].mean(1), [.025, .975]), scenario=sid, method=method, comparison=kind)
                    if kind == "new_minus_old_same_method":
                        db = np.array([r["b_hat"] for r in target])-np.array([r["b_hat"] for r in other])
                        identity = e1**2-e0**2-2*e0*db-db**2
                        checks.close("equation18_identity", identity, np.zeros(30), atol=1e-10, scenario=sid, method=method)
                        checks.check("equation19_bounds", abs(d1.mean()) <= np.mean(abs(db))+1e-12 and
                            abs(d2.mean()) <= 2*np.sqrt(np.mean(e0**2)*np.mean(db**2))+np.mean(db**2)+1e-12, scenario=sid, method=method)
                        for h, dbi in zip(hashes, db): checks.close("saved_delta_b", delta_by[(sid, h, method)]["delta_b"], dbi, atol=1e-12)
    counts = {}
    for method in METHODS:
        subset = [r for r in audited_rows if r["method"] == method]
        total = sum(r["joint_quality"] for r in subset); per_n = {}
        for n in (100, 300):
            per_n[str(n)] = sum(r["joint_quality"] for r in subset if original_by[(r["scenario_id"], r["replicate"])]["scenario"]["n"] == n)
        required = 54 if method == "RE4-ORACLE-W" else 57
        counts[method] = {"joint_quality": total, "per_n": per_n, "KKT_passed": sum(r["KKT_passed"] for r in subset),
                          "audit_complete": sum(r["audit_complete"] for r in subset), "budget_passed": sum(r["budget_passed"] for r in subset)}
        g = gate["numerical_gate"][method]
        checks.check("gate_count_independent", g["planned"] == 60 and g["joint_quality"] == total and g["per_n"] == per_n and
            g["status"] == ("supported" if total >= required and min(per_n.values()) >= 27 else "failed"), method=method)
    alerts = [r for r in audited_rows if r.get("delta_Q") is not None and r["delta_Q"] > max(1e-10,
        1e-8*max(1., abs(original_by[(r["scenario_id"], r["replicate"])]["fits"][r["method"]]["objective"])))]
    checks.check("objective_alarms_independent", len(alerts) == gate["same_objective_Q_worsening_alarms"])
    scores = [r for (sid, method, kind), r in recomputed_comparisons.items() if method == "S2-ORACLE-W" and kind == "repaired_vs_repaired_B1"]
    screen = len(scores) == 2 and all(r.get("MAE_ratio") is not None and r.get("MAE_difference_CI95") is not None for r in scores) and any(r["MAE_ratio"] <= .9 and r["MAE_difference_CI95"][1] < 0 for r in scores) and all(r["MAE_ratio"] <= 1.1 for r in scores)
    checks.check("statistical_screen_independent", bool(screen) == gate["statistical_screen"])
    protection_alarms = []
    for sid in sorted(boot):
        value = recomputed_comparisons.get((sid, "S2-ORACLE-W", "new_minus_old_same_method"))
        if value is None or value["MAE_difference"] > .03 or value["MAE_difference"] > .1*value["old_MAE"] or value["MSE_difference"] > .1*value["old_MSE"]:
            protection_alarms.append(sid)
    checks.check("statistical_protection_independent", sorted(protection_alarms) == sorted(gate["statistical_protection_alarms"]))
    required_methods = ("B1", "N1", "B3", "S2-ORACLE-W", "RE4-ORACLE-W")
    numerical = all(counts[m]["joint_quality"] >= (54 if m == "RE4-ORACLE-W" else 57) and min(counts[m]["per_n"].values()) >= 27 for m in required_methods)
    admitted = bool(numerical and screen and not protection_alarms and not alerts)
    checks.check("final_admission_independent", admitted == gate["R3_R5_admitted"] and (gate["status"] == "supported") == admitted)
    checks.check("no_unauthorized_expansion", gate["new_graphs"] == 0 and gate["S2d_admitted"] is False and
                 gate["S2d"] == "not_authorized" and gate["S2e"] == "not_authorized")
    checks.check("closed_run_preserved", sha(run/"artifact_manifest.json") == artifact_before)
    for rel, digest in artifacts.items(): checks.check("closed_artifact_preserved_after_audit", sha(run/rel) == digest, file=rel)
    original_root = Path(plan["inputs"][0]["path"]).parents[6]
    original_hashes = read(root/"reports/stage4/s2r/r0_summary.json")["old_evidence_preservation"]
    for rel, digest in original_hashes.items(): checks.check("old_evidence_unchanged_after_R2", sha(original_root/rel) == digest, file=rel)
    transitions = []
    for n in (100, 300):
        for method in METHODS:
            group = [r for r in audited_rows if r["n"] == n and r["method"] == method]
            transitions.append({"n": n, "method": method, "planned": 30,
                "old_pass_new_pass": sum(r["old_KKT_passed"] and r["KKT_passed"] for r in group),
                "old_pass_new_fail": sum(r["old_KKT_passed"] and not r["KKT_passed"] for r in group),
                "old_fail_new_pass": sum(not r["old_KKT_passed"] and r["KKT_passed"] for r in group),
                "old_fail_new_fail": sum(not r["old_KKT_passed"] and not r["KKT_passed"] for r in group),
                "selected_fail_with_tied_pass": sum(bool(r["chosen_failed_despite_tied_pass"]) for r in group)})
    failures = [r for r in checks.rows if not r["passed"]]
    summary = {"status": "passed" if not failures else "failed", "source_sha256": source, "config_hash": config_hash,
        "run": str(run), "main_fits": len(audited_rows), "mechanism_fits": len(mechanism_audits),
        "checks": len(checks.rows), "failed_checks": len(failures), "max_absolute_errors": dict(checks.maxima),
        "counts": counts, "R2_admission_reproduced": admitted, "R2_status": gate["status"],
        "objective_worsening_alerts": len(alerts), "selected_failed_despite_tied_pass": sum(bool(r["chosen_failed_despite_tied_pass"]) for r in audited_rows),
        "failed_selected_with_passing_evaluated_tie_outside_pool": sum(not r["KKT_passed"] and bool(r.get("evaluated_tied_pass_omitted_from_final_pool")) for r in audited_rows),
        "mechanism_KKT_counts": {route: sum(bool(r.get("KKT_passed")) for r in mechanism_audits if r["route"] == route) for route in ROUTES},
        "REF_more_than_rounding_lower_Q_than_main": sum(r.get("delta_Q_vs_main", 0.) < -1e-8 for r in mechanism_audits if r["route"] == "REF"),
        "alternate_actual_algorithms": dict(Counter(r.get("actual_algorithm") for r in mechanism_audits if r["route"] == "alternate_path")),
        "alternate_fits_entering_GN_or_projected_fallback": sum(r["bounded_GN_trials"] > 0 or r["projected_Armijo_trials"] > 0 for r in mechanism_audits if r["route"] == "alternate_path"),
        "pure_GN_independent_algorithm_comparison": "not_run_alternate_is_TRF_plus_conditional_GN_projection",
        "independent_Q64_population_calls": pop_calls, "new_optimization_calls": 0, "new_simulated_graphs": 0,
        "independent_population_cost_scope": "separate_postfit_audit_not_deployment_budget", "wall_seconds": time.monotonic()-started,
        "no_global_optimum_certificate": True, "historical_conditional_fixed_CAL_CI": True,
        "input_artifact_manifest_sha256": artifact_before, "audit_script_sha256": sha(__file__)}
    csvsave(output/"checks.csv", checks.rows); csvsave(output/"main_fit_audit.csv", audited_rows)
    csvsave(output/"mechanism_fit_audit.csv", mechanism_audits); csvsave(output/"objective_alerts.csv", alerts)
    csvsave(output/"KKT_transitions.csv", transitions)
    save(output/"audit_summary.json", summary); save(output/"failed_checks.json", failures)
    table = "\n".join(f"| {m} | 60 | {counts[m]['KKT_passed']} | {counts[m]['audit_complete']} | {counts[m]['budget_passed']} | {counts[m]['joint_quality']} |" for m in METHODS)
    (output/"audit_report.md").write_text(
        "# S2r R2 独立闭合审计\n\n"
        f"审计状态：**{summary['status']}**。{summary['checks']} 项检查，{summary['failed_checks']} 项失败。"
        f"冻结数值源 `{source}`；60 张历史图、360 个主拟合与 80 个额外机制诊断分别计数。"
        "本审计没有优化或模拟，原始结果和原 Gate C 保持原字节。\n\n"
        "| 方法 | 计划 | KKT通过 | 双阶审计完成 | 严格预算合规 | 联合质量 |\n"
        "| :-- | --: | --: | --: | --: | --: |\n" + table + "\n\n"
        f"独立复现 R2 判定：**{gate['status']}**；R3–R5 准入为 `{admitted}`。"
        f"同目标 Q 恶化警报 {len(alerts)} 个；选中失败但存在同目标 tie 内通过候选 {summary['selected_failed_despite_tied_pass']} 个。"
        "原中心 tie 规则按全部已保存候选复核，没有按 KKT 或真实风险删除旧候选。"
        "旧→新 KKT 转移保存在 KKT_transitions.csv；目标警报和机制数值差分别保存。\n\n"
        "统计量由估计值与事后 EVAL 标签独立重算。所有合法 KKT 失败保留；缺失结果使用完整计划分母与公开 b 盒损失端点。"
        "配对区间使用已保存的每场景 2000×30 整图索引，并核对冻结种子、图哈希顺序、MAE/MSE 差和位移恒等式。"
        "B0 的新格式 KKT/审计/预算为 NA。历史重跑及条件于原 CAL 的描述性区间不构成独立统计确认。\n\n"
        f"额外 Q64 同点复评 {pop_calls} 次，单列为独立审计成本，没有改变任何部署输出或主预算。"
        "REF 的 20 个高预算诊断单列，首个起点由公开网格和观测矩确定；两种旧点精修使用旧 Q128 点、固定或旧剩余预算。"
        "alternate_path 实际为共享 TRF 后条件触发 GN/投影的 R-HYBRID，不是纯 GN 独立算法对照；纯 GN 对照未运行。"
        "这些诊断只揭示同一固定目标的经验数值差，不认证全局最优、理想积分或参数误差界。\n",
        encoding="utf-8")
    save(output/"audit_artifact_manifest.json", {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "audit_artifact_manifest.json" and "__pycache__" not in p.parts})
    print(json.dumps(plain(summary), indent=2), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__": raise SystemExit(main())
