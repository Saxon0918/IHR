"""Frozen S2b deterministic geometry controller; no random study graphs.

Point checkpoints retain complete population arrays and numerical candidates.
Only source/config/input-identical, checksum-valid checkpoints are reused.
Finite searches never certify injectivity or global optimization. Gate B uses
the declared strong-scene mask and candidate accessibility, not tie-selected
point-estimate error. Gate A is a separate launcher prerequisite.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import Counter
import csv
import gzip
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import platform
import resource
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

from .io import content_hash, dumps, jsonable, sha256_file, write_json
from .stage4_s2_bank import validate_public_config, public_bounds
from .stage4_s2_population import (MOMENT_SETS, SCALES, alpha_for_background_a,
    background_mean, moment_marks, population_selected_moments)
from .stage4_s2_geometry import (absence_feasibility_bounds, eliminated_jacobian,
    two_absence_inequalities, true_weighted_triangle_response, uniform_two_moment_inverse)
from .stage4_s2_solver import (PopulationBudget, public_start_grid,
    solve_box_minimum_distance, solve_ext3_profile)
from .stage4_weighted_triangles import population_weighted_triangle_moment


METHODS = ("RE3", "EXT3-C10", "EXT5-C10")
OFF_GRID = ((3.1, .49, .37), (6.7, 1.69, 1.3), (4.3, .09, .65), (7.1, 3.61, 2.7))
GATE_RULE = {
    "mask": {"n": [100, 300], "a": 5., "tau": 1.5, "b": [0., 1.], "point_kind": "grid"},
    "parameter_access_tolerance_c_v_b": [1e-4, 1e-4, 1e-5],
    "moment_equivalence_scaled_inf_tolerance": 1e-5,
    "verified_quadrature_order": 128, "b_separation": .25,
    "required_points_per_candidate": 4, "candidate_sets": ["EXT3-C10", "EXT5-C10"],
    "uses_returned_estimate_tie_error": False, "is_global_identification_claim": False,
}
_WORKER_THREADS = None


def geometry_plan():
    """The immutable 288 grid + 8 off-grid + 16 finite-box-corner tasks."""
    rows = []
    for n, a, tau, b in product((100, 300), (2., 5., 9.), (0., .5, 1., 1.5, 2., 2.5),
                                (0., .03, .1, .25, .5, 1., 2., 4.)):
        rows.append({"n": n, "a": a, "v": tau * tau, "tau": tau, "b": b, "kind": "grid",
                     "G1": True, "G2": a == 5 and tau in (0., .5, 1.5) and b in (0., .1, 1., 2.),
                     "G5": a in (2., 9.) and (b >= 2 or tau == 2.5), "source": "frozen_S2b_tensor_grid"})
    for n in (100, 300):
        for a, v, b in OFF_GRID:
            rows.append({"n": n, "a": a, "v": v, "tau": math.sqrt(v), "b": b, "kind": "off_grid",
                         "G1": True, "G2": False, "G5": False, "source": "predeclared_off_grid_no_exact_lookup"})
        for c, v, b in product((-8., 5.), (0., 6.25), (0., 4.)):
            rows.append({"n": n, "c": c, "v": v, "tau": math.sqrt(v), "b": b, "kind": "box_corner",
                         "G1": False, "G2": False, "G5": True, "source": "predeclared_finite_box_corners"})
    for row in rows:
        row["point_id"] = content_hash(row)[:20]
    return rows


def _write_gzip(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(gzip.compress(dumps(payload).encode(), mtime=0))
    temporary.replace(path)


def _read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def _checkpoint_identity(task, config_hash, source_hash, grid_hash):
    return {"source_sha256": source_hash, "config_hash": config_hash,
            "input_hash": content_hash({"point": task, "public_start_grid_hash": grid_hash,
                                         "orders": [64, 128], "methods": METHODS, "gate_rule": GATE_RULE})}


def load_point_checkpoint(path, identity):
    """Reject stale/corrupt checkpoints; never quietly overwrite evidence."""
    record = _read_gzip(path)
    if record.get("identity") != identity:
        raise ValueError("geometry checkpoint source/config/input identity mismatch")
    if content_hash(record.get("payload")) != record.get("payload_sha256"):
        raise ValueError("geometry checkpoint payload checksum mismatch")
    return record["payload"]


def _save_point(path, identity, payload):
    if Path(path).exists():
        raise FileExistsError("existing point evidence cannot be overwritten")
    _write_gzip(path, {"identity": identity, "payload_sha256": content_hash(payload), "payload": payload})


def _worker_init():
    global _WORKER_THREADS
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    _WORKER_THREADS = threadpool_limits(limits=1)


def _spectrum(jacobian):
    singular = np.linalg.svd(jacobian, compute_uv=False)
    return {"singular_values": singular, "condition_number": float(singular[0] / singular[-1]) if singular[-1] else None,
            "right_singular_vectors": np.linalg.svd(jacobian, full_matrices=False)[2],
            "coordinates": ["c", "v", "b"], "whitening": "fixed_public_moment_scales_only"}


def inversion_diagnostic(fit, theta, observed_all9, moment_set):
    """Evaluate all discovered candidates, including candidates not returned."""
    ix = list(MOMENT_SETS[moment_set])
    observed, scale = np.asarray(observed_all9)[ix], SCALES[ix]
    theta = np.asarray(theta, float)
    tolerance = np.asarray(GATE_RULE["parameter_access_tolerance_c_v_b"])
    candidates = []
    for candidate in fit.get("candidates", []):
        point = np.asarray(candidate.get("theta"), float)
        values = np.asarray(candidate.get("values"), float)
        if point.shape != (3,) or values.shape != observed.shape or not np.isfinite(point).all() or not np.isfinite(values).all():
            continue
        error = point - theta
        residual = float(np.max(np.abs(values - observed) / scale))
        verified = candidate.get("Q") == GATE_RULE["verified_quadrature_order"]
        equivalent = verified and residual <= GATE_RULE["moment_equivalence_scaled_inf_tolerance"]
        candidates.append({"theta": point, "parameter_error": error, "scaled_moment_residual_inf": residual,
                           "verified_Q128": verified, "equivalent": equivalent,
                           "accessible": bool(equivalent and np.all(np.abs(error) <= tolerance)),
                           "source": candidate.get("source"), "Q": candidate.get("Q")})
    collisions = [dict(row, comparison="verified_candidate_vs_true_population_root") for row in candidates
                  if row["equivalent"] and abs(row["theta"][2] - theta[2]) >= GATE_RULE["b_separation"]]
    for first, second in combinations([row for row in candidates if row["equivalent"]], 2):
        if abs(first["theta"][2] - second["theta"][2]) >= GATE_RULE["b_separation"]:
            collisions.append({"comparison": "two_verified_discovered_candidates", "first": first, "second": second})
    estimate = fit.get("theta")
    error = np.asarray(estimate, float) - theta if estimate is not None else None
    nearest = min(candidates, key=lambda row: np.max(np.abs(row["parameter_error"]) / tolerance)) if candidates else None
    return {"moment_set": moment_set, "fit_status": fit.get("status"), "legal_output": bool(fit.get("legal_output")),
            "true_root_accessible": any(row["accessible"] for row in candidates),
            "candidate_diagnostics": candidates, "nearest_discovered_candidate": nearest,
            "separated_numerically_equivalent_candidates": collisions,
            "has_separated_numerical_root": bool(collisions), "returned_parameter_error": error,
            "returned_b_absolute_error": abs(float(error[2])) if error is not None else None,
            "gate_rule": GATE_RULE, "global_certified": False}


def _fixed_background_scan(point, theta, cfg, phase_deadline):
    """G2 fixed-background C10 and true-mass response; independent call budget."""
    remaining = phase_deadline - time.monotonic()
    if remaining <= 0:
        return {"status": "not_run", "reason": "phase_wall_budget", "rows": [], "planned_rows": 41}
    local = {**cfg, "time_limit": min(cfg["time_limit"], remaining)}
    budget = PopulationBudget(point["n"], local)
    m = moment_marks(point["n"])["C10"]
    # This coefficient has no b dependence. Computing it at b=0 is a
    # fixed-background population identity, not a weight for a target graph.
    budget.check(new_call=True)
    budget.population_calls += 1
    budget.calls_by_order[64] = 1
    budget.calls_by_set["C10_true_retention_coefficient"] = 1
    retention = population_weighted_triangle_moment(point["n"], theta[0] - math.log(point["n"] - 1),
        math.sqrt(theta[1]), 0., m, quadrature_order=64)["true_retention_coefficient"]
    rows, stop = [], None
    for b in np.linspace(0., 4., 41):
        if b > math.comb(point["n"] - 1, 2):
            rows.append({"b": float(b), "status": "outside_model_domain"})
            continue
        try:
            pop = budget.evaluate([theta[0], theta[1], b], "EXT3-C10", 64)
            true = true_weighted_triangle_response(point["n"], m, float(b), retention)
            rows.append({"b": float(b), "status": "evaluated", "C10": float(pop["values"][2]),
                         "C10_b_at_fixed_background": float(pop["jacobian"][2, 2]),
                         "true_C10": true["true_mass"], "true_C10_derivative": true["derivative"],
                         "true_C10_peak_b": true["peak_b"], "F": true["F"], "Q": 64})
        except TimeoutError as exc:
            stop = str(exc)
            break
    return {"status": "completed" if len(rows) == 41 else "partial", "rows": rows, "planned_rows": 41,
            "not_run_rows": 41 - len(rows), "stop_reason": stop, "m": m,
            "background_integral": retention, "resources": budget.resources(),
            "total_C_monotonicity_claim": False}


def _point_worker(task, cfg, starts, phase_deadline):
    started = time.monotonic()
    out = {"point": task, "status": "pending", "population": None, "fits": {}, "inversions": {},
           "G2": None, "new_random_graphs": 0, "errors": [], "global_certified": False}
    try:
        n, v, b = task["n"], task["v"], task["b"]
        c = task.get("c")
        if c is None:
            c = alpha_for_background_a(n, task["a"], v, Q=128) + math.log(n - 1)
        theta = np.array([c, v, b], float)
        a = task.get("a", background_mean(n, c, v, Q=128))
        lower, upper = public_bounds(n, cfg)
        in_box = bool(np.all(theta >= lower) and np.all(theta <= upper))
        out.update(theta=theta, a=a, in_public_box=in_box)
        if time.monotonic() >= phase_deadline:
            out["status"] = "not_run"
            out["stop_reason"] = "phase_wall_budget"
            return out
        pop64 = population_selected_moments(n, theta, "ALL9", Q=64, jacobian=True)
        pop128 = population_selected_moments(n, theta, "ALL9", Q=128, jacobian=True)
        g64, g128 = np.asarray(pop64["values"]), np.asarray(pop128["values"])
        j64, j128 = np.asarray(pop64["jacobian"]), np.asarray(pop128["jacobian"])
        marks = moment_marks(n)
        feasibility = absence_feasibility_bounds(n, float(g128[0]), {marks["A10"]: float(g128[4]), marks["A30"]: float(g128[5])})
        dual = (two_absence_inequalities(n, marks["A10"], marks["A30"], float(g128[4]), float(g128[5]), b)
                if 1 <= marks["A10"] < marks["A30"] else {"status": "redundant_marks"})
        spectra, eliminations = {}, {}
        for name in METHODS:
            ix = list(MOMENT_SETS[name])
            spectra[name] = _spectrum(j128[ix] / SCALES[ix, None])
        eliminations["EXT3-C10"] = eliminated_jacobian(j128[[0, 4, 7]])
        eliminations["EXT5-C10"] = eliminated_jacobian(j128[[0, 4, 5, 2, 7]], a_row=1, c_row=4)
        peak = true_weighted_triangle_response(n, marks["C10"], b)
        out["population"] = {"values_Q64": g64, "values_Q128": g128, "jacobian_Q64": j64,
            "jacobian_Q128": j128, "scales": SCALES, "marks": marks, "feasibility": feasibility,
            "two_absence": dual, "spectra": spectra, "elimination": eliminations,
            "scaled_moment_delta_inf": float(np.max(np.abs(g128 - g64) / SCALES)),
            "scaled_jacobian_delta_inf": float(np.max(np.abs(j128 - j64) / SCALES[:, None])),
            "true_C10_peak": {key: peak[key] for key in ("F", "peak_b", "fixed_background_only")},
            "reference_population_calls": 2}
        if task["G1"]:
            for name in METHODS:
                if not in_box:
                    fit = {"status": "not_run_outside_public_box", "legal_output": False, "candidates": []}
                elif time.monotonic() >= phase_deadline:
                    fit = {"status": "not_run_phase_wall_budget", "legal_output": False, "candidates": []}
                else:
                    local = {**cfg, "time_limit": min(cfg["time_limit"], max(.001, phase_deadline - time.monotonic()))}
                    try:
                        fit = (solve_ext3_profile(n, g128, local, start_grid=starts) if name == "EXT3-C10" else
                               solve_box_minimum_distance(n, g128, name, public_config=local, start_grid=starts))
                    except Exception as exc:
                        fit = {"status": "failed", "legal_output": False, "candidates": [],
                               "error": str(exc), "traceback": traceback.format_exc()}
                out["fits"][name] = fit
                out["inversions"][name] = inversion_diagnostic(fit, theta, g128, name)
        if task["G2"]:
            out["G2"] = {"exact_profile": out["fits"].get("EXT3-C10", {}).get("exact_profile"),
                         "fixed_background": _fixed_background_scan(task, theta, cfg, phase_deadline)}
        out["status"] = "completed" if all(not fit.get("status", "").startswith("not_run") for fit in out["fits"].values()) else "partial"
    except Exception as exc:
        out.update(status="failed", errors=[{"reason": str(exc), "traceback": traceback.format_exc()}])
    finally:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["resources"] = {"wall_seconds": time.monotonic() - started,
            "worker_lifetime_peak_rss_bytes": int(peak if platform.system() == "Darwin" else peak * 1024),
            "memory_scope": "worker_lifetime_maxrss_excludes_children", "native_threads": 1}
    return out


def near_collision_rows(records):
    """Finite grid pair search and saved Q128 reevaluation, within each n."""
    rows = []
    for n in (100, 300):
        grid = [r for r in records if r["point"]["kind"] == "grid" and r["point"]["n"] == n
                and r.get("in_public_box", False) and r.get("population") is not None]
        grid.sort(key=lambda record: record["point"]["point_id"])
        for name in METHODS:
            ix = list(MOMENT_SETS[name])
            for separation in (.1, .25, .5):
                eligible = []
                for first, second in combinations(grid, 2):
                    if abs(first["theta"][2] - second["theta"][2]) < separation:
                        continue
                    g1, g2 = first["population"], second["population"]
                    d64 = np.linalg.norm((np.asarray(g1["values_Q64"])[ix] - np.asarray(g2["values_Q64"])[ix]) / SCALES[ix])
                    eligible.append((float(d64), first["point"]["point_id"], second["point"]["point_id"], first, second))
                eligible.sort(key=lambda row: row[:3])
                for rank, (distance, id1, id2, first, second) in enumerate(eligible[:3], 1):
                    d128 = np.linalg.norm((np.asarray(first["population"]["values_Q128"])[ix] -
                                          np.asarray(second["population"]["values_Q128"])[ix]) / SCALES[ix])
                    rows.append({"n": n, "moment_set": name, "required_b_separation": separation, "rank_Q64": rank,
                        "first_point_id": id1, "second_point_id": id2, "first_theta": first["theta"], "second_theta": second["theta"],
                        "distance_Q64": distance, "distance_Q128": float(d128), "eligible_grid_pairs": len(eligible),
                        "metric": "fixed_public_scaled_Euclidean_W0_identity", "continuous_refinement": "not_run",
                        "Q128_reevaluated": True, "global_injectivity_claim": False, "graph_distribution_equality_claim": False})
                if not eligible:
                    rows.append({"n": n, "moment_set": name, "required_b_separation": separation,
                                 "status": "not_run_no_eligible_completed_grid_pairs", "eligible_grid_pairs": 0,
                                 "global_injectivity_claim": False})
    return rows


def gate_B_decision(records):
    """Gate on the four strong population anchors and all their candidates."""
    main = [r for r in records if r["point"]["kind"] == "grid" and r["point"].get("a") == 5.
            and r["point"].get("tau") == 1.5 and r["point"]["b"] in (0., 1.)]
    main.sort(key=lambda record: (record["point"]["n"], record["point"]["b"]))
    candidates = {}
    for name in GATE_RULE["candidate_sets"]:
        diagnostics = []
        for record in main:
            inv = record.get("inversions", {}).get(name, {})
            population = record.get("population") or {}
            diagnostics.append({"point_id": record["point"]["point_id"], "n": record["point"]["n"],
                "b": record["point"]["b"], "accessible": bool(inv.get("true_root_accessible")),
                "separated_numerical_root": bool(inv.get("has_separated_numerical_root")),
                "population_Q64_Q128_ok": population.get("scaled_moment_delta_inf", math.inf) <= 1e-5,
                "fit_status": inv.get("fit_status", "not_run")})
        complete = len(diagnostics) == GATE_RULE["required_points_per_candidate"]
        supported = complete and all(d["accessible"] and not d["separated_numerical_root"] and d["population_Q64_Q128_ok"] for d in diagnostics)
        candidates[name] = {"status": "supported" if supported else "needs_review", "pause_candidate": not supported,
                            "points": diagnostics, "required_points": 4, "defined_points": len(diagnostics)}
    return {"gate_B": "supported" if all(c["status"] == "supported" for c in candidates.values()) else "needs_review",
            "per_candidate": candidates, "rule": GATE_RULE, "Gate_A_dependency": "launcher_enforced_separately",
            "uses_returned_estimate_tie_error": False, "global_identification_claim": False}


def _history_directory(root, config):
    explicit = config.get("history_s1_directory", config.get("history_root"))
    if explicit is not None:
        directory = Path(explicit)
        return directory if directory.is_absolute() else Path(root) / directory
    manifest = json.loads((Path(root) / "reports/stage4/s1/results_manifest.json").read_text())
    runs = {entry["run_id"] for entry in manifest["experiments"]
            if entry.get("experiment") == "s1b_covariance" and entry.get("status") == "completed"}
    if len(runs) != 1:
        raise ValueError("historical S1b completed run is not unique")
    return Path(root) / next(iter(runs))


def historical_feasibility(root, config):
    """First20 of each of the12 fixed S1 EVAL scenes; no refitting or simulation."""
    directory = _history_directory(root, config)
    plan = json.loads((directory / "core_plan.json").read_text())
    rows, sources = [], []
    for entry in sorted(plan.values(), key=lambda e: (e["scenario"]["n"], e["scenario"]["tau"], e["scenario"]["b"])):
        scene = entry["scenario"]
        if scene["n"] not in (100, 300) or scene["tau"] not in (0., .5, 1.5) or scene["b"] not in (0., 1.):
            continue
        series = directory / entry["evaluation"]["directory"]
        manifest = json.loads((series / "series_manifest.json").read_text())
        matrix = series / "matrix.npz"
        if manifest.get("role") != "EVAL" or sha256_file(matrix) != manifest["matrix_sha256"]:
            raise ValueError("historical EVAL matrix role/checksum mismatch")
        with np.load(matrix, allow_pickle=False) as data:
            X = data["X"][:20].copy()
            graph_hashes = data["graph_hashes"][:20].tolist() if "graph_hashes" in data else [None] * len(X)
        if X.shape != (20, 9):
            raise ValueError("historical scene does not contain the declared first20 nine-moment rows")
        n = scene["n"]
        marks = moment_marks(n)
        sources.append({"scenario_id": scene.get("id"), "relative_series": str(series.relative_to(Path(root))),
                        "matrix_sha256": manifest["matrix_sha256"], "role": "historical_S1_EVAL", "prefix": 20})
        for replicate, (x, graph_hash) in enumerate(zip(X, graph_hashes)):
            feasible = absence_feasibility_bounds(n, float(x[0]), {marks["A10"]: float(x[4]), marks["A30"]: float(x[5])})
            uniform = uniform_two_moment_inverse(n, float(x[0]), float(x[4]), marks["A10"])
            rows.append({"n": n, "tau": scene["tau"], "b_evaluation_label": scene["b"], "replicate": replicate,
                "scenario_id": scene.get("id"), "graph_hash": graph_hash, "mu": float(x[0]), "A10": float(x[4]), "A30": float(x[5]),
                "necessary_status": feasible["status"], "necessary_violation": not feasible["feasible_necessary"],
                "violations": feasible["violations"], "exact_mean_absence_b_upper": feasible["b_upper"],
                "uniform_inverse_status": uniform["status"], "uniform_inverse_b": uniform.get("b"),
                "empty_or_complete_mean": bool(x[0] == 0 or x[0] == n - 1),
                "bound_near_zero": bool(feasible.get("b_upper") is not None and feasible["b_upper"] <= 1e-8),
                "refitted": False, "new_independent_graph": False, "role": "historical_S1_EVAL_diagnostic"})
    return rows, {"status": "completed" if len(rows) == 240 else "incomplete", "planned": 240,
                  "defined": len(rows), "sources": sources, "new_graphs": 0, "refits": 0}


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["status"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: dumps(value) if isinstance(value, (dict, list, tuple, np.ndarray)) else jsonable(value)
                             for key, value in row.items()})


def _tables(records, plan):
    indexed = {record["point"]["point_id"]: record for record in records}
    population_rows, inversion_rows, profiles = [], [], []
    for point in plan:
        record = indexed.get(point["point_id"])
        base = {"point_id": point["point_id"], "n": point["n"], "kind": point["kind"], "source": point["source"],
                "a": point.get("a"), "tau": point["tau"], "v": point["v"], "b": point["b"], "G5_stress": point["G5"]}
        pop = record.get("population") if record else None
        population_rows.append({**base, "status": record["status"] if record else "not_run_phase_wall_budget",
            "c": record.get("theta", [None])[0] if record else point.get("c"),
            "a": record.get("a", point.get("a")) if record else point.get("a"),
            "in_public_box": record.get("in_public_box") if record else None,
            "population": pop, "values_Q64": pop.get("values_Q64") if pop else None,
            "values_Q128": pop.get("values_Q128") if pop else None,
            "scaled_moment_delta_inf": pop.get("scaled_moment_delta_inf") if pop else None,
            "feasibility_status": pop.get("feasibility", {}).get("status") if pop else None,
            "EXT3_profile_derivative": pop.get("elimination", {}).get("EXT3-C10", {}).get("profile_derivative") if pop else None,
            "resources": record.get("resources") if record else None})
        if point["G1"]:
            for method in METHODS:
                diagnostic = record.get("inversions", {}).get(method, {}) if record else {}
                fit = record.get("fits", {}).get(method, {}) if record else {}
                inversion_rows.append({**base, "method": method, "status": fit.get("status", "not_run"),
                    "legal_output": bool(fit.get("legal_output")), "estimate": fit.get("estimate"),
                    "true_root_accessible": diagnostic.get("true_root_accessible", False),
                    "separated_numerical_root": diagnostic.get("has_separated_numerical_root", False),
                    "returned_parameter_error": diagnostic.get("returned_parameter_error"),
                    "returned_b_absolute_error": diagnostic.get("returned_b_absolute_error"),
                    "nearest_candidate": diagnostic.get("nearest_discovered_candidate"),
                    "quadrature_audit": fit.get("quadrature_audit"), "kkt": fit.get("kkt"),
                    "resources": fit.get("resources"), "global_certified": False})
        if point["G2"]:
            profiles.append({**base, "status": "defined" if record and record.get("G2") else "not_run",
                             "profile": record.get("G2") if record else None})
    return population_rows, inversion_rows, profiles


def run_geometry(root, directory, config, version):
    """Execute the frozen deterministic S2b plan, with <=4 numerical workers.

    This function is deliberately not invoked on import. The launcher enforces
    source freeze and Gate A before calling it. A phase-wall limit is the only
    admission criterion; no loss/performance value affects scheduling.
    """
    root, directory = Path(root), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg = validate_public_config(config.get("public_solver_config", config.get("public_solver", config.get("public_config"))))
    workers = int(config.get("workers", config.get("geometry_workers", 4)))
    wall_limit = float(config.get("phase_wall_budget_seconds", config.get("wall_budget_seconds", 14400.)))
    if not 1 <= workers <= 4 or not math.isfinite(wall_limit) or wall_limit <= 0:
        raise ValueError("geometry uses1..4 workers and a finite positive phase budget")
    source_hash = version.get("source_sha256", content_hash(version))
    config_hash = content_hash(config)
    state_path = directory / "geometry_controller_state.json"
    identity = {"source_sha256": source_hash, "config_hash": config_hash}
    prior_elapsed = 0.
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("identity") != identity:
            raise ValueError("geometry controller source/config changed; preserve old run")
        prior_elapsed = float(state["elapsed_seconds"])
    started = time.monotonic()
    deadline = started + max(0., wall_limit - prior_elapsed)
    plan = geometry_plan()
    write_json(directory / "geometry_plan.json", {"identity": identity, "points": plan, "gate_rule": GATE_RULE,
        "planned_counts": {"grid": 288, "off_grid": 8, "box_corners": 16, "population_inversions": 888,
                           "main_profiles": 24, "historical_rows": 240, "new_random_graphs": 0}})
    start_grids, grid_hashes, startup = {}, {}, []
    records, checkpoint_index = [], []

    def save_state():
        write_json(state_path, {"identity": identity, "elapsed_seconds": prior_elapsed + time.monotonic() - started,
            "phase_wall_budget_seconds": wall_limit, "completed_point_checkpoints": len(records),
            "admission_rule": "fixed_lexicographic_tasks_and_remaining_wall_only"})

    with threadpool_limits(limits=1):
        for n in sorted({point["n"] for point in plan}):
            if time.monotonic() >= deadline:
                break
            path = directory / f"public_start_grid_n{n}.json.gz"
            grid_identity = {**identity, "input_hash": content_hash({"n": n, "public_solver_config": cfg, "role": "public_start_grid"})}
            before = time.monotonic()
            if path.exists():
                payload = load_point_checkpoint(path, grid_identity)
                rows, reused = payload["rows"], True
            else:
                rows, reused = public_start_grid(n, cfg), False
                _save_point(path, grid_identity, {"rows": rows, "n": n, "wall_seconds": time.monotonic() - before,
                                                 "independent_simulated_graphs": 0})
            start_grids[n], grid_hashes[n] = rows, content_hash(rows)
            startup.append({"n": n, "rows": len(rows), "wall_seconds_this_invocation": time.monotonic() - before,
                            "reused": reused, "sha256": sha256_file(path), "role": "one_time_public_initialization"})
            save_state()
        pending = []
        for point in plan:
            if point["n"] not in start_grids:
                continue
            path = directory / "points" / (point["point_id"] + ".json.gz")
            point_identity = _checkpoint_identity(point, config_hash, source_hash, grid_hashes[point["n"]])
            if path.exists():
                records.append(load_point_checkpoint(path, point_identity))
                checkpoint_index.append({"path": str(path.relative_to(directory)), "sha256": sha256_file(path), "reused": True})
            else:
                pending.append((point, path, point_identity))
        if workers == 1:
            for point, path, point_identity in pending:
                if time.monotonic() >= deadline:
                    break
                record = _point_worker(point, cfg, start_grids[point["n"]], deadline)
                _save_point(path, point_identity, record)
                records.append(record)
                checkpoint_index.append({"path": str(path.relative_to(directory)), "sha256": sha256_file(path), "reused": False})
                save_state()
        elif pending and time.monotonic() < deadline:
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
                active, cursor = {}, 0
                while active or cursor < len(pending):
                    while cursor < len(pending) and len(active) < workers and time.monotonic() < deadline:
                        point, path, point_identity = pending[cursor]
                        cursor += 1
                        future = pool.submit(_point_worker, point, cfg, start_grids[point["n"]], deadline)
                        active[future] = (point, path, point_identity)
                    if not active:
                        break
                    done, _ = wait(active, timeout=1., return_when=FIRST_COMPLETED)
                    if not done:
                        save_state()
                        continue
                    for future in done:
                        point, path, point_identity = active.pop(future)
                        try:
                            record = future.result()
                        except Exception as exc:
                            record = {"point": point, "status": "failed", "population": None,
                                      "fits": {}, "inversions": {}, "errors": [{"reason": str(exc), "traceback": traceback.format_exc()}]}
                        _save_point(path, point_identity, record)
                        records.append(record)
                        checkpoint_index.append({"path": str(path.relative_to(directory)), "sha256": sha256_file(path), "reused": False})
                        save_state()
        try:
            historical_rows, history = historical_feasibility(root, config)
        except Exception as exc:
            historical_rows, history = [], {"status": "failed", "planned": 240, "defined": 0,
                                           "reason": str(exc), "traceback": traceback.format_exc(), "new_graphs": 0}
    population_rows, inversion_rows, profiles = _tables(records, plan)
    collisions = near_collision_rows(records)
    _csv(directory / "geometry_grid.csv", population_rows)
    _csv(directory / "population_inversion.csv", inversion_rows)
    _write_gzip(directory / "profile_branches.json.gz", {"planned": 24, "rows": profiles, "global_certified": False})
    _csv(directory / "near_collisions.csv", collisions)
    _csv(directory / "historical_feasibility.csv", historical_rows)
    checkpoint_index.sort(key=lambda row: row["path"])
    write_json(directory / "geometry_checkpoints.json", {"identity": identity, "checkpoints": checkpoint_index})
    gate = gate_B_decision(records)
    summary = {"status": "completed" if len(records) == len(plan) and history.get("defined") == 240 else "partial",
        "source_sha256": source_hash, "config_hash": config_hash, "scope": "S2b_deterministic_and_historical_only",
        "planned": {"grid": 288, "off_grid": 8, "box_corners": 16, "point_tasks": len(plan),
                    "inversions": 888, "profiles": 24, "historical_rows": 240},
        "defined": {"point_checkpoints": len(records), "population_points": sum(r.get("population") is not None for r in records),
                    "inversions": sum(bool(r.get("fits")) * len(r.get("fits", {})) for r in records),
                    "profiles": sum(r.get("G2") is not None for r in records), "historical_rows": len(historical_rows)},
        "not_run_point_tasks": len(plan) - len(records), "failed_point_tasks": sum(r["status"] == "failed" for r in records),
        "legal_inversion_outputs": sum(row["legal_output"] for row in inversion_rows),
        "not_run_inversions": sum(row["status"].startswith("not_run") for row in inversion_rows),
        "inversion_status_counts": dict(Counter(row["status"] for row in inversion_rows)),
        "point_status_counts": dict(Counter(row["status"] for row in population_rows)),
        "public_startup": startup, "historical": history, "workers": workers, "native_threads": 1,
        "phase_wall_budget_seconds": wall_limit, "phase_elapsed_seconds": prior_elapsed + time.monotonic() - started,
        "phase_budget_controls_only_resource_admission": True, "new_independent_graphs": 0, "global_certified": False,
        **gate}
    save_state()
    write_json(directory / "geometry_summary.json", summary)
    return summary
