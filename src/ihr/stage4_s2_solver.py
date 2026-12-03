"""Budgeted fixed-weight S2 minimum-distance fits in the common finite box.

TRF solves the full residual/Jacobian; empirical mean feasibility never
truncates this objective. Numerical roots, local minima, box KKT and finite
quadrature checks are reported separately. No routine certifies globality.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import math
import time

import numpy as np
from scipy.optimize import least_squares

from .stage4_s2_bank import validate_public_config, public_bounds
from .stage4_s2_population import (MOMENT_SETS, MOMENT_NAMES, SCALES,
    population_selected_moments, alpha_for_background_a, background_mean)
from .stage4_s2_geometry import profile_ext3_exact_roots
from .stage4_s2_math import box_kkt_diagnostic


class BudgetExhausted(TimeoutError):
    """A shared time/call limit, distinct from a mathematical/numerical error."""


def _canonical(moment_set):
    name = {"EXT3": "EXT3-C10", "EXT5": "EXT5-C10"}.get(moment_set, moment_set)
    if name not in MOMENT_SETS:
        raise ValueError("unknown S2 moment set")
    return name


class PopulationBudget:
    """Exact selected/Q cache and total pipeline time/population-call budget.

    Search reserves approximately six seconds/64 calls for final integration
    audit at the default budget. A fun/jac pair shares one cache entry. Cache
    keys never round parameter values. A cached ALL9 entry can supply any
    selected subset without another population evaluation.
    """
    def __init__(self, n, public_config=None, *, population_callback=None):
        self.config = validate_public_config(public_config)
        self.lower, self.upper = public_bounds(n, self.config)
        self.n = int(n)
        self.started = time.monotonic()
        self.cpu_started = time.process_time()
        self.deadline = self.started + self.config["time_limit"]
        self.max_calls = int(self.config["max_population_calls"])
        self.audit_reserved_calls = min(64, max(1, int(round(64 * self.max_calls / 300))))
        self.search_call_limit = max(0, self.max_calls - self.audit_reserved_calls)
        self.audit_reserved_seconds = min(6., .2 * self.config["time_limit"])
        self.search_deadline = self.deadline - self.audit_reserved_seconds
        self.callback = population_selected_moments if population_callback is None else population_callback
        self.cache = {}
        self.population_calls = 0
        self.cache_hits = 0
        self.calls_by_order = {}
        self.calls_by_set = {}
        self.time_exhausted = False
        self.search_exhausted = False
        self.phase = "search"
        self.grid_build_calls = 0

    def check(self, phase=None, *, new_call=False):
        phase = self.phase if phase is None else phase
        audit = phase == "audit"
        now = time.monotonic()
        if now >= (self.deadline if audit else self.search_deadline):
            self.time_exhausted = now >= self.deadline
            self.search_exhausted = True
            raise BudgetExhausted(f"{phase} time budget exhausted")
        limit = self.max_calls if audit else self.search_call_limit
        if new_call and self.population_calls >= limit:
            self.search_exhausted = True
            raise BudgetExhausted(f"{phase} population-call budget exhausted")

    def evaluate(self, theta, moment_set, Q=None, *, jacobian=True, phase=None):
        phase = self.phase if phase is None else phase
        self.check(phase)
        name = _canonical(moment_set)
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (3,) or not np.all(np.isfinite(theta)):
            raise ValueError("theta must be a finite (c,v,b) vector")
        Q = int(self.config["quadrature_order"] if Q is None else Q)
        key = (name, Q, *map(float, theta))
        if key in self.cache:
            self.cache_hits += 1
            return deepcopy(self.cache[key])
        full_key = ("ALL9", Q, *map(float, theta))
        if name != "ALL9" and full_key in self.cache:
            self.cache_hits += 1
            full = self.cache[full_key]
            ix = list(MOMENT_SETS[name])
            out = {**deepcopy(full), "moment_set": name, "indices": ix,
                   "values": np.asarray(full["values"])[ix].copy(),
                   "jacobian": np.asarray(full["jacobian"])[ix].copy(), "scales": SCALES[ix].copy(),
                   "moment_names": [MOMENT_NAMES[k] for k in ix]}
            self.cache[key] = out
            return deepcopy(out)
        self.check(phase, new_call=True)
        self.population_calls += 1
        self.calls_by_order[Q] = self.calls_by_order.get(Q, 0) + 1
        self.calls_by_set[name] = self.calls_by_set.get(name, 0) + 1
        try:
            out = self.callback(self.n, theta, name, Q=Q, jacobian=True)
        except TimeoutError:
            self.search_exhausted = True
            raise
        values, jac = np.asarray(out["values"], dtype=float), np.asarray(out["jacobian"], dtype=float)
        p = len(MOMENT_SETS[name])
        if values.shape != (p,) or jac.shape != (p, 3) or not np.all(np.isfinite(values)) or not np.all(np.isfinite(jac)):
            raise ArithmeticError("invalid selected population values/Jacobian")
        out = {**out, "values": values.copy(), "jacobian": jac.copy(),
               "scales": SCALES[list(MOMENT_SETS[name])].copy(), "indices": list(MOMENT_SETS[name]),
               "moment_names": [MOMENT_NAMES[k] for k in MOMENT_SETS[name]], "moment_set": name, "Q": Q}
        self.cache[key] = deepcopy(out)
        return deepcopy(out)

    def __call__(self, n, theta_c_v_b, moment_set, Q=64, jacobian=True):
        if int(n) != self.n:
            raise ValueError("a population budget cannot be shared across n")
        return self.evaluate(theta_c_v_b, moment_set, Q, jacobian=jacobian)

    def resources(self):
        return {"population_calls": self.population_calls, "population_cache_hits": self.cache_hits,
                "calls_by_quadrature_order": dict(self.calls_by_order), "calls_by_moment_set": dict(self.calls_by_set),
                "wall_seconds": time.monotonic() - self.started, "cpu_seconds": time.process_time() - self.cpu_started,
                "max_population_calls": self.max_calls, "search_call_limit": self.search_call_limit,
                "audit_reserved_calls": self.audit_reserved_calls, "audit_reserved_seconds": self.audit_reserved_seconds,
                "time_limit": self.config["time_limit"], "search_exhausted": self.search_exhausted,
                "total_time_exhausted": self.time_exhausted, "grid_build_population_calls": self.grid_build_calls,
                "exact_parameter_cache": True}


_START_GRID_CACHE = {}


def _grid_key(n, cfg):
    return (int(n), int(cfg["coarse_quadrature_order"]),
            *cfg["parameter_bounds"]["lower"], *cfg["parameter_bounds"]["upper"])


def _make_public_start_grid(n, cfg, budget=None):
    key = _grid_key(n, cfg)
    if key in _START_GRID_CACHE:
        return deepcopy(_START_GRID_CACHE[key])
    lower, upper = public_bounds(n, cfg)
    Q = cfg["coarse_quadrature_order"]
    rows = []
    before = budget.population_calls if budget is not None else 0
    try:
        for a, v, b in product((1., 4., 8.), (0., .36, 1.44, 3.24, 6.25), (0., .2, .8, 1.6, 3.2, 4.)):
            if budget is not None:
                budget.check()
            if not 0 < a < n - 1 or not lower[1] <= v <= upper[1] or not lower[2] <= b <= upper[2]:
                continue
            alpha = alpha_for_background_a(n, a, v, Q=Q)
            theta = np.array([alpha + math.log(n - 1), v, b])
            if np.any(theta < lower) or np.any(theta > upper):
                continue
            pop = (population_selected_moments(n, theta, "ALL9", Q=Q, jacobian=True) if budget is None
                   else budget.evaluate(theta, "ALL9", Q))
            rows.append({"theta": theta, "values": np.asarray(pop["values"]).copy(),
                         "public_a": a, "Q": Q, "source": "fixed_public_grid"})
    finally:
        if budget is not None:
            budget.grid_build_calls += budget.population_calls - before
    _START_GRID_CACHE[key] = deepcopy(rows)
    return deepcopy(rows)


def public_start_grid(n, public_config=None):
    """Reusable public ALL9 grid; construction is deterministic, not simulation.

    Study controllers should build it once and report its startup cost before
    distributing identical rows to all methods. The default solver builds an
    uncached grid inside its own budget and reports that cost.
    """
    cfg = validate_public_config(public_config)
    return _make_public_start_grid(n, cfg)


def _observed_vector(observed, name):
    ix = list(MOMENT_SETS[name])
    if isinstance(observed, dict):
        if "values" in observed:
            observed = observed["values"]
        else:
            observed = [observed[MOMENT_NAMES[k]] for k in ix]
    x = np.asarray(observed, dtype=float)
    if x.shape == (9,) and len(ix) != 9:
        x = x[ix]
    if x.shape != (len(ix),) or not np.all(np.isfinite(x)):
        raise ValueError("observed moments have the wrong finite shape")
    return x


def _fixed(fixed_coordinates, lower, upper):
    fixed = {}
    if fixed_coordinates is None:
        return fixed
    if not isinstance(fixed_coordinates, dict):
        raise ValueError("fixed_coordinates must map parameter names/indices to numbers")
    for key, value in fixed_coordinates.items():
        k = ("c", "v", "b").index(key) if isinstance(key, str) and key in ("c", "v", "b") else int(key)
        value = float(value)
        if not 0 <= k < 3 or not np.isfinite(value) or not lower[k] <= value <= upper[k]:
            raise ValueError("fixed parameter lies outside the public box")
        fixed[k] = value
    return fixed


def solve_box_minimum_distance(n, observed, moment_set, weight=None, starts=None,
                               public_config=None, *, start_grid=None, budget=None,
                               fixed_coordinates=None, oracle_start=False,
                               population_callback=None):
    """Full fixed-W residual/J TRF with face comparisons and Q128 auditing."""
    cfg = validate_public_config(public_config)
    lower, upper = public_bounds(n, cfg)
    name = _canonical(moment_set)
    x = _observed_vector(observed, name)
    scales = SCALES[list(MOMENT_SETS[name])]
    p = len(x)
    W = np.eye(p) if weight is None else np.asarray(weight, dtype=float)
    if W.shape != (p, p) or not np.all(np.isfinite(W)) or not np.allclose(W, W.T, rtol=1e-12, atol=1e-14):
        raise ValueError("weight must be a finite symmetric selected standardized matrix")
    try:
        rootW = np.linalg.cholesky(W).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("weight must be positive definite") from exc
    if budget is None:
        budget = PopulationBudget(n, cfg, population_callback=population_callback)
    elif budget.n != int(n):
        raise ValueError("shared budget n differs")
    elif population_callback is not None and population_callback is not budget.callback:
        raise ValueError("supply a callback to the budget or solver, not conflicting callbacks")
    base_fixed = _fixed(fixed_coordinates, lower, upper)
    Q, Qa = cfg["quadrature_order"], cfg["quadrature_audit_order"]
    param_scales = np.asarray(cfg["parameter_scales"])
    center = np.asarray(cfg["tie_center"])
    result = {"theta": None, "estimate": None, "legal_output": False, "objective": None,
              "status": None, "kkt": None, "candidates": [], "quadrature_audit": {},
              "resources": None, "global_certified": False, "moment_set": name,
              "weight": W.copy(), "weight_coordinates": "selected_standardized_moments",
              "fixed_coordinates": dict(base_fixed), "oracle_start": bool(oracle_start),
              "information_regime": "oracle_diagnostic" if base_fixed or oracle_start else "graph_only_numerical",
              "failures": [], "warnings": [], "profile_fixed_b": [], "initializations": [],
              "skipped_comparisons": [],
              "include_zero_background": cfg["include_zero_background"]}
    if cfg["include_zero_background"]:
        result.update(status="unsupported_zero_background_closure", resources=budget.resources())
        return result
    best_seen = [None]
    seen_candidates = set()

    def evaluate(theta, phase="search", order=Q, source="iteration"):
        pop = budget.evaluate(theta, name, order, phase=phase)
        residual = (x - pop["values"]) / scales
        js = pop["jacobian"] / scales[:, None]
        gradient = -2 * js.T @ W @ residual
        candidate = {"theta": np.asarray(theta, dtype=float).copy(), "values": pop["values"],
                     "jacobian": pop["jacobian"], "scaled_residual": residual,
                     "objective": float(residual @ W @ residual), "gradient_full": gradient,
                     "Q": order, "source": source, "optimizer_success": False,
                     "fixed_constraints": dict(base_fixed), "global_certified": False}
        if order == Q and (best_seen[0] is None or candidate["objective"] < best_seen[0]["objective"]):
            best_seen[0] = candidate
        return candidate, rootW @ (-residual), rootW @ js

    def remember(candidate):
        if candidate is None:
            return
        key = (candidate["Q"], *map(float, candidate["theta"]), candidate["source"])
        if key not in seen_candidates:
            result["candidates"].append(candidate)
            seen_candidates.add(key)

    def run_fit(start, fixed, source, max_nfev, *, phase="search", order=Q):
        fixed = {**base_fixed, **fixed}
        # Explicit faces incompatible with an Oracle fixed coordinate are skipped.
        if any(k in base_fixed and base_fixed[k] != value for k, value in fixed.items()):
            result["skipped_comparisons"].append({"source": source, "reason": "incompatible_fixed_coordinate"})
            return None
        theta = np.clip(np.asarray(start, dtype=float), lower, upper)
        for k, value in fixed.items():
            theta[k] = value
        free = np.array([k for k in range(3) if k not in fixed], dtype=int)
        local_best = [None]
        def unpack(parameters):
            point = theta.copy()
            point[free] = parameters
            return point
        def data(parameters):
            candidate, residual, jac = evaluate(unpack(parameters), phase, order, source)
            candidate["fixed_constraints"] = dict(fixed)
            if local_best[0] is None or candidate["objective"] < local_best[0]["objective"]:
                local_best[0] = candidate
            return candidate, residual, jac
        try:
            if not len(free):
                candidate = data([])[0]
                candidate.update(optimizer_success=True, optimizer_status="all_coordinates_fixed", nfev=1)
            else:
                fit = least_squares(lambda params: data(params)[1], theta[free],
                    jac=lambda params: data(params)[2][:, free], bounds=(lower[free], upper[free]),
                    method="trf", x_scale=param_scales[free], max_nfev=max(1, int(max_nfev)),
                    ftol=cfg["ftol"], xtol=cfg["xtol"], gtol=cfg["gtol"])
                candidate = data(fit.x)[0]
                candidate.update(optimizer_success=bool(fit.success), optimizer_status=int(fit.status),
                                 optimizer_message=str(fit.message), nfev=int(fit.nfev))
            remember(candidate)
            return candidate
        except TimeoutError as exc:
            remember(local_best[0])
            result["failures"].append({"source": source, "kind": "budget_exhausted", "reason": str(exc)})
            raise
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            remember(local_best[0])
            result["failures"].append({"source": source, "kind": "numerical_failure", "reason": str(exc)})
            return local_best[0]

    def quota(jobs):
        remaining = max(0, budget.search_call_limit - budget.population_calls)
        return min(cfg["max_nfev"], max(2, remaining // max(1, jobs)))

    # At most two explicit/nearest slots plus the identical public four starts.
    extra = []
    try:
        grid = _make_public_start_grid(n, cfg, budget) if start_grid is None else list(start_grid)
        explicit = [] if starts is None else list(starts)
        for row in explicit:
            theta = np.asarray(row["theta"] if isinstance(row, dict) else row, dtype=float)
            if theta.shape != (3,) or not np.all(np.isfinite(theta)):
                raise ValueError("every start must be a finite three-vector")
            if np.any(theta < lower) or np.any(theta > upper):
                result["failures"].append({"source": "explicit_start", "kind": "outside_public_box", "theta": theta})
                continue
            for k, value in base_fixed.items():
                theta[k] = value
            candidate = evaluate(theta, source="oracle_start" if oracle_start else "explicit_start")[0]
            remember(candidate)
            extra.append(candidate)
        nearest = []
        indices = list(MOMENT_SETS[name])
        for row in grid:
            theta, values = np.asarray(row["theta"], dtype=float), np.asarray(row["values"], dtype=float)
            if theta.shape != (3,) or values.shape != (9,) or not np.all(np.isfinite(theta)) or not np.all(np.isfinite(values)):
                raise ValueError("start_grid rows require finite theta and ALL9 raw values")
            if np.any(theta < lower) or np.any(theta > upper):
                continue
            r = (x - values[indices]) / scales
            nearest.append((float(r @ W @ r), float(np.linalg.norm((theta - center) / param_scales)), theta.copy()))
        extra.sort(key=lambda row: (row["objective"], np.linalg.norm((row["theta"] - center) / param_scales)))
        extra_points = [row["theta"] for row in extra] + [row[2] for row in sorted(nearest, key=lambda row: row[:2])[:2]]
        public = [np.clip(np.asarray(row, dtype=float), lower, upper) for row in cfg["initializations"]]
        roster = []
        max_starts = min(6, cfg["max_starts"])
        extra_slots = max(0, min(2, max_starts - min(len(public), max_starts)))
        for point in extra_points:
            if not any(np.array_equal(point, old) for old in roster):
                roster.append(point.copy())
            if len(roster) >= extra_slots:
                break
        if extra_slots == 0:
            roster = []
        for point in public:
            if len(roster) >= max_starts:
                break
            if not any(np.array_equal(point, old) for old in roster):
                roster.append(point.copy())
        result["initializations"] = deepcopy(roster)
        for i, point in enumerate(roster):
            budget.check()
            run_fit(point, {}, f"public_multistart_{i}", quota(len(roster) - i + 9))
        anchor = best_seen[0]["theta"] if best_seen[0] is not None else (lower + upper) / 2
        faces = [({2: lower[2]}, "b_lower_face"), ({1: lower[1]}, "v_lower_face"),
                 ({1: lower[1], 2: lower[2]}, "joint_v_b_lower_face")]
        for i, (fixed, source) in enumerate(faces):
            budget.check()
            run_fit(anchor, fixed, source, min(cfg["profile_max_nfev"], quota(9 - i)))
        for i, b in enumerate(cfg["profile_b_grid"]):
            if not lower[2] <= b <= upper[2]:
                result["profile_fixed_b"].append({"b": b, "status": "outside_public_box"})
                continue
            budget.check()
            candidate = run_fit(anchor, {2: b}, f"fixed_b_profile_{b:g}",
                                min(cfg["profile_max_nfev"], quota(len(cfg["profile_b_grid"]) - i)))
            result["profile_fixed_b"].append({"b": b, "status": "evaluated" if candidate is not None else "failed",
                                              "candidate": candidate})
    except TimeoutError as exc:
        result["warnings"].append(str(exc))
    remember(best_seen[0])
    coarse = [row for row in result["candidates"] if row["Q"] == Q]
    audit = {"order_main": Q, "order_audit": Qa, "complete": False, "rows": [],
             "scaled_moment_tolerance": cfg["quadrature_scaled_tolerance"],
             "gradient_tolerance": cfg["audit_gradient_tolerance"], "polish_triggered": False,
             "objective_ranking_changed": False, "material_objective_ranking_changed": False,
             "ranking_tie_tolerance": cfg["tie_tolerance"], "ranking_reversals": [],
             "reevaluation_complete": False, "polish_attempted": False, "polish_completed": False,
             "polish_required_but_unresolved": False, "polish_status": "not_required",
             "global_certified": False}
    result["quadrature_audit"] = audit
    if coarse:
        coarse.sort(key=lambda row: (row["objective"], np.linalg.norm((row["theta"] - center) / param_scales)))
        best_obj = coarse[0]["objective"]
        near_delta = max(cfg["tie_tolerance"], cfg["near_candidate_relative_tolerance"] * max(1., abs(best_obj)))
        near, seen_theta = [], set()
        for row in coarse:
            if row["objective"] > best_obj + near_delta:
                continue
            key = tuple(map(float, row["theta"]))
            if key not in seen_theta:
                near.append(row)
                seen_theta.add(key)
        audit["near_candidate_count"] = len(near)
        audited = []
        budget.phase = "audit"
        try:
            for row in near:
                candidate = evaluate(row["theta"], "audit", Qa, "quadrature_audit")[0]
                candidate["coarse_source"] = row["source"]
                candidate["optimizer_success"] = row["optimizer_success"]
                remember(candidate)
                moment_delta = float(np.max(np.abs(candidate["values"] - row["values"]) / scales))
                gradient_delta = float(np.max(np.abs(candidate["gradient_full"] - row["gradient_full"]) * param_scales))
                trigger = moment_delta > cfg["quadrature_scaled_tolerance"] or gradient_delta > cfg["audit_gradient_tolerance"]
                audit["rows"].append({"theta": row["theta"], "main_objective": row["objective"],
                    "audit_objective": candidate["objective"], "scaled_moment_delta_inf": moment_delta,
                    "scaled_gradient_delta_inf": gradient_delta, "requires_polish": trigger})
                audited.append(candidate)
                audit["polish_triggered"] |= trigger
            audit["reevaluation_complete"] = len(audit["rows"]) == len(near)
            if audited:
                qbest = min(audited, key=lambda row: row["objective"])
                audit["objective_ranking_changed"] = not np.array_equal(qbest["theta"], near[0]["theta"])
                improvement = audited[0]["objective"] - qbest["objective"]
                audit["ranking_winner_improvement_at_audit_order"] = float(improvement)
                # A different argmin within the declared tie tolerance is only
                # numerical/tie-center jitter. A materially better audit-order
                # winner, or a strict near-candidate pair reversal, needs a
                # reserved solve at the audit order even when pointwise moment
                # and gradient discrepancies are individually small.
                reversals = []
                tie = cfg["tie_tolerance"]
                for i, first in enumerate(audit["rows"]):
                    for second in audit["rows"][i + 1:]:
                        main_difference = first["main_objective"] - second["main_objective"]
                        qa_difference = first["audit_objective"] - second["audit_objective"]
                        if ((main_difference > tie and qa_difference < -tie) or
                                (main_difference < -tie and qa_difference > tie)):
                            reversals.append({"first_theta": first["theta"], "second_theta": second["theta"],
                                "main_objective_difference": main_difference,
                                "audit_objective_difference": qa_difference})
                audit["ranking_reversals"] = reversals
                audit["material_objective_ranking_changed"] = bool(improvement > tie or reversals)
                audit["polish_triggered"] |= audit["material_objective_ranking_changed"]
            if audit["polish_triggered"]:
                audit["polish_required_but_unresolved"] = True
                audit["polish_status"] = "required"
                # All near candidates are first evaluated at the common audit
                # order. Then polish promising candidates under the same W.
                for candidate in sorted(audited, key=lambda row: row["objective"]):
                    budget.check("audit")
                    audit["polish_attempted"] = True
                    polished = run_fit(candidate["theta"], {}, "Q_audit_polish",
                                       cfg["audit_polish_max_nfev"], phase="audit", order=Qa)
                    if polished is not None:
                        audited.append(polished)
                        gradient = polished["gradient_full"].copy()
                        for k in base_fixed:
                            gradient[k] = 0.
                        polish_kkt = box_kkt_diagnostic(polished["theta"], gradient, lower, upper,
                            gradient_step=param_scales ** 2, parameter_scale=param_scales,
                            atol=cfg["kkt_tolerance"], boundary_atol=cfg["boundary_tolerance"])
                        audit["polish_kkt"] = polish_kkt
                        audit["polish_optimizer_status"] = polished.get("optimizer_status")
                        # Independent KKT, rather than optimizer.success, decides
                        # whether the completed audit-order solve is adequate.
                        audit["polish_completed"] = bool("optimizer_status" in polished and polish_kkt["status"] == "ok")
                        audit["polish_required_but_unresolved"] = not audit["polish_completed"]
                        audit["polish_status"] = "completed" if audit["polish_completed"] else "unresolved_numerical_or_kkt"
                    else:
                        audit["polish_status"] = "unresolved_numerical_failure"
                    # One best audit-order polish is a controlled correction;
                    # unpolished near alternatives remain reported above.
                    break
        except TimeoutError as exc:
            result["warnings"].append(str(exc))
            audit["budget_stop_reason"] = str(exc)
            if audit["polish_triggered"] and not audit["polish_completed"]:
                audit["polish_required_but_unresolved"] = True
                audit["polish_status"] = "unresolved_budget_exhausted"
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            result["failures"].append({"source": "quadrature_audit", "kind": "numerical_failure", "reason": str(exc)})
            if audit["polish_triggered"] and not audit["polish_completed"]:
                audit["polish_required_but_unresolved"] = True
                audit["polish_status"] = "unresolved_numerical_failure"
        audit["complete"] = bool(audit["reevaluation_complete"] and not audit["polish_required_but_unresolved"])
    final_pool = [row for row in result["candidates"] if row["Q"] == Qa]
    if not final_pool:
        if coarse:
            result["theta"] = coarse[0]["theta"]
            result["objective"] = coarse[0]["objective"]
        result.update(status="quadrature_audit_unavailable" if coarse else "no_legal_candidate",
                      resources=budget.resources())
        return result
    final_best = min(row["objective"] for row in final_pool)
    ties = [row for row in final_pool if row["objective"] <= final_best + cfg["tie_tolerance"]]
    chosen = min(ties, key=lambda row: (np.linalg.norm((row["theta"] - center) / param_scales), tuple(row["theta"])))
    theta, gradient_full = chosen["theta"].copy(), chosen["gradient_full"].copy()
    gradient = gradient_full.copy()
    for k in base_fixed:
        gradient[k] = 0.
    kkt = box_kkt_diagnostic(theta, gradient, lower, upper, gradient_step=param_scales ** 2,
        parameter_scale=param_scales, atol=cfg["kkt_tolerance"], boundary_atol=cfg["boundary_tolerance"])
    kkt.update(gradient_full=gradient_full, fixed_coordinate_mask=np.array([k in base_fixed for k in range(3)]),
               conditional_on_fixed_coordinates=bool(base_fixed))
    # Singular-value diagnostics use the common public moment scales.
    singular = np.linalg.svd(chosen["jacobian"] / scales[:, None], compute_uv=False)
    weak = bool(singular[-1] <= cfg["rcond"] * singular[0]) if singular[0] else True
    a = background_mean(n, float(theta[0]), float(theta[1]), Q=Qa)
    estimate = {"c": float(theta[0]), "v": float(theta[1]), "b": float(theta[2]),
                "alpha": float(theta[0] - math.log(n - 1)), "tau": math.sqrt(float(theta[1])), "a": a}
    legal = bool(np.all(np.isfinite(theta)) and np.all(theta >= lower) and np.all(theta <= upper))
    near_num = [row for row in final_pool if row["objective"] <= final_best + cfg["near_optimal_delta_num"]]
    discrete_b = sorted(set(float(row["theta"][2]) for row in near_num))
    stat_delta = cfg["near_optimal_delta_stat"]
    stat_b = (sorted(set(float(row["theta"][2]) for row in final_pool
                         if row["objective"] <= final_best + stat_delta)) if stat_delta is not None else None)
    result.update(theta=theta, estimate=estimate, legal_output=legal, objective=chosen["objective"],
        kkt=kkt, optimizer_success=chosen["optimizer_success"], chosen_source=chosen["source"],
        scaled_jacobian_singular_values=singular, weak_identification=weak,
        boundary={"lower": kkt["active_lower"], "upper": kkt["active_upper"],
                  "exact_b_zero": bool(theta[2] == 0), "near_b_zero": bool(theta[2] <= 1e-8),
                  "exact_v_zero": bool(theta[1] == 0)},
        near_optimal={"delta_num": cfg["near_optimal_delta_num"], "evaluated_b_values": discrete_b,
                      "b_span": [min(discrete_b), max(discrete_b)] if discrete_b else None,
                      "delta_stat": stat_delta, "evaluated_b_values_stat": stat_b,
                      "continuous_hull_is_feasible": False, "is_confidence_interval": False,
                      "scope": "evaluated_candidates_only"}, resources=budget.resources())
    if not legal:
        result["status"] = "no_legal_candidate"
    elif kkt["status"] != "ok":
        result["status"] = "kkt_not_satisfied"
    elif not audit["complete"]:
        result["status"] = "audit_incomplete_with_legal_result"
    elif budget.search_exhausted or result["warnings"]:
        result["status"] = "budget_exhausted_with_legal_result"
    else:
        result["status"] = "ok"
    return result


def solve_ext3_profile(n, observed, public_config=None, *, start_grid=None, budget=None,
                        population_callback=None):
    """Budgeted exact-profile candidates followed by the full EXT3 objective."""
    cfg = validate_public_config(public_config)
    if budget is None:
        budget = PopulationBudget(n, cfg, population_callback=population_callback)
    elif population_callback is not None and population_callback is not budget.callback:
        raise ValueError("conflicting shared population callbacks")
    x = _observed_vector(observed, "EXT3-C10")
    profile_config = {**cfg, "n": int(n)}
    lower, upper = public_bounds(n, cfg)
    profile_config["parameter_bounds"] = {"lower": lower.tolist(), "upper": upper.tolist()}
    deadline = min(budget.search_deadline, time.monotonic() + min(8., .3 * cfg["time_limit"]))
    remaining = max(0, budget.search_call_limit - budget.population_calls)
    profile = profile_ext3_exact_roots(x, profile_config, population_callback=budget,
        deadline=deadline, max_population_calls=min(100, remaining))
    fitted = solve_box_minimum_distance(n, observed, "EXT3-C10", starts=profile["roots"],
        public_config=cfg, start_grid=start_grid, budget=budget)
    fitted["exact_profile"] = profile
    fitted["multiple_discovered_exact_roots"] = len(profile["roots"]) > 1
    fitted["all_profile_roots_preserved"] = True
    return fitted
