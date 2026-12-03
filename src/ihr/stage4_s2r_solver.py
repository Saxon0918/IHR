"""S2r fixed-weight solver: preserved public search and canonical Q128 repair.

Legacy S2 files are imported read-only and remain an independently callable
baseline. Temporary search faces are never treated as genuinely fixed when
checking the full problem. The final tie rule is the historical public rule.
"""
from __future__ import annotations
from copy import deepcopy
import math
import time
import hashlib
import numpy as np
from scipy.optimize import least_squares
from .stage4_s2_bank import validate_public_config, public_bounds, _reject_truth
from .stage4_s2_population import MOMENT_SETS, SCALES, background_mean
from .stage4_s2_solver import (PopulationBudget, BudgetExhausted, _canonical,
    _observed_vector, _fixed, _make_public_start_grid, public_start_grid)
from .stage4_s2_geometry import profile_ext3_exact_roots
from .stage4_s2r_math import canonical_box_kkt, whitened_geometry
from .stage4_s2r_polish import polish_fixed_q128


def validate_s2r_config(config=None):
    cfg=validate_public_config(config)
    # S2r repairs the numerical method, not the coordinates, box, moments or
    # canonical tolerance. Technical budget reductions remain public inputs.
    if (cfg["parameter_scales"] != [1.,1.,1.] or cfg["kkt_tolerance"] != 1e-6
        or cfg["boundary_tolerance"] != 1e-8 or cfg["tie_tolerance"] != 1e-10
        or cfg["quadrature_order"] != 64 or cfg["quadrature_audit_order"] != 128
        or cfg["parameter_bounds"] != {"lower":[-8.,0.,0.],"upper":[5.,6.25,4.]}):
        raise ValueError("S2r canonical box, scales, orders and tolerances are frozen")
    return cfg


class S2rBudget(PopulationBudget):
    """Four-phase cooperative deadline with exact shared fun/J cache.

    165/45/75/15 and 15/5/8/2 are default allocations. Unused search/audit
    capacity transfers to polish; final 5% calls and 1/15 time stay reserved.
    Every attempted expensive call, including a failing callback, is logged.
    """
    def __init__(self,n,public_config=None,*,population_callback=None):
        from .stage4_s2_population import population_selected_moments
        cfg=validate_s2r_config(public_config)
        self.evaluation_events=[]
        callback=population_selected_moments if population_callback is None else population_callback
        self.original_callback=callback
        def measured(*args,**kwargs):
            row={"phase":self.phase,"theta":np.asarray(args[1],float).copy(),
                 "moment_set":args[2],"Q":kwargs.get("Q"),"started_wall":time.monotonic()-self.started,
                 "completed":False}
            self.evaluation_events.append(row)
            started=time.monotonic()
            try:
                out=callback(*args,**kwargs);row["completed"]=True;return out
            except Exception as exc:
                row.update(exception_type=type(exc).__name__,reason=str(exc));raise
            finally:row["wall_seconds"]=time.monotonic()-started
        super().__init__(n,cfg,population_callback=measured)
        C=self.max_calls;T=cfg["time_limit"]
        final=max(1,int(round(C*.05)))
        search=min(C-final,max(0,int(round(C*.55))))
        audit=min(C-final-search,max(0,int(round(C*.15))))
        self.allocations={"search":search,"audit":audit,"polish":C-final-search-audit,"final":final}
        self.final_reserved_calls=final;self.final_reserved_seconds=T/15
        self.search_call_limit=search;self.search_deadline=self.started+T*.5
        self.grid_build_wall_seconds=0.
        self.phase_limits={"search":(search,self.search_deadline)}
        self.phase_records={};self.phase="search"
        self.phase_started=self.started;self.phase_call_start=0

    def enter(self,phase):
        if phase not in ("search","audit","polish","final"):raise ValueError("unknown phase")
        now=time.monotonic()
        self.phase_records[self.phase]={"calls":self.population_calls-self.phase_call_start,
              "wall_seconds":now-self.phase_started,"call_limit":self.phase_limits[self.phase][0],
              "deadline_wall":self.phase_limits[self.phase][1]-self.started}
        C,T=self.max_calls,self.config["time_limit"]
        if phase=="audit":
            limit=min(C-self.final_reserved_calls,self.population_calls+self.allocations["audit"])
            deadline=min(self.deadline-self.final_reserved_seconds,now+T/6)
        elif phase=="polish":limit,deadline=C-self.final_reserved_calls,self.deadline-self.final_reserved_seconds
        elif phase=="final":limit,deadline=C,self.deadline
        else:limit,deadline=self.search_call_limit,self.search_deadline
        self.phase=phase;self.phase_started=now;self.phase_call_start=self.population_calls
        self.phase_limits[phase]=(limit,deadline)

    def check(self,phase=None,*,new_call=False):
        phase=self.phase if phase is None else phase
        if phase != self.phase:
            raise ValueError("budget phase must be entered before evaluation")
        limit,deadline=self.phase_limits[phase]
        now=time.monotonic()
        if now >= deadline:
            self.time_exhausted=now>=self.deadline
            if phase=="search":self.search_exhausted=True
            raise BudgetExhausted(f"{phase} time budget exhausted")
        if new_call and self.population_calls>=limit:
            if phase=="search":self.search_exhausted=True
            raise BudgetExhausted(f"{phase} population-call budget exhausted")

    def remaining_calls(self):return max(0,self.phase_limits[self.phase][0]-self.population_calls)

    def resources(self):
        out=super().resources();wall=out["wall_seconds"]
        records=deepcopy(self.phase_records)
        records[self.phase]={"calls":self.population_calls-self.phase_call_start,
            "wall_seconds":time.monotonic()-self.phase_started,"call_limit":self.phase_limits[self.phase][0],
            "deadline_wall":self.phase_limits[self.phase][1]-self.started}
        out.update(phase_allocations=deepcopy(self.allocations),phase_records=records,
            audit_reserved_calls=self.allocations["audit"],audit_reserved_seconds=self.config["time_limit"]/6,
            grid_build_wall_seconds=self.grid_build_wall_seconds,
            final_reserved_calls=self.final_reserved_calls,final_reserved_seconds=self.final_reserved_seconds,
            attempted_evaluations=deepcopy(self.evaluation_events),
            completed_population_calls=sum(r["completed"] for r in self.evaluation_events),
            interrupted_or_failed_population_calls=sum(not r["completed"] for r in self.evaluation_events),
            wall_cap_exceeded_measured=wall>self.config["time_limit"],
            wall_overage_seconds=max(0.,wall-self.config["time_limit"]),
            call_cap_exceeded=self.population_calls>self.max_calls,
            cooperative_deadline=True,hard_realtime=False,
            measurement_scope="single_solver_current_process_excludes_prewarmed_public_grid")
        return out


def solve_s2r_fixed_weight(n, observed, moment_set, weight=None, starts=None,
                               public_config=None, *, start_grid=None, budget=None,
                               fixed_coordinates=None, population_callback=None, path="R-HYBRID"):
    """Full fixed-W residual/J TRF with face comparisons and Q128 auditing."""
    cfg = validate_s2r_config(public_config)
    lower, upper = public_bounds(n, cfg)
    name = _canonical(moment_set)
    _reject_truth(observed)
    if starts is not None:_reject_truth(starts)
    if start_grid is not None:_reject_truth(start_grid)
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
        budget = S2rBudget(n, cfg, population_callback=population_callback)
    elif budget.n != int(n):
        raise ValueError("shared budget n differs")
    elif population_callback is not None and population_callback is not budget.callback:
        raise ValueError("supply a callback to the budget or solver, not conflicting callbacks")
    weight_hash=hashlib.sha256(np.asarray(W,dtype="<f8").tobytes()).hexdigest()
    base_fixed = _fixed(fixed_coordinates, lower, upper)
    Q, Qa = cfg["quadrature_order"], cfg["quadrature_audit_order"]
    param_scales = np.asarray(cfg["parameter_scales"])
    center = np.asarray(cfg["tie_center"])
    result = {"theta": None, "estimate": None, "legal_output": False, "objective": None,
              "status": None, "kkt": None, "candidates": [], "quadrature_audit": {},
              "resources": None, "global_certified": False, "moment_set": name,
              "weight": W.copy(), "weight_coordinates": "selected_standardized_moments",
              "fixed_coordinates": dict(base_fixed), "oracle_start": False,
              "information_regime": "conditional_fixed_coordinate_diagnostic" if base_fixed else "fixed_weight_numerical",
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
                     "whitened_residual": rootW @ residual, "whitened_jacobian": rootW @ js,
                     "Q": order, "source": source, "optimizer_success": False,
                     "fixed_constraints": dict(base_fixed), "global_certified": False,
                     "weight_hash":weight_hash,"evaluation_count":budget.population_calls,
                     "evaluation_wall_seconds":time.monotonic()-budget.started}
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
            termination={"optimizer_status":candidate.get("optimizer_status"),
                "optimizer_success":candidate.get("optimizer_success"),
                "optimizer_message":candidate.get("optimizer_message"),"nfev":candidate.get("nfev")}
            candidate["source_fit_termination"]=deepcopy(termination)
            if local_best[0] is not None:
                local_best[0]["source_fit_termination"]=deepcopy(termination)
                local_best[0]["evaluation_role"]=("optimizer_final_point" if np.array_equal(local_best[0]["theta"],candidate["theta"]) else "optimizer_evaluated_trial")
            remember(candidate)
            return candidate
        except TimeoutError as exc:
            if local_best[0] is not None:
                local_best[0].update(optimizer_status="interrupted_budget",optimizer_success=False,optimizer_message=str(exc))
            remember(local_best[0])
            result["failures"].append({"source": source, "kind": "budget_exhausted", "reason": str(exc)})
            raise
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            remember(local_best[0])
            result["failures"].append({"source": source, "kind": "numerical_failure", "reason": str(exc)})
            return local_best[0]

    def quota(jobs):
        remaining = max(0, budget.search_call_limit - budget.population_calls)
        return min(cfg["max_nfev"], max(2, remaining // max(1, jobs)))

    # At most two explicit/nearest slots plus the identical public four starts.
    extra = []
    try:
        grid_clock=time.monotonic()
        grid = _make_public_start_grid(n, cfg, budget) if start_grid is None else list(start_grid)
        budget.grid_build_wall_seconds+=time.monotonic()-grid_clock
        result["public_grid_supplied"]=start_grid is not None
        explicit = [] if starts is None else list(starts)
        for row in explicit:
            theta = np.asarray(row["theta"] if isinstance(row, dict) else row, dtype=float).copy()
            if theta.shape != (3,) or not np.all(np.isfinite(theta)):
                raise ValueError("every start must be a finite three-vector")
            if np.any(theta < lower) or np.any(theta > upper):
                result["failures"].append({"source": "explicit_start", "kind": "outside_public_box", "theta": theta})
                continue
            for k, value in base_fixed.items():
                theta[k] = value
            candidate = evaluate(theta, source="explicit_start")[0]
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
    audit={"order_main":Q,"order_audit":Qa,"complete":False,"reevaluation_complete":False,
           "rows":[],"polish_triggered":False,"polish_attempted":False,"polish_completed":False,
           "absolute_kkt_trigger":False,"quadrature_trigger":False,"ranking_trigger":False,
           "objective_ranking_changed":False,"material_objective_ranking_changed":False,
           "ranking_reversals":[],"global_certified":False}
    result["quadrature_audit"]=audit
    result["polish_trace"]=[]
    result["polish_runs"]=[]
    result["path"]=path
    result["selection_rule"]="Q128_minimum_then_original_1e-10_tie_center_no_KKT_filter"
    def kval(row):
        return canonical_box_kkt(row["theta"],row["gradient_full"],lower,upper,
                genuinely_fixed=base_fixed,tolerance=1e-6,boundary_atol=1e-8)
    def choose(pool):
        value=min(row["objective"] for row in pool)
        ties=[row for row in pool if row["objective"]<=value+cfg["tie_tolerance"]]
        return min(ties,key=lambda row:(np.linalg.norm(row["theta"]-center),tuple(row["theta"])))
    audited=[]
    budget.enter("audit")
    if coarse:
        coarse.sort(key=lambda row:(row["objective"],np.linalg.norm(row["theta"]-center)))
        best_obj=coarse[0]["objective"]
        near_delta=max(cfg["tie_tolerance"],cfg["near_candidate_relative_tolerance"]*max(1.,abs(best_obj)))
        targets=[];seen=set()
        # The complete original near set plus each explicit boundary branch's
        # best representative is reevaluated. No unreviewed Q64 point is final.
        required=[row for row in coarse if row["objective"]<=best_obj+near_delta]
        for source in ("b_lower_face","v_lower_face","joint_v_b_lower_face"):
            rows=[row for row in coarse if row["source"]==source]
            if rows:required.append(min(rows,key=lambda row:row["objective"]))
        for row in required:
            key=tuple(map(float,row["theta"]))
            if key not in seen:targets.append(row);seen.add(key)
        audit["near_candidate_count"]=sum(row["objective"]<=best_obj+near_delta for row in targets)
        audit["required_reevaluation_count"]=len(targets)
        try:
            for origin in targets:
                row=evaluate(origin["theta"],"audit",Qa,"quadrature_audit")[0]
                lineage={key:deepcopy(origin[key]) for key in
                    ("source","optimizer_success","optimizer_status","optimizer_message","nfev","fixed_constraints","source_fit_termination","evaluation_role") if key in origin}
                row.update(coarse_source=origin["source"],source_lineage=lineage,
                           optimizer_success=origin["optimizer_success"])
                for key in ("optimizer_status","optimizer_message","nfev"):
                    if key in origin:row[key]=origin[key]
                row["temporary_search_constraints"]=deepcopy(origin["fixed_constraints"])
                row["fixed_constraints"]=dict(base_fixed)
                md=float(np.max(np.abs(row["values"]-origin["values"])/scales))
                gd=float(np.max(np.abs(row["gradient_full"]-origin["gradient_full"])))
                trigger=md>cfg["quadrature_scaled_tolerance"] or gd>cfg["audit_gradient_tolerance"]
                audit["rows"].append({"theta":row["theta"].copy(),"main_objective":origin["objective"],
                    "audit_objective":row["objective"],"scaled_moment_delta_inf":md,
                    "scaled_gradient_delta_inf":gd,"requires_polish":trigger,
                    "source_lineage":lineage})
                audit["quadrature_trigger"]|=trigger
                remember(row);audited.append(row)
            audit["reevaluation_complete"]=len(audited)==len(targets)
        except (TimeoutError,ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
            result["failures"].append({"source":"Q128_reevaluation","kind":type(exc).__name__,"reason":str(exc)})
        if audited:
            winner=min(audited,key=lambda row:row["objective"])
            audit["objective_ranking_changed"]=not np.array_equal(winner["theta"],targets[0]["theta"])
            audit["ranking_winner_improvement_at_audit_order"]=audited[0]["objective"]-winner["objective"]
            for i,first in enumerate(audit["rows"]):
                for second in audit["rows"][i+1:]:
                    dl=first["main_objective"]-second["main_objective"]
                    dh=first["audit_objective"]-second["audit_objective"]
                    if dl*dh<0 and min(abs(dl),abs(dh))>cfg["tie_tolerance"]:
                        audit["ranking_reversals"].append({"main_difference":dl,"audit_difference":dh})
            audit["ranking_trigger"]=bool(audit["ranking_winner_improvement_at_audit_order"]>cfg["tie_tolerance"] or audit["ranking_reversals"])
            audit["material_objective_ranking_changed"]=audit["ranking_trigger"]
            audit["absolute_selected_kkt_trigger"]=kval(choose(audited))["status"]!="ok"
            qmin=min(row["objective"] for row in audited)
            objective_ties=[row for row in audited if row["objective"]<=qmin+cfg["tie_tolerance"]]
            audit["tied_kkt_trigger"]=any(kval(row)["status"]!="ok" for row in objective_ties)
            audit["absolute_kkt_trigger"]=audit["tied_kkt_trigger"]
            audit["polish_triggered"]=bool(audit["absolute_kkt_trigger"] or audit["quadrature_trigger"] or audit["ranking_trigger"])
    budget.enter("polish")
    if audited and audit["polish_triggered"]:
        # First lowest Q; then the selected failed tie if distinct, otherwise
        # the center-first failed tied representative. A passing selected tie
        # never conceals a failed tied branch. All originals stay in the pool.
        first=min(audited,key=lambda row:row["objective"])
        selected=choose(audited)
        roster=[first]
        qmin=first["objective"]
        failed_ties=[row for row in audited if row["objective"]<=qmin+cfg["tie_tolerance"] and kval(row)["status"]!="ok"]
        failed_ties.sort(key=lambda row:(np.linalg.norm(row["theta"]-center),tuple(row["theta"])))
        if kval(selected)["status"]!="ok" and not np.array_equal(selected["theta"],first["theta"]):
            roster.append(selected)
        else:
            second=next((row for row in failed_ties if not np.array_equal(row["theta"],first["theta"])),None)
            if second is not None:roster.append(second)
        for origin in roster[:2]:
            try:budget.check("polish",new_call=True)
            except TimeoutError as exc:
                result["warnings"].append(str(exc));break
            audit["polish_attempted"]=True
            def peval(theta,source):return evaluate(theta,"polish",Qa,source)[0]
            polished=polish_fixed_q128(origin["theta"],peval,lower,upper,genuinely_fixed=base_fixed,
                path=path,check=lambda:budget.check("polish"),remaining_calls=budget.remaining_calls,
                max_nfev=min(75,max(1,budget.remaining_calls())),tolerance=1e-6,boundary_atol=1e-8)
            result["polish_runs"].append({**polished,"initial_source":origin["source"],
                                         "initial_theta":origin["theta"].copy(),"initial_objective":origin["objective"]})
            result["polish_trace"].extend(polished["trace"])
            result["failures"].extend(polished["failures"])
            row=polished["candidate"]
            if row is not None and row["objective"]<=origin["objective"]:
                row["source_lineage"]={"polished_from":origin.get("source_lineage",origin["source"]),
                                       "polish_stop_reason":polished["stop_reason"]}
                remember(row);audited.append(row)
    budget.enter("final")
    if not audited:
        if coarse:result.update(theta=coarse[0]["theta"].copy(),objective=coarse[0]["objective"])
        result.update(status="quadrature_audit_unavailable" if coarse else "no_legal_candidate",
                      resources=budget.resources(),joint_quality=False)
        return result
    chosen=choose(audited)
    final_valid=False
    try:
        final=evaluate(chosen["theta"],"final",Qa,"final_canonical_audit")[0]
        final["source_lineage"]=deepcopy(chosen.get("source_lineage",{}))
        # A wrapper is never represented as a fresh optimizer termination.
        for key in ("optimizer_success","optimizer_status","optimizer_message","nfev"):
            if key in chosen:final[key]=chosen[key]
        low=evaluate(chosen["theta"],"final",Q,"final_Q64_comparison")[0]
        md=float(np.max(np.abs(final["values"]-low["values"])/scales))
        gd=float(np.max(np.abs(final["gradient_full"]-low["gradient_full"])))
        audit.update(final_scaled_moment_delta_inf=md,final_scaled_gradient_delta_inf=gd,
                     gradient_delta_relative_to_kkt_tolerance=gd/1e-6,
                     serious_integration_conflict=bool(md>1e-5 or gd>1e-5))
        final_valid=True
    except (TimeoutError,ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
        result["failures"].append({"source":"final_audit","kind":type(exc).__name__,"reason":str(exc)})
        final=chosen
        audit["serious_integration_conflict"]=None
    kkt=kval(final);theta=final["theta"].copy()
    audit["polish_completed"]=bool(audit["polish_attempted"] and kkt["status"]=="ok")
    audit["complete"]=bool(audit["reevaluation_complete"] and final_valid)
    audit["polish_required_but_unresolved"]=bool(audit["polish_triggered"] and kkt["status"]!="ok")
    audit["polish_status"]=("not_required" if not audit["polish_triggered"] else
                            "completed" if kkt["status"]=="ok" else "unresolved_kkt")
    value=min(row["objective"] for row in audited)
    ties=[row for row in audited if row["objective"]<=value+cfg["tie_tolerance"]]
    ties_pass=any(kval(row)["status"]=="ok" for row in ties)
    a_started=time.monotonic()
    try:a=background_mean(n,float(theta[0]),float(theta[1]),Q=Qa)
    except (ValueError,ArithmeticError) as exc:
        a=None;result["failures"].append({"source":"background_a","kind":type(exc).__name__,"reason":str(exc)})
    background_wall=time.monotonic()-a_started
    estimate={"c":float(theta[0]),"v":float(theta[1]),"b":float(theta[2]),
              "alpha":float(theta[0]-math.log(n-1)),"tau":math.sqrt(float(theta[1])),"a":a}
    geometry=whitened_geometry(final["jacobian"]/scales[:,None],W,
            active_set=kkt,gradient=final["gradient_full"])
    resources=budget.resources()
    resources.update(scalar_background_calls=1,scalar_background_wall_seconds=background_wall)
    legal=bool(np.isfinite(theta).all() and np.all(theta>=lower) and np.all(theta<=upper))
    budget_ok=bool(not resources["call_cap_exceeded"] and not resources["wall_cap_exceeded_measured"])
    joint=bool(legal and kkt["status"]=="ok" and audit["complete"] and
               audit["serious_integration_conflict"] is False and budget_ok)
    singular=np.linalg.svd(final["jacobian"]/scales[:,None],compute_uv=False)
    weak=bool(not len(singular) or singular[-1]<=cfg["rcond"]*singular[0])
    near=[row for row in audited if row["objective"]<=value+cfg["near_optimal_delta_num"]]
    b_values=sorted(set(float(row["theta"][2]) for row in near))
    result.update(theta=theta,estimate=estimate,legal_output=legal,objective=final["objective"],
        kkt=kkt,optimizer_success=chosen.get("optimizer_success",False),chosen_source=chosen["source"],
        chosen_source_lineage=deepcopy(chosen.get("source_lineage",{})),
        chosen_candidate=deepcopy(final),population_moments=final["values"].copy(),
        population_jacobian=final["jacobian"].copy(),scaled_residual=final["scaled_residual"].copy(),
        gradient_full=final["gradient_full"].copy(),observed_moments=x.copy(),moment_scales=scales.copy(),
        canonical_order=Qa,geometry=geometry,scaled_jacobian_singular_values=singular,
        weak_identification=weak,tied_KKT_pass_exists=ties_pass,
        chosen_failed_despite_tied_pass=bool(kkt["status"]!="ok" and ties_pass),
        boundary={"lower":kkt["active_lower"],"upper":kkt["active_upper"],
                  "exact_b_zero":bool(theta[2]==0),"near_b_zero":bool(theta[2]<=1e-8),
                  "exact_v_zero":bool(theta[1]==0)},
        near_optimal={"delta_num":cfg["near_optimal_delta_num"],"evaluated_b_values":b_values,
            "b_span":[min(b_values),max(b_values)] if b_values else None,
            "scope":"evaluated_candidates_only","is_confidence_interval":False,
            "continuous_hull_is_feasible":False},resources=resources,joint_quality=joint)
    if not legal:result["status"]="no_legal_candidate"
    elif kkt["status"]!="ok":result["status"]="kkt_not_satisfied"
    elif not audit["complete"]:result["status"]="audit_incomplete_with_legal_result"
    elif audit["serious_integration_conflict"]:result["status"]="integration_uncertain"
    elif not budget_ok:result["status"]="budget_cap_exceeded_with_legal_result"
    elif weak:result["status"]="weakly_identified"
    else:result["status"]="ok"
    return result


def solve_ext3_profile_s2r(n,observed,public_config=None,*,start_grid=None,budget=None,
                          population_callback=None,path="R-HYBRID"):
    """Preserve the exact EXT3 profile as public candidates, then full fitting."""
    cfg=validate_s2r_config(public_config)
    if budget is None:budget=S2rBudget(n,cfg,population_callback=population_callback)
    x=_observed_vector(observed,"EXT3-C10")
    lower,upper=public_bounds(n,cfg)
    profile_config={**cfg,"n":int(n),"parameter_bounds":{"lower":lower.tolist(),"upper":upper.tolist()}}
    deadline=min(budget.search_deadline,time.monotonic()+min(8.,.3*cfg["time_limit"]))
    profile=profile_ext3_exact_roots(x,profile_config,population_callback=budget,
            deadline=deadline,max_population_calls=min(100,budget.remaining_calls()))
    fitted=solve_s2r_fixed_weight(n,observed,"EXT3-C10",starts=profile["roots"],
            public_config=cfg,start_grid=start_grid,budget=budget,path=path)
    fitted["resources"]["profile_scalar_root_calls"]=profile["cost"]["alpha_root_calls"]
    fitted["resources"]["profile_absence_evaluations"]=profile["cost"]["absence_evaluations"]
    fitted["resources"]["profile_scalar_cost_scope"]="included_in_search_wall_excluded_from_complete_population_calls"
    fitted.update(exact_profile=profile,multiple_discovered_exact_roots=len(profile["roots"])>1,
                  all_profile_roots_preserved=True)
    return fitted


# Descriptive alias used by study controllers.
solve_box_minimum_distance_s2r=solve_s2r_fixed_weight
