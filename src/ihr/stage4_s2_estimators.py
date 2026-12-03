"""Graph-only S2 interfaces; target truth is connected only by EVAL modules.

The immutable public bank is independent simulation calibration. A pilot from
the target graph still makes its resulting weight adaptive to that graph.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data import Graph
from .io import content_hash
from .stage4_s1_simulation import observed_statistics
from .stage4_s2_population import MOMENT_SETS
from .stage4_s2_bank import (FrozenBank, validate_public_config, graph_only_hash,
                            lookup_pilot_covariance)
from .stage4_s2_solver import (public_start_grid, solve_ext3_profile,
                              solve_box_minimum_distance)


ESTIMATOR_VERSION = "S2-graph-only-v1"


def _observe(graph, config):
    cfg = validate_public_config(config)
    if not isinstance(graph, Graph) or graph.n < 3:
        raise TypeError("S2 estimators accept only an observed Graph with n>=3")
    return cfg, np.asarray(observed_statistics(graph), float), graph_only_hash(graph)


def _base(graph, cfg, gh, name, started):
    return {"n": graph.n, "method": name, "version": ESTIMATOR_VERSION,
            "information_regime": "graph_only", "graph_hash": gh,
            "public_config_hash": content_hash(cfg), "truth_accessed": False,
            "randomness_uses_truth_hash": False, "random_restarts_used": False,
            "global_certified": False, "started_monotonic": started}


def _finish(base, fit, started, *, fallback=None, stages=None, calibration=None):
    out = {**base, **fit, "information_regime": "graph_only",
           "method": base["method"], "fallback": fallback,
           "pipeline_stages": stages or {}, "calibration": calibration,
           "pipeline_wall_seconds": time.monotonic()-started}
    out.pop("started_monotonic", None)
    out["native_legal_output"] = bool(fit.get("legal_output")) and fallback is None
    return out


def _remaining_cfg(cfg, started, used):
    seconds = cfg["time_limit"]-(time.monotonic()-started)
    calls = cfg["max_population_calls"]-int(used)
    if seconds <= .05 or calls < 3:
        return None
    return {**cfg, "time_limit": seconds, "max_population_calls": calls,
            "max_nfev": min(cfg["max_nfev"], calls)}


def _calls(fit):
    return int((fit.get("resources") or {}).get("population_calls", 0))


def fit_common(graph, public_config=None, rng=None, *, moment_set="RE3", bank=None):
    """Common finite-box I-weight comparator, with no target truth input."""
    if moment_set not in ("RE3", "RE4", "EXT5-C10"):
        raise ValueError("Common comparators are RE3, RE4 and EXT5-C10")
    if bank is not None and not isinstance(bank, FrozenBank):
        raise TypeError("Only typed FrozenBank may be passed")
    started = time.monotonic(); cfg, all_x, gh = _observe(graph, public_config)
    grid = public_start_grid(graph.n, cfg)
    fit = solve_box_minimum_distance(graph.n, all_x[list(MOMENT_SETS[moment_set])],
        moment_set, public_config=cfg, start_grid=grid)
    out = _finish(_base(graph, cfg, gh, f"COMMON-{moment_set}-I", started), fit, started)
    out["total_population_calls"] = _calls(fit)
    return out


def fit_ext3(graph, public_config=None, rng=None):
    """N1: exact-branch candidates followed by the full three-moment objective."""
    started = time.monotonic(); cfg, all_x, gh = _observe(graph, public_config)
    grid = public_start_grid(graph.n, cfg)
    fit = solve_ext3_profile(graph.n, all_x[list(MOMENT_SETS["EXT3-C10"])],
                             cfg, start_grid=grid)
    stages = {"native_profile": fit}; fallback = None
    if not fit.get("legal_output"):
        remaining = _remaining_cfg(cfg, started, _calls(fit))
        if remaining is not None:
            common = solve_box_minimum_distance(graph.n, all_x[:3], "RE3",
                public_config=remaining, start_grid=grid)
            stages["common_RE3_fallback"] = common
            if common.get("legal_output"):
                fit = common; fallback = "EXT3_to_common_RE3_no_native_legal_output"
    out = _finish(_base(graph, cfg, gh, "EXT3-PROFILE", started), fit, started,
                  fallback=fallback, stages=stages)
    out.update(total_population_calls=sum(_calls(s) for s in stages.values()),
               planned_population_call_cap=cfg["max_population_calls"],
               planned_pipeline_wall_cap=cfg["time_limit"],
               pipeline_wall_cap_exceeded=out["pipeline_wall_seconds"]>cfg["time_limit"]+.1)
    return out


def fit_ext5(graph, public_config=None, bank=None, rng=None, *, evidence_dir=None):
    """N2: EXT5 I pilot, independent pilot calibration, one fixed-W refit.

    Pilot gets40% of time/calls, refit50% of time/60% of calls; the remaining
    10% time is reserved for calibration/observation. Cache hits do not transfer
    extra optimization time or calls. Targets never compete for
    a mutable shared-node or first-come calibration quota. Repeated lookups of
    the same public G/pilot/version reproduce identical calibration seeds.
    """
    started = time.monotonic(); cfg, all_x, gh = _observe(graph, public_config)
    if bank is None: bank = FrozenBank(version=cfg["bank_version"])
    if not isinstance(bank, FrozenBank):
        raise TypeError("Graph-only EXT5 accepts a typed public FrozenBank")
    grid = public_start_grid(graph.n, cfg)
    ix = list(MOMENT_SETS["EXT5-C10"]); x = all_x[ix]
    pilot_cfg = {**cfg, "time_limit": .4*cfg["time_limit"],
                 "max_population_calls": max(3, int(.4*cfg["max_population_calls"]))}
    pilot = solve_box_minimum_distance(graph.n, x, "EXT5-C10",
        public_config=pilot_cfg, start_grid=grid)
    stages = {"pilot": pilot}; used = _calls(pilot); calibration = None
    fit = pilot; fallback = None
    if pilot.get("legal_output"):
        remaining = _remaining_cfg(cfg, started, used)
        if remaining is not None:
            # Never clip an out-of-bank pilot or borrow a S1 true-theta node.
            calibration = lookup_pilot_covariance(pilot["theta"], graph.n, bank, cfg, gh,
                moment_indices=ix, allow_direct=cfg["allow_direct_calibration"],
                evidence_dir=Path(evidence_dir) if evidence_dir is not None else None,
                time_limit=.1*cfg["time_limit"])
            weight = calibration.get("weight_scaled")
            if calibration.get("calibration_status") in ("resource_failure", "calibration_failure"):
                weight = None
            refit_time = .5*cfg["time_limit"]
            refit_calls = max(3, int(.6*cfg["max_population_calls"]))
            # A successful fixed-budget calibration follows the same refit
            # plan on cold and warm cache. Actual stage/total overruns remain
            # resource quality flags, never extra optimization allowance.
            if weight is not None and used+refit_calls <= cfg["max_population_calls"]:
                fixed_refit_cfg = {**cfg, "time_limit": refit_time,
                    "max_population_calls": refit_calls, "max_nfev": min(cfg["max_nfev"], refit_calls)}
                weighted = solve_box_minimum_distance(graph.n, x, "EXT5-C10", weight,
                    starts=[pilot["theta"]], public_config=fixed_refit_cfg, start_grid=grid)
                stages["fixed_weight_refit"] = weighted; used += _calls(weighted)
                if weighted.get("legal_output"):
                    fit = weighted
                    if calibration.get("weight_fallback"):
                        fallback = "identity_working_weight"
                else:
                    fallback = "EXT5_weighted_to_legal_pilot"
            else:
                fallback = "EXT5_to_pilot_calibration_or_pipeline_budget"
        else:
            fallback = "EXT5_to_pilot_pipeline_budget"
    else:
        remaining = _remaining_cfg(cfg, started, used)
        if remaining is not None:
            common = solve_box_minimum_distance(graph.n, all_x[:3], "RE3",
                public_config=remaining, start_grid=grid)
            stages["common_RE3_fallback"] = common; used += _calls(common)
            if common.get("legal_output"):
                fit = common; fallback = "EXT5_to_common_RE3_no_legal_pilot"
    result = _finish(_base(graph, cfg, gh, "EXT5-FGMM", started), fit, started,
                      fallback=fallback, stages=stages, calibration=calibration)
    result.update(bank_hash=bank.bank_hash, weight_updates=1 if "fixed_weight_refit" in stages else 0,
        total_population_calls=used, planned_population_call_cap=cfg["max_population_calls"],
        planned_pipeline_wall_cap=cfg["time_limit"], pilot_budget_fraction=.4,
        refit_wall_fraction=.5, refit_call_fraction=.6, calibration_wall_reserve_fraction=.1,
        unused_stage_budget_transferred=False,
        pipeline_wall_cap_exceeded=result["pipeline_wall_seconds"]>cfg["time_limit"]+.1,
        weight_adaptive_to_target_graph=True, independent_simulation_does_not_remove_pilot_dependence=True)
    return result
