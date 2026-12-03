"""Measured S2r pipeline accounting and bounded S2d preparation interfaces.

The legacy estimator is unchanged. Missing measurements stay unknown; cached
calibration generation costs are provenance, not current execution time.
Development diagnostic plans and fixtures do not constitute S2d experiments.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import time

import numpy as np


def _number(value, name, *, integer=False, positive=False):
    if value is None:
        return None
    if isinstance(value, bool) or not np.isscalar(value) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite nonnegative number or unknown")
    if value < 0 or (positive and value <= 0) or (integer and int(value) != value):
        raise ValueError(f"invalid {name}")
    return int(value) if integer else float(value)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _cap(wall, limit, reporting_tolerance):
    if wall is None or limit is None:
        return {"exceeded_measured": None, "overage_seconds": None, "exceeded_reporting_tolerance": None}
    overage = max(0., wall - limit)
    return {"exceeded_measured": wall > limit, "overage_seconds": overage,
            "exceeded_reporting_tolerance": overage > reporting_tolerance}


def _tri_any(values):
    return True if any(value is True for value in values) else None if any(value is None for value in values) else False


def measured_stage_record(stage, result=None, *, wall_seconds=None, time_limit=None,
                           call_limit=None, call_scope_id=None, call_ids=None,
                           executed=True, status="completed", exception=None):
    """Adapt measured results without replacing missing quantities with zero.

    A shared counter's cumulative event indices must use the same scope ID
    across stages. Distinct IDs, or a complete ledger, are needed for a
    reproducible distinct-call aggregate. ``population_calls`` counts attempted
    population callbacks including interruptions, as in the S2r budget.
    """
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty name")
    if not isinstance(executed, bool):
        raise ValueError("executed must be an explicit boolean")
    source = result if isinstance(result, dict) else {}
    resources = source.get("resources") or {}
    calibration = source.get("calibration_budget") or {}
    calls = resources.get("population_calls")
    events = resources.get("attempted_evaluations")
    ids = None
    if call_ids is not None:
        ids = [str(v) for v in call_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("a stage call ledger contains duplicate IDs")
        if calls is None:
            calls = len(ids)
        if int(calls) != len(ids):
            raise ValueError("population count differs from the complete call ledger")
    elif call_scope_id is not None and events is not None:
        ids = [str(i) for i in range(len(events))]
        if calls is None:
            calls = len(ids)
        if int(calls) != len(ids):
            raise ValueError("population count differs from attempted evaluation events")
    elif call_scope_id is not None and calls is not None:
        # An explicitly declared scope makes a cumulative prefix count usable.
        ids = [str(i) for i in range(int(calls))]
    if ids is not None and call_scope_id is None:
        raise ValueError("call_ids require an explicit counter scope")
    wall = _number(wall_seconds, "wall_seconds")
    limit = _number(time_limit if time_limit is not None else resources.get("time_limit"), "time_limit", positive=True)
    call_cap = _number(call_limit if call_limit is not None else resources.get("max_population_calls"), "call_limit", integer=True)
    calls = _number(calls, "population_calls", integer=True)
    original = source.get("calibration_original_wall")
    if original is None:
        original = calibration.get("wall_seconds")
    cache_hit = source.get("calibration_cache_hit", source.get("cache_hit"))
    if cache_hit is not None and not isinstance(cache_hit, (bool, np.bool_)):
        raise ValueError("cache_hit must be boolean or unknown")
    cap = _cap(wall, limit, .1)
    return {"stage": stage, "executed": executed, "status": status,
            "wall_seconds": wall, "time_limit": limit, "population_calls": calls,
            "call_limit": call_cap, "call_scope_id": None if call_scope_id is None else str(call_scope_id),
            "call_ids": ids, "call_cap_exceeded_measured": None if calls is None or call_cap is None else calls > call_cap,
            "calibration_original_wall": _number(original, "calibration_original_wall"),
            "calibration_current_lookup_wall": wall if stage == "calibration" else None,
            "cache_hit": None if cache_hit is None else bool(cache_hit),
            "exception": exception, **cap,
            "measurement_scope": "current_actual_stage_including_callback_overhead_and_IO"}


def aggregate_pipeline_resources(records, *, pipeline_wall=None, pipeline_limit=None,
                                  expected_stages=("pilot", "calibration", "refit"),
                                  reporting_tolerance=.1, measurement_scope=None):
    """Aggregate actual measurements; an unknown component remains unknown.

    ``pipeline_wall`` must be an outer measured duration, never the sum of
    child timers. It includes current observation, cold grid construction, IO
    and orchestration. Historical calibration generation time is not added.
    """
    wall = _number(pipeline_wall, "pipeline_wall")
    limit = _number(pipeline_limit, "pipeline_limit", positive=True)
    tolerance = _number(reporting_tolerance, "reporting_tolerance")
    if tolerance is None:
        raise ValueError("reporting_tolerance must be known")
    if isinstance(records, dict):
        records = list(records.values())
    records = deepcopy(list(records))
    names = [r["stage"] for r in records]
    if len(set(names)) != len(names):
        raise ValueError("stage names must be unique; do not sum duplicated snapshots")
    by_stage = {r["stage"]: r for r in records}
    expected = tuple(expected_stages)
    stages = {}
    for name in set(names) | set(expected):
        record = by_stage.get(name)
        stages[name] = _cap(record.get("wall_seconds"), record.get("time_limit"), tolerance) if record else _cap(None, None, tolerance)
    required_caps = [stages[name]["exceeded_measured"] for name in expected]
    reporting_caps = [stages[name]["exceeded_reporting_tolerance"] for name in expected]
    all_calls = set()
    calls_complete = True
    executed_count = 0
    for record in records:
        if not record.get("executed"):
            continue
        executed_count += 1
        ids, scope = record.get("call_ids"), record.get("call_scope_id")
        if ids is None or scope is None:
            # Pure timing stages explicitly record a known zero-call ledger.
            calls_complete = False
        else:
            all_calls.update((str(scope), str(i)) for i in ids)
    if any(name not in by_stage for name in expected):
        calls_complete = False
    output = {"pipeline_wall": wall, "pipeline_limit": limit,
              "pipeline_wall_cap_exceeded_measured": _cap(wall, limit, tolerance)["exceeded_measured"],
              "pipeline_wall_overage_seconds": _cap(wall, limit, tolerance)["overage_seconds"],
              "pipeline_wall_cap_exceeded_reporting_tolerance": _cap(wall, limit, tolerance)["exceeded_reporting_tolerance"],
              "stage_wall_cap_exceeded_measured": _tri_any(required_caps),
              "pipeline_stage_wall_cap_exceeded": _tri_any(required_caps),
              "stage_wall_cap_exceeded_reporting_tolerance": _tri_any(reporting_caps),
              "stage_wall_overage_seconds": {name: stages[name]["overage_seconds"] for name in sorted(stages)},
              "stage_resource_quality": stages,
              "distinct_executed_stage_calls": len(all_calls) if calls_complete else None,
              "distinct_known_call_ids": len(all_calls), "call_ledger_complete": calls_complete,
              "executed_stage_count": executed_count,
              "unexecuted_stage_status": {name: by_stage.get(name, {}).get("status", "unknown_missing_measurement")
                                          for name in expected if not by_stage.get(name, {}).get("executed", False)},
              "reporting_tolerance_seconds": tolerance,
              "measurement_scope": measurement_scope or "unknown_outer_timer_scope",
              "historical_calibration_generation_added_to_pipeline_wall": False,
              "cooperative_deadline": True, "hard_realtime": False,
              "records": records}
    for name in ("pilot", "refit"):
        record = by_stage.get(name, {})
        output.update({f"{name}_wall_seconds": record.get("wall_seconds"), f"{name}_time_limit": record.get("time_limit"),
                       f"{name}_calls": record.get("population_calls"), f"{name}_call_limit": record.get("call_limit")})
    cal, grid = by_stage.get("calibration", {}), by_stage.get("grid", {})
    output.update(calibration_original_wall=cal.get("calibration_original_wall"),
                  calibration_current_lookup_wall=cal.get("wall_seconds"), calibration_limit=cal.get("time_limit"),
                  cache_hit=cal.get("cache_hit"), grid_build_wall=grid.get("wall_seconds"),
                  grid_build_calls=grid.get("population_calls"),
                  observation_wall=by_stage.get("observe", {}).get("wall_seconds"),
                  current_IO_wall=by_stage.get("IO", {}).get("wall_seconds"))
    return output


class PipelineResourceRecorder:
    """Outer stopwatch plus exception-preserving measured child operations.

    Construct before observation/grid/IO. Pass a counter scope when population
    calls are known. For zero-call stages pass ``call_ids=()`` with a scope;
    the recorder never guesses that an arbitrary operation does no population
    work. A failed operation with no ledger retains unknown calls.
    """
    def __init__(self, pipeline_limit, *, clock=None):
        self.clock = time.monotonic if clock is None else clock
        self.pipeline_limit = _number(pipeline_limit, "pipeline_limit", positive=True)
        self.started = self.clock()
        self.records = {}
        self.finished_wall = None

    def run(self, stage, operation, *, time_limit=None, call_limit=None, call_scope_id=None,
            call_ids=None, ledger_callback=None):
        if stage in self.records or self.finished_wall is not None:
            raise ValueError("stage already recorded or pipeline already closed")
        started = self.clock()
        result = None
        status, failure = "completed", None
        try:
            result = operation()
            return result
        except BaseException as exc:
            status, failure = "failed", {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            elapsed = self.clock() - started
            try:
                final_ids = ledger_callback() if ledger_callback is not None else call_ids
                self.records[stage] = measured_stage_record(stage, result, wall_seconds=elapsed,
                    time_limit=time_limit, call_limit=call_limit, call_scope_id=call_scope_id,
                    call_ids=final_ids, status=status, exception=failure)
            except Exception as measurement_error:
                # A secondary measurement failure must not conceal the actual
                # optimization/calibration exception. Preserve time and unknown
                # counts and expose the measurement issue independently.
                self.records[stage] = measured_stage_record(stage, wall_seconds=elapsed,
                    time_limit=time_limit, call_limit=call_limit, status=status, exception=failure)
                self.records[stage]["measurement_error"] = {
                    "type": type(measurement_error).__name__, "message": str(measurement_error)}
                if failure is None:
                    raise

    def not_run(self, stage, reason):
        if stage in self.records or self.finished_wall is not None:
            raise ValueError("stage already recorded or pipeline already closed")
        self.records[stage] = measured_stage_record(stage, executed=False, status=f"not_run:{reason}")

    def finish(self, *, expected_stages=("pilot", "calibration", "refit"), reporting_tolerance=.1):
        if self.finished_wall is None:
            self.finished_wall = self.clock() - self.started
        return aggregate_pipeline_resources(self.records, pipeline_wall=self.finished_wall,
            pipeline_limit=self.pipeline_limit, expected_stages=expected_stages,
            reporting_tolerance=reporting_tolerance,
            measurement_scope="outer_current_actual_pipeline_including_observation_grid_IO_and_orchestration")


def development_diagnostic_plan(master_seed, graph_hash, source_hash, *, subset_manifest_hash,
                                 forbidden_seeds=(), sensitivity_R=(32, 64, 128),
                                 public_grid_variants=("frozen_primary",)):
    """Freeze D2/D6/D7 role-separated seed lists; does not simulate or fit.

    Graph-only hash/source/subset identities determine the plan. No scenario,
    latent object, generation parameter or true-theta initialization is accepted.
    D7's subset and grid variants must be fixed before evaluating DEV risk.
    """
    if isinstance(master_seed, bool) or int(master_seed) != master_seed or master_seed < 0:
        raise ValueError("master_seed must be a nonnegative integer")
    for name, value in (("graph_hash", graph_hash), ("source_hash", source_hash), ("subset_manifest_hash", subset_manifest_hash)):
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} must be a lowercase SHA256 identity")
    rs, grids = tuple(sensitivity_R), tuple(public_grid_variants)
    if rs != (32, 64, 128) or not grids or len(set(grids)) != len(grids) or any(not isinstance(g, str) or not g for g in grids):
        raise ValueError("D7 uses the frozen R32/64/128 and unique public grid labels")
    identity = {"schema": "S2r-development-preparation-v1", "master_seed": int(master_seed),
                "graph_hash": graph_hash, "source_hash": source_hash, "subset_manifest_hash": subset_manifest_hash}
    cases = [{"diagnostic": "D2", "role": "independent_actual_pilot_direct_R64", "R": 64, "start_source": "actual_pilot", "grid": "frozen_primary"},
             {"diagnostic": "D6", "role": "second_independent_refresh_R64", "R": 64, "start_source": "actual_first_refit", "grid": "frozen_primary"}]
    cases += [{"diagnostic": "D7", "role": f"sensitivity_R{r}_{grid}", "R": r,
               "start_source": "actual_pilot", "grid": grid} for grid in grids for r in rs]
    seen, forbidden = set(), set(map(int, forbidden_seeds))
    for case in cases:
        case["seeds"] = [int(_hash({**identity, "namespace": "S2r-S2d-preparation-calibration", "role": case["role"], "replicate": rep})[:16], 16)
                         for rep in range(case["R"])]
        current = set(case["seeds"])
        if len(current) != case["R"] or current & seen or current & forbidden:
            raise ValueError("calibration seed collision; stop rather than silently rederive")
        seen.update(current)
        case.update(status="not_run", actual_performance_status="not_run", source_hash=source_hash,
                    graph_hash=graph_hash, target_truth_accessed=False, same_weight_objective_comparison=False)
    return {**identity, "cases": cases, "plan_hash": _hash({**identity, "cases": cases}),
            "status": "prepared_not_run", "new_simulated_graphs": 0, "actual_performance_status": "not_run",
            "independent_seeds_remove_pilot_adaptivity": False}


def execute_diagnostic_fixture(case, observed, starting_theta, *, start_source,
                                calibration_callback, refit_callback):
    """Exercise one prepared D2/D6/D7 interface using explicit mock callbacks.

    This helper is deliberately fixture-only. A future admitted S2d controller
    must implement actual calibration/time budgets, store all raw simulations,
    and keep its own stage gate. A new refresh weight defines a new objective.
    """
    if case.get("diagnostic") not in ("D2", "D6", "D7") or case.get("status") != "not_run":
        raise ValueError("a prepared unexecuted diagnostic case is required")
    if start_source != case["start_source"]:
        raise ValueError("diagnostic start must come from its predeclared actual pipeline stage")
    x, theta = np.asarray(observed, dtype=float), np.asarray(starting_theta, dtype=float)
    if x.ndim != 1 or theta.shape != (3,) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(theta)):
        raise ValueError("finite observed moments and a public fitted (c,v,b) start are required")
    calibration = calibration_callback(theta.copy(), tuple(case["seeds"]), case["R"], case["grid"])
    weight = np.asarray(calibration["weight"], dtype=float)
    if weight.shape != (len(x), len(x)) or not np.all(np.isfinite(weight)) or not np.allclose(weight, weight.T):
        raise ValueError("fixture calibration must supply a finite symmetric fixed weight")
    np.linalg.cholesky(weight)
    frozen = weight.copy()
    fit = refit_callback(x.copy(), frozen.copy(), theta.copy())
    return {"diagnostic": case["diagnostic"], "role": case["role"], "status": "fixture_executed",
            "actual_performance_status": "not_run", "new_actual_simulated_graphs": 0,
            "fixture_calibration": calibration, "fixture_fit": fit,
            "fixed_weight_hash": _hash(frozen.tolist()), "objective_comparison_across_weights": None,
            "refresh_is_new_fixed_weight_target": case["diagnostic"] == "D6",
            "independent_seeds_remove_pilot_adaptivity": False}
