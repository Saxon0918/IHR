"""Resource fixtures are accounting checks, never real S2d performance runs."""
import numpy as np
import pytest

from ihr.stage4_s2r_resources import (
    measured_stage_record, aggregate_pipeline_resources, PipelineResourceRecorder,
    development_diagnostic_plan, execute_diagnostic_fixture,
)


class FakeClock:
    def __init__(self):
        self.value = 0.
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += seconds


def _solver_result(calls, limit=300):
    return {"legal_output": True, "resources": {
        "population_calls": calls, "max_population_calls": limit,
        "attempted_evaluations": [{"completed": i % 2 == 0} for i in range(calls)]}}


def test_outer_wall_includes_observation_cold_grid_IO_and_uninstrumented_overhead():
    clock = FakeClock()
    recorder = PipelineResourceRecorder(30., clock=clock)
    def stage(seconds, value):
        def operation():
            clock.advance(seconds)
            return value
        return operation
    recorder.run("observe", stage(.4, None), call_scope_id="observe", call_ids=())
    recorder.run("grid", stage(1.3, _solver_result(20)), call_scope_id="public-grid")
    recorder.run("IO", stage(.2, None), call_scope_id="IO", call_ids=())
    recorder.run("pilot", stage(5., _solver_result(60, 120)), time_limit=12., call_scope_id="pilot")
    recorder.run("calibration", stage(2., {"calibration_budget": {"wall_seconds": 1.8},
                  "calibration_cache_hit": False}), time_limit=3., call_scope_id="calibration", call_ids=())
    recorder.run("refit", stage(6., _solver_result(80, 180)), time_limit=15., call_scope_id="refit")
    clock.advance(.7)  # controller work between measured child operations
    out = recorder.finish()
    assert out["pipeline_wall"] == pytest.approx(15.6)
    assert out["pilot_wall_seconds"] == 5.
    assert out["pilot_time_limit"] == 12.
    assert out["pilot_calls"] == 60 and out["pilot_call_limit"] == 120
    assert out["refit_wall_seconds"] == 6. and out["refit_time_limit"] == 15.
    assert out["refit_calls"] == 80 and out["refit_call_limit"] == 180
    assert out["calibration_original_wall"] == 1.8
    assert out["calibration_current_lookup_wall"] == 2.
    assert out["grid_build_wall"] == pytest.approx(1.3) and out["grid_build_calls"] == 20
    assert out["distinct_executed_stage_calls"] == 160
    assert out["stage_wall_cap_exceeded_measured"] is False
    assert not out["historical_calibration_generation_added_to_pipeline_wall"]
    assert not out["hard_realtime"]
    assert "observation_grid_IO" in out["measurement_scope"]


def test_warm_calibration_does_not_recharge_historical_generation_time():
    rows = [measured_stage_record("pilot", _solver_result(30), wall_seconds=1., time_limit=12., call_scope_id="pilot"),
            measured_stage_record("calibration", {"calibration_budget": {"wall_seconds": 2.9},
                "calibration_cache_hit": True}, wall_seconds=.001, time_limit=3., call_scope_id="calibration", call_ids=()),
            measured_stage_record("refit", _solver_result(40), wall_seconds=2., time_limit=15., call_scope_id="refit")]
    out = aggregate_pipeline_resources(rows, pipeline_wall=3.2, pipeline_limit=30.)
    assert out["calibration_original_wall"] == 2.9
    assert out["calibration_current_lookup_wall"] == .001 and out["cache_hit"] is True
    assert out["pipeline_wall"] == 3.2
    assert out["distinct_executed_stage_calls"] == 70


def test_missing_measurements_stay_unknown_instead_of_default_false_or_zero():
    out = aggregate_pipeline_resources([], pipeline_limit=30.)
    assert out["stage_wall_cap_exceeded_measured"] is None
    assert out["pipeline_stage_wall_cap_exceeded"] is None
    assert out["pipeline_wall_cap_exceeded_measured"] is None
    assert out["pilot_calls"] is None and out["refit_wall_seconds"] is None
    assert out["calibration_original_wall"] is None and out["cache_hit"] is None
    assert out["distinct_executed_stage_calls"] is None
    assert out["unexecuted_stage_status"] == {"pilot": "unknown_missing_measurement", "calibration": "unknown_missing_measurement", "refit": "unknown_missing_measurement"}
    # A known violation remains true even if another stage is unmeasured.
    row = measured_stage_record("pilot", wall_seconds=13., time_limit=12.)
    partial = aggregate_pipeline_resources([row], pipeline_wall=13., pipeline_limit=30.)
    assert partial["stage_wall_cap_exceeded_measured"] is True


def test_cooperative_deadline_records_strict_and_reporting_tolerance_overruns():
    row = measured_stage_record("pilot", _solver_result(121, 120), wall_seconds=12.04, time_limit=12., call_scope_id="pilot")
    out = aggregate_pipeline_resources([row], pipeline_wall=30.04, pipeline_limit=30., expected_stages=("pilot",))
    assert out["stage_wall_cap_exceeded_measured"] is True
    assert out["stage_wall_overage_seconds"]["pilot"] == pytest.approx(.04)
    assert out["stage_wall_cap_exceeded_reporting_tolerance"] is False
    assert out["pipeline_wall_cap_exceeded_measured"] is True
    assert out["pipeline_wall_cap_exceeded_reporting_tolerance"] is False
    assert row["call_cap_exceeded_measured"] is True
    long = aggregate_pipeline_resources([row], pipeline_wall=30.11, pipeline_limit=30., expected_stages=("pilot",))
    assert long["pipeline_wall_cap_exceeded_reporting_tolerance"] is True


def test_distinct_calls_deduplicate_cumulative_shared_budget_event_prefixes():
    first = measured_stage_record("pilot", _solver_result(10), wall_seconds=1., time_limit=12., call_scope_id="shared")
    second = measured_stage_record("refit", _solver_result(14), wall_seconds=1., time_limit=15., call_scope_id="shared")
    out = aggregate_pipeline_resources([first, second], pipeline_wall=2., pipeline_limit=30., expected_stages=("pilot", "refit"))
    assert out["distinct_executed_stage_calls"] == 14  # not 10+14
    independent = dict(second, call_scope_id="independent")
    other = aggregate_pipeline_resources([first, independent], pipeline_wall=2., pipeline_limit=30., expected_stages=("pilot", "refit"))
    assert other["distinct_executed_stage_calls"] == 24
    incomplete = measured_stage_record("refit", _solver_result(14), wall_seconds=1., time_limit=15.)
    unknown = aggregate_pipeline_resources([first, incomplete], pipeline_wall=2., pipeline_limit=30., expected_stages=("pilot", "refit"))
    assert unknown["distinct_executed_stage_calls"] is None


def test_interrupted_stage_keeps_actual_time_attempted_ledger_and_original_exception():
    clock = FakeClock()
    recorder = PipelineResourceRecorder(30., clock=clock)
    calls = []
    def fails():
        calls.extend(["complete", "interrupted"])
        clock.advance(12.2)
        raise TimeoutError("cooperative callback interrupted")
    with pytest.raises(TimeoutError, match="cooperative callback"):
        recorder.run("pilot", fails, time_limit=12., call_limit=120, call_scope_id="pilot",
                     ledger_callback=lambda: calls)
    recorder.not_run("calibration", "pilot_failed")
    recorder.not_run("refit", "pilot_failed")
    out = recorder.finish()
    assert out["pilot_calls"] == 2 and out["pilot_wall_seconds"] == 12.2
    assert out["stage_wall_cap_exceeded_measured"] is True
    assert out["refit_calls"] is None
    assert out["unexecuted_stage_status"]["refit"] == "not_run:pilot_failed"
    assert out["records"][0]["exception"]["type"] == "TimeoutError"
    assert out["distinct_executed_stage_calls"] == 2
    with pytest.raises(ValueError, match="closed"):
        recorder.run("IO", lambda: None)


def test_duplicate_snapshots_and_inconsistent_call_ledgers_are_rejected():
    row = measured_stage_record("pilot", _solver_result(3), wall_seconds=1., call_scope_id="pilot")
    with pytest.raises(ValueError, match="unique"):
        aggregate_pipeline_resources([row, row])
    with pytest.raises(ValueError, match="differs"):
        measured_stage_record("pilot", _solver_result(3), call_scope_id="pilot", call_ids=["1", "2"])
    with pytest.raises(ValueError, match="scope"):
        measured_stage_record("pilot", call_ids=["1"])
    with pytest.raises(ValueError, match="duplicate"):
        measured_stage_record("pilot", call_scope_id="pilot", call_ids=["1", "1"])


def test_measurement_error_does_not_mask_original_numerical_failure():
    clock = FakeClock()
    recorder = PipelineResourceRecorder(30., clock=clock)
    def fails():
        clock.advance(.5)
        raise ArithmeticError("original numerical failure")
    def broken_ledger():
        raise ValueError("broken call counter")
    with pytest.raises(ArithmeticError, match="original numerical"):
        recorder.run("pilot", fails, time_limit=12., ledger_callback=broken_ledger)
    record = recorder.records["pilot"]
    assert record["wall_seconds"] == .5
    assert record["population_calls"] is None
    assert record["exception"]["type"] == "ArithmeticError"
    assert record["measurement_error"]["type"] == "ValueError"


@pytest.mark.parametrize("bad", [-1., np.inf, np.nan, True])
def test_invalid_resource_measurements_are_not_silently_normalized(bad):
    with pytest.raises(ValueError):
        measured_stage_record("pilot", wall_seconds=bad)


def _plan():
    return development_diagnostic_plan(20261203093, "a" * 64, "b" * 64, subset_manifest_hash="c" * 64)


def test_D2_D6_D7_plans_are_fixed_role_separated_and_actual_performance_not_run():
    first, second = _plan(), _plan()
    assert first == second
    assert first["status"] == "prepared_not_run" and first["new_simulated_graphs"] == 0
    assert first["actual_performance_status"] == "not_run"
    assert [case["R"] for case in first["cases"]] == [64, 64, 32, 64, 128]
    flattened = [seed for case in first["cases"] for seed in case["seeds"]]
    assert len(flattened) == len(set(flattened))
    assert not first["independent_seeds_remove_pilot_adaptivity"]
    with pytest.raises(ValueError, match="collision"):
        development_diagnostic_plan(20261203093, "a" * 64, "b" * 64,
            subset_manifest_hash="c" * 64, forbidden_seeds=[flattened[0]])
    with pytest.raises(TypeError):
        development_diagnostic_plan(20261203093, "a" * 64, "b" * 64,
            subset_manifest_hash="c" * 64, true_b=1.)


def test_D6_fixture_uses_actual_refit_start_and_never_cross_weight_objective_descent():
    case = _plan()["cases"][1]
    seen = {}
    def calibration(theta, seeds, R, grid):
        seen["calibration"] = (theta.copy(), seeds, R, grid)
        return {"weight": np.diag([2., 3.]), "status": "fixture"}
    def refit(observed, weight, theta):
        seen["refit"] = (observed.copy(), weight.copy(), theta.copy())
        return {"objective": .1, "theta": theta.copy(), "legal_output": True}
    out = execute_diagnostic_fixture(case, [1., 2.], [.2, .3, .4], start_source="actual_first_refit",
                                      calibration_callback=calibration, refit_callback=refit)
    assert np.array_equal(seen["calibration"][0], [.2, .3, .4])
    assert seen["calibration"][1] == tuple(case["seeds"])
    assert out["status"] == "fixture_executed" and out["actual_performance_status"] == "not_run"
    assert out["new_actual_simulated_graphs"] == 0
    assert out["refresh_is_new_fixed_weight_target"]
    assert out["objective_comparison_across_weights"] is None
    with pytest.raises(ValueError, match="predeclared"):
        execute_diagnostic_fixture(case, [1., 2.], [.2, .3, .4], start_source="actual_pilot",
                                   calibration_callback=calibration, refit_callback=refit)
