#!/usr/bin/env python3
"""Rebuild required dual-order candidate audit coverage from saved arrays only."""
from pathlib import Path
import json
import numpy as np
from audit_r2 import read, sha, save, csvsave, Checks, canonical, METHODS, SETS, SCALE, CENTER


def main():
    output = Path(__file__).resolve().parent
    root = output.parents[3]
    summary = read(output/"audit_summary.json"); run = Path(summary["run"])
    plan = read(run/"run_plan.json"); checks = Checks(); outputs = []
    for inp in plan["inputs"]:
        old = read(inp["path"]); sid, rep = inp["scenario"]["id"], inp["replicate"]
        for method in METHODS:
            fit = read(run/f"graphs/{sid}/{rep:05d}/{method}.json.gz")["fit"]
            if not fit.get("legal_output"):
                checks.check("illegal_output_no_complete_audit", not fit.get("quadrature_audit", {}).get("complete"), scenario=sid, rep=rep, method=method)
                continue
            context = {"scenario_id": sid, "replicate": rep, "method": method}
            audit = fit["quadrature_audit"]; candidates = fit["candidates"]
            coarse = sorted([c for c in candidates if c["Q"] == 64],
                key=lambda c: (c["objective"], np.linalg.norm(np.asarray(c["theta"])-CENTER)))
            minimum = min(c["objective"] for c in coarse)
            delta = max(1e-10, 1e-6*max(1., abs(minimum)))
            required = [c for c in coarse if c["objective"] <= minimum+delta]
            for face in ("b_lower_face", "v_lower_face", "joint_v_b_lower_face"):
                face_rows = [c for c in coarse if c["source"] == face]
                if face_rows: required.append(min(face_rows, key=lambda c: c["objective"]))
            targets, seen = [], set()
            for candidate in required:
                key = tuple(candidate["theta"])
                if key not in seen: targets.append(candidate); seen.add(key)
            checks.check("rebuild_required_count", len(targets) == audit["required_reevaluation_count"], **context)
            checks.check("rebuild_near_count", sum(c["objective"] <= minimum+delta for c in targets) == audit["near_candidate_count"], **context)
            actual = audit["rows"]
            checks.check("required_prefix_order", [r["theta"] for r in actual] == [r["theta"] for r in targets[:len(actual)]], **context)
            complete = len(actual) == len(targets)
            checks.check("reevaluation_complete_derived", complete == audit["reevaluation_complete"], **context)
            scales = SCALE[SETS[method]]; X = np.asarray(old["observed_moments_recomputed_from_G"])[SETS[method]]
            W = np.asarray(fit["weight"]); triggers = []
            for row, origin in zip(actual, targets):
                high = next(c for c in candidates if c["Q"] == 128 and c["source"] == "quadrature_audit" and c["theta"] == row["theta"])
                low_calc = canonical(origin["theta"], origin["values"], origin["jacobian"], X, W, scales)
                high_calc = canonical(high["theta"], high["values"], high["jacobian"], X, W, scales)
                md = float(np.max(np.abs(np.asarray(high["values"])-np.asarray(origin["values"]))/scales))
                gd = float(np.max(np.abs(high_calc["gradient"]-low_calc["gradient"])))
                checks.close("each_audit_moment_delta", md, row["scaled_moment_delta_inf"], atol=1e-11, **context)
                checks.close("each_audit_gradient_delta", gd, row["scaled_gradient_delta_inf"], atol=1e-9, **context)
                trigger = md > 1e-5 or gd > 1e-5; triggers.append(trigger)
                checks.check("each_audit_requires_polish", trigger == row["requires_polish"], **context)
                checks.check("wrapper_real_source_retained", row["source_lineage"]["source"] == origin["source"], **context)
                checks.check("temporary_faces_not_genuine_equalities", not high["fixed_constraints"], **context)
            checks.check("original_quad_trigger", bool(any(triggers)) == audit["quadrature_trigger"], **context)
            # A successful final Q128/Q64 comparison has both recorded deltas;
            # its values were separately re-evaluated by audit_r2.py --q64.
            final_valid = audit.get("final_scaled_moment_delta_inf") is not None and audit.get("final_scaled_gradient_delta_inf") is not None
            checks.check("complete_flag_derived", bool(complete and final_valid) == audit["complete"], **context)
            outputs.append({**context, "required": len(targets), "reevaluated": len(actual), "final_dual_order_valid": final_valid,
                            "audit_complete": bool(complete and final_valid), "recorded_complete": audit["complete"]})
    failed = [r for r in checks.rows if not r["passed"]]
    value = {"status": "passed" if not failed else "failed", "checks": len(checks.rows), "failed": len(failed),
             "main_fits": len(outputs), "audits_complete": sum(r["audit_complete"] for r in outputs),
             "population_calls": 0, "optimization_calls": 0, "new_simulated_graphs": 0,
             "source_sha256": summary["source_sha256"], "max_absolute_errors": dict(checks.maxima),
             "audit_script_sha256": sha(__file__), "preserved_R2_manifest_sha256": sha(run/"artifact_manifest.json")}
    csvsave(output/"completion_checks.csv", checks.rows); csvsave(output/"completion_coverage.csv", outputs)
    save(output/"completion_summary.json", value); save(output/"completion_failed_checks.json", failed)
    print(json.dumps(value, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__": raise SystemExit(main())
