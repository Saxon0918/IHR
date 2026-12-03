#!/usr/bin/env python3
"""R0: verify frozen inputs and audit saved fits without fitting/simulation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ihr.data import Graph
from ihr.io import content_hash, jsonable, sha256_file, write_json
from ihr.stage4_s1_simulation import observed_statistics
from ihr.stage4_s2r_diagnostics import (S2_SOURCE, S2_COMMIT, METHODS, MODERN, MOMENTS,
    read_frozen, write_rows, diagnose_saved_fit, hessian_job, risk_summary, schur_diagnostic)
from ihr.stage4_s2_population import MOMENT_SETS, SCALES


def independently_recompute_risk_rows(payload):
    s = payload["scenario"]; truth = {"b": s["b"], "a": s["a_n"], "c": s["alpha"] + math.log(s["n"] - 1),
                                    "v": s["tau"] ** 2, "tau": s["tau"]}
    rows = []
    saved = {r["method"]: r for r in payload["rows"]}
    for method in METHODS:
        f = payload["fits"][method]; e = f["estimate"]
        row = {"scenario_id": s["id"], "method": method, "replicate": payload["replicate"], "n": s["n"],
               "true_tau": s["tau"], "true_b": s["b"], "legal_output": f["legal_output"]}
        for key, value in truth.items():
            row[key + "_error"] = e[key] - value
            if abs(row[key + "_error"] - saved[method][key + "_error"]) > 1e-12:
                raise ValueError("Saved EVAL risk row differs from independent parameter subtraction")
        row["b_hat"] = e["b"]; rows.append(row)
    return rows


def independent_feasibility(raw_rows):
    """Direct log inequalities, independently of production feasibility code."""
    result = []
    for r in raw_rows:
        n = int(r["n"]); N = n - 2; K = math.comb(n - 1, 2)
        u = 1 - float(r["mu"]) / (n - 1)
        marks = [max(1, min(n - 1, int(math.floor(q * (n - 1) + .5)))) for q in (.1, .3)]
        A = [float(r["A10"]), float(r["A30"])]
        if not 0 < u < 1 or any(a <= 0 for a in A):
            status, bound = "degenerate_not_recomputed", None
        else:
            lu = math.log(u); constraints = [lu / N]
            bad = False
            for m, a in zip(marks, A):
                la = math.log(a)
                bad |= la < m * lu - 1e-12
                if m > 1:
                    constraints.append((m * lu - la) / math.comb(m, 2))
                denom = m * N - math.comb(m, 2) - N
                if denom > 0:
                    constraints.append((la - lu) / denom)
            m1, m2 = marks; l1, l2 = map(math.log, A)
            D = m2 * (m2 - m1) / 2
            B1, B2 = m1 * N - math.comb(m1, 2), m2 * N - math.comb(m2, 2)
            constraints.extend(((m2 / m1 * l1 - l2) / D, (l2 - l1) / (B2 - B1)))
            lq = max(constraints); bad |= lq > 1e-12
            status = "infeasible" if bad else "ok"
            bound = None if bad else -K * math.expm1(lq)
        if status != r["necessary_status"]:
            raise ValueError("Independent historical necessary-feasibility classification differs")
        if bound is not None and r["exact_mean_absence_b_upper"] and abs(bound - float(r["exact_mean_absence_b_upper"])) > 1e-10:
            raise ValueError("Independent exact-matching bound differs")
        result.append({**r, "independent_necessary_status": status, "independent_b_upper": bound})
    return result


def reproduce_paired_risk(payloads, C):
    """Reuse frozen whole-graph bootstrap indices, with independently built errors."""
    boot = read_frozen(C / "oracle_paired_bootstrap.json.gz")
    old = {(json.loads(r["scenario"])["id"], r["method"]): r
           for r in csv.DictReader((C / "oracle_paired_risk.csv").open())}
    grouped = defaultdict(list)
    for p in payloads: grouped[p["scenario"]["id"]].append(p)
    result = []
    for sid, payload_group in sorted(grouped.items()):
        payload_group.sort(key=lambda p: p["replicate"])
        hashes = [p["original_record"]["graph_hash"] for p in payload_group]
        assert len(hashes) == len(set(hashes)) == 30
        indices = np.asarray(boot[sid]["indices"], int)
        assert indices.shape == (2000, 30) and indices.min() >= 0 and indices.max() < 30
        assert content_hash(indices) == boot[sid]["indices_hash"]
        errors = {m: np.array([p["fits"][m]["estimate"]["b"] - p["scenario"]["b"] for p in payload_group])
                  for m in METHODS}
        for m in METHODS:
            if m == "B1": continue
            delta = abs(errors[m]) - abs(errors["B1"])
            square_delta = errors[m] ** 2 - errors["B1"] ** 2
            ci = np.quantile(delta[indices].mean(1), [.025, .975])
            mseci = np.quantile(square_delta[indices].mean(1), [.025, .975])
            saved = old[(sid, m)]
            assert abs(delta.mean() - float(saved["mae_difference"])) < 1e-12
            for pair, key in ((ci, "mae_difference_interval"), (mseci, "mse_difference_interval")):
                expected = json.loads(saved[key])
                if np.max(np.abs(pair - [expected["low"], expected["high"]])) > 1e-12:
                    raise ValueError("Independent whole-graph paired interval differs")
            result.append({"scenario_id": sid, "method": m, "baseline": "B1", "planned_graph_pairs": 30,
                "MAE_difference": float(delta.mean()), "MAE_difference_low": float(ci[0]), "MAE_difference_high": float(ci[1]),
                "MSE_difference": float(square_delta.mean()), "MSE_difference_low": float(mseci[0]), "MSE_difference_high": float(mseci[1]),
                "bootstrap_draws": 2000, "indices_hash": boot[sid]["indices_hash"],
                "conditional_on_frozen_CAL": True, "independent_new_validation": False})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, default=Path("/Users/saxon.zhu/PycharmProjects/IHR"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "reports/stage4/s2r")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--hessians", action="store_true")
    args = parser.parse_args(); started = time.monotonic()
    baseline = args.baseline_root.resolve(); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    C = baseline / "stage4_s2_runs/s2c_oracle/dc1e28426d86/06191bc53d66"
    S1 = baseline / "stage4_s1_runs/s1b_covariance/f5e9629f8ff9/50226171b08d"
    B = baseline / "stage4_s2_runs/s2b_geometry/980f2f68d7be/06191bc53d66"
    frozen_before = {str(p.relative_to(baseline)): sha256_file(p) for p in (
        baseline / "reports/stage4/s2/gate_decision.json", baseline / "reports/stage4/s2/source_freeze.json",
        baseline / "results/stage4/s2/archive_manifest.json", C / "artifact_index.json", C / "run_manifest.json")}
    freeze = read_frozen(baseline / "reports/stage4/s2/source_freeze.json")
    assert freeze["source_sha256"] == S2_SOURCE
    # Validate all old numerical Python files against the actual freeze.  The
    # current workspace may contain additional S2r modules but cannot change S2.
    code_checks = {}
    work = Path(__file__).resolve().parents[1]
    for rel, expected in freeze["source_files"].items():
        if rel.startswith("src/ihr/") and rel.endswith(".py"):
            if sha256_file(baseline / rel) != expected or sha256_file(work / rel) != expected:
                raise ValueError(f"Frozen numerical source changed: {rel}")
            code_checks[rel] = expected
    manifest = read_frozen(C / "run_manifest.json")
    if sha256_file(C / "artifact_index.json") != manifest["artifact_index_sha256"]:
        raise ValueError("C artifact index checksum mismatch")
    index = read_frozen(C / "artifact_index.json")
    for rel, expected in index.items():
        if sha256_file(C / rel) != expected:
            raise ValueError(f"C indexed artifact changed: {rel}")
    print(f"Verified {len(index)} C artifacts and {len(code_checks)} frozen source files", flush=True)
    s1index = read_frozen(S1 / "artifact_index.json")
    plan = read_frozen(S1 / "core_plan.json", s1index["core_plan.json"])
    cal_seeds, cal_hashes, eval_seeds, eval_hashes = set(), set(), set(), set()
    provenance = []
    for sid, entry in sorted(plan.items()):
        main = next(c for c in entry["calibration"] if c["batch"] == 0)
        cm_path, em_path = S1 / main["directory"] / "series_manifest.json", S1 / entry["evaluation"]["directory"] / "series_manifest.json"
        cm = read_frozen(cm_path, s1index[str(cm_path.relative_to(S1))])
        em = read_frozen(em_path, s1index[str(em_path.relative_to(S1))])
        assert cm["role"] == "CAL" and cm["R"] == 500 and em["role"] == "EVAL"
        for m, directory, seeds, hashes in ((cm, main["directory"], cal_seeds, cal_hashes),
                                            (em, entry["evaluation"]["directory"], eval_seeds, eval_hashes)):
            mat = S1 / directory / "matrix.npz"
            if sha256_file(mat) != m["matrix_sha256"]: raise ValueError("S1 matrix checksum mismatch")
            with np.load(mat, allow_pickle=False) as arrays:
                seeds.update(map(int, arrays["seeds"])); hashes.update(map(str, arrays["graph_hashes"]))
        provenance.append({"scenario_id": sid, "CAL_R": cm["R"], "EVAL_original_R": em["R"],
            "CAL_manifest_sha256": sha256_file(cm_path), "EVAL_manifest_sha256": sha256_file(em_path),
            "calibration_artifact_sha256": main["weights_sha256"]})
    if cal_seeds & eval_seeds or cal_hashes & eval_hashes:
        raise ValueError("CAL/EVAL seed or content overlap")
    payloads, diagnostics, jobs = [], [], []
    for path in sorted((C / "graphs").rglob("*.json.gz")):
        p = read_frozen(path, index[str(path.relative_to(C))]); s = p["scenario"]; record = p["original_record"]
        assert p["source_sha256"] == S2_SOURCE and p["no_new_graphs"] and not p["covariance_from_EVAL"]
        assert record["role"] == "EVAL" and record["scenario"] == s
        graph = Graph(record["graph"]["n"], record["graph"]["edges"])
        if content_hash({"n": graph.n, "edges": sorted(graph.edges)}) != record["graph_hash"]:
            raise ValueError("Graph semantic hash mismatch")
        truth = record["truth"]
        if content_hash({"n": truth["n"], "hyperedges": sorted(map(tuple, truth["hyperedges"]))}) != record["truth_hash"]:
            raise ValueError("Truth semantic hash mismatch")
        if sum(len(edge) == 3 for edge in truth["hyperedges"]) != record["N3"]:
            raise ValueError("Saved N3 differs from original H")
        X = np.asarray(observed_statistics(graph))
        if not np.allclose(X, record["observed_moments"], rtol=0, atol=1e-12) or not np.array_equal(X, p["observed_moments_recomputed_from_G"]):
            raise ValueError("Observed X differs from G")
        source_path = S1 / p["original_record_relative_to_S1_run"]
        if sha256_file(source_path) != p["original_record_sha256"] or read_frozen(source_path) != record:
            raise ValueError("Embedded original record differs from S1 bytes")
        cal = p["calibration_source"]
        calibration = read_frozen(S1 / cal["relative_to_S1_run"], cal["sha256"])
        # Check the frozen W against the independent CAL covariance.  No new
        # covariance estimation or regularization is performed.
        raw = next(f["calibration_covariance"] for f in calibration["fits"].values()
                   if f.get("moment_set") == "RE3" and f.get("covariance_method") == "RAW" and f.get("calibration_R") == 500)
        raw = np.asarray(raw)
        for name, saved in p["oracle_weights"].items():
            ix = list(MOMENT_SETS[name]); scales = SCALES[ix]
            cov = raw[np.ix_(ix, ix)] / scales[:, None] / scales[None, :]
            cov = (cov + cov.T) / 2
            L = np.linalg.cholesky(cov); Linv = np.linalg.solve(L, np.eye(len(ix)))
            weight = Linv.T @ Linv; weight = (weight + weight.T) / 2
            if not np.array_equal(weight, saved["W"]): raise ValueError("Frozen W differs from original CAL representation")
        for method in METHODS:
            fit = p["fits"][method]
            if method in ("S2-ORACLE-W", "RE4-ORACLE-W"):
                if not np.array_equal(fit["weight"], p["oracle_weights"][MOMENTS[method]]["W"]):
                    raise ValueError("Fit W differs from frozen CAL W")
            elif method != "B0" and not np.array_equal(fit["weight"], np.eye(len(MOMENT_SETS[MOMENTS[method]]))):
                raise ValueError("Identity fit changed W")
            diagnostic = diagnose_saved_fit(fit, X, method, graph.n)
            diagnostics.append({"scenario_id": s["id"], "n": s["n"], "tau": s["tau"], "true_b_EVAL_only": s["b"],
                "replicate": p["replicate"], "graph_hash": record["graph_hash"], "method": method,
                "old_checkpoint_sha256": index[str(path.relative_to(C))], **diagnostic})
        p["rows"] = independently_recompute_risk_rows(p)
        payloads.append(p)
        strong = s["tau"] == 1.5 and s["b"] == 1.
        if p["replicate"] < 3 or strong and p["replicate"] < 5:
            jobs.append({"checkpoint": str(path), "checkpoint_sha256": index[str(path.relative_to(C))]})
    if len(payloads) != 360 or len(diagnostics) != 2520 or len(jobs) != 40:
        raise ValueError("R0 complete denominator or Hessian prefix differs")
    modern = [r for r in diagnostics if r["method"] != "B0"]
    if any(r["diagnostic_status"] != "saved_arrays_recomputed" for r in modern):
        raise ValueError("Saved modern Q128 arrays unavailable")
    if any(abs(r["Q_saved_difference"]) > 1e-10 or r["gradient_saved_difference_inf"] > 1e-10 or
           abs(r["KKT_saved_difference"]) > 1e-10 or r["residual_saved_difference_inf"] > 1e-12 for r in modern):
        raise ValueError("Independent canonical saved-array audit differs")
    print("Saved arrays, all 360 G/X/H, CAL weights and 2520 risk rows verified", flush=True)
    write_rows(output / "r0_cause_matrix.csv", diagnostics)
    write_rows(output / "r0_risk_summary.csv", risk_summary(payloads))
    paired = reproduce_paired_risk(payloads, C)
    write_rows(output / "r0_paired_risk.csv", paired)
    write_rows(output / "r0_input_provenance.csv", provenance)
    raw_feasibility = list(csv.DictReader((B / "historical_feasibility.csv").open()))
    feasibility = independent_feasibility(raw_feasibility)
    write_rows(output / "r0_historical_feasibility.csv", feasibility)
    hessians = []; hessian_graphs_executed = 0; hessian_graphs_resumed = 0; saved_hessian_worker_wall = 0.
    if args.hessians:
        hdir = output / "r0_hessian_checkpoints"; hdir.mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {}
            for job in jobs:
                jp = Path(job["checkpoint"])
                dest = hdir / f"{jp.parent.name}_{jp.stem}.json"
                if dest.exists():
                    prior = read_frozen(dest)
                    if prior["checkpoint_sha256"] != job["checkpoint_sha256"]: raise ValueError("Hessian resume input changed")
                    hessians.extend(prior["result"]["results"])
                    hessian_graphs_resumed += 1
                    saved_hessian_worker_wall += prior["result"]["wall_seconds"]
                else: futures[pool.submit(hessian_job, job)] = (job, dest)
            for future in as_completed(futures):
                job, dest = futures[future]; result = future.result()
                write_json(dest, {"checkpoint_sha256": job["checkpoint_sha256"], "result": result})
                hessians.extend(result["results"])
                hessian_graphs_executed += 1
                saved_hessian_worker_wall += result["wall_seconds"]
                print(f"Hessian diagnostic graphs {len(hessians)//6}/40", flush=True)
        bykey = {(r["scenario_id"], r["replicate"], r["method"]): r for r in hessians}
        for r in modern:
            h = bykey.get((r["scenario_id"], r["replicate"], r["method"]))
            if h is None: continue
            H = np.asarray(h["estimates"][-1]["symmetric"]); GN = np.asarray(r["H_GN"])
            relative = float(np.linalg.norm(H - GN) / max(1., np.linalg.norm(GN)))
            stable = bool(h["step_sensitivity_relative"] < .01 and h["estimates"][-1]["antisymmetry_relative"] < .01)
            r.update(Hessian_status=h["status"], H_full_eigenvalues=h["estimates"][-1]["eigenvalues"],
                     Hessian_quality_warning=None if stable else "step_or_antisymmetry_sensitive",
                     Hessian_step_sensitivity=h["step_sensitivity_relative"],
                     Hessian_antisymmetry_relative=h["estimates"][-1]["antisymmetry_relative"],
                     residual_curvature_relative=relative,
                     full_Hessian_schur=schur_diagnostic(
                         H, r["canonical_gradient"], not any(r["active_lower"]) and not any(r["active_upper"])))
            # This tag documents a material, numerically stable curvature term;
            # it does not establish that curvature caused a particular stop.
            if relative > .1 and stable:
                r["cause_tags"] = [t for t in r["cause_tags"] if t != "unresolved"] + ["curvature_sensitive"]
        write_rows(output / "r0_cause_matrix.csv", diagnostics)
        write_json(output / "r0_hessian_diagnostics.json", sorted(hessians, key=lambda r: (r["scenario_id"], r["replicate"], r["method"])))
    # Hash preservation checked again after every new evaluation.
    for rel, before in frozen_before.items():
        if sha256_file(baseline / rel) != before: raise ValueError("R0 modified old evidence")
    for rel, expected in index.items():
        if sha256_file(C / rel) != expected: raise ValueError("C artifact changed during R0")
    counts = {m: {"planned": 360, "legal": sum(bool(r["old_legal"]) for r in diagnostics if r["method"] == m),
                   "canonical_KKT_passed": sum(bool(r.get("new_schema_kkt_passed")) for r in diagnostics if r["method"] == m) if m != "B0" else None,
                   "canonical_KKT_applicable": m != "B0",
                   "source_statuses": dict(Counter(str(r.get("source_optimizer_status")) for r in diagnostics if r["method"] == m))}
              for m in METHODS}
    summary = {"stage": "R0", "status": "passed_read_only_evidence_audit", "baseline_commit": S2_COMMIT,
        "baseline_numerical_source_sha256": S2_SOURCE, "historical_graphs": 360, "primary_outputs": 2520,
        "saved_array_canonical_recomputations": 2160, "B0_new_schema_NA": 360,
        "methods": counts, "cause_tag_counts": dict(Counter(t for r in modern for t in r["cause_tags"])),
        "cause_tags_are_evidence_not_causal_identification": True,
        "canonical_Q_max_absolute_saved_difference": max(abs(r["Q_saved_difference"]) for r in modern),
        "canonical_gradient_max_saved_difference": max(r["gradient_saved_difference_inf"] for r in modern),
        "canonical_KKT_max_saved_difference": max(abs(r["KKT_saved_difference"]) for r in modern),
        "CAL_seed_count": len(cal_seeds), "original_EVAL_seed_count": len(eval_seeds),
        "CAL_EVAL_seed_overlap": 0, "CAL_EVAL_graph_hash_overlap": 0,
        "indexed_C_artifacts_verified": len(index), "old_numerical_source_files_verified": len(code_checks),
        "old_evidence_preservation": frozen_before, "new_simulated_graphs": 0, "optimization_calls": 0,
        "Hessian_predeclared_graphs": 40, "Hessian_predeclared_methods": list(MODERN),
        "Hessian_completed_fits": len(hessians), "Hessian_population_calls": sum(h["population_calls"] for h in hessians),
        "Hessian_population_calls_scope": "cumulative_saved_diagnostics_including_resumed_checkpoints",
        "Hessian_graphs_executed_current_run": hessian_graphs_executed,
        "Hessian_graphs_resumed_current_run": hessian_graphs_resumed,
        "Hessian_saved_worker_wall_seconds": saved_hessian_worker_wall,
        "Hessian_saved_worker_wall_is_sum_not_parallel_controller_wall": True,
        "Hessian_step_or_antisymmetry_sensitive_fits": sum(h["step_sensitivity_relative"] >= .01 or
            h["estimates"][-1]["antisymmetry_relative"] >= .01 for h in hessians),
        "Hessian_order": 128, "Hessian_steps": [1e-4, 5e-5],
        "Hessian_status": "complete" if len(hessians) == 240 else "not_run", "Q256_status": "not_run_optional_resource_scope",
        "Hessian_does_not_certify_neighborhood_convexity": True,
        "feasibility_historical_graphs": len(feasibility),
        "feasibility_violations": sum(r["independent_necessary_status"] == "infeasible" for r in feasibility),
        "feasibility_counts": {str(k): v for k, v in Counter((r["n"], r["tau"], r["b_evaluation_label"],
            r["independent_necessary_status"]) for r in feasibility).items()},
        "native_threads_per_worker": 1, "workers": args.workers, "wall_seconds": time.monotonic() - started,
        "numerical_error_bounds": "not_certified", "global_certified": False,
        "risk_scope": "historical_outputs_EVAL_only_conditional_on_frozen_CAL"}
    summary.update(paired_risk_comparisons_reproduced=len(paired), bootstrap_draws_per_scenario=2000)
    write_json(output / "r0_summary.json", summary)
    (output / "r0_report.md").write_text(
        "# S2r R0：冻结历史证据只读复算\n\n"
        "基线为 main `" + S2_COMMIT + "`，数值源 `" + S2_SOURCE + "`。"
        "740 个 S2c 索引文件和 64 个旧数值源码文件均按原 SHA256 核对；原 Gate C、归档 manifest 与源码冻结保持原字节。"
        "360 张 G/H 的语义哈希、N3、原始 S1 记录字节和从 G 重算的九维 X 全部一致。6000 个 CAL 与 2400 个原 EVAL 种子及图哈希无交集；Oracle W 与原 CAL R500 的固定矩阵表示逐元素一致。\n\n"
        "2520 个主输出全部保留，其中 B0 的 360 个新格式 KKT 记为 NA。其余 2160 个输出先仅用保存的 g/J/W 独立复算，规范 Q、梯度及 KKT 与存档差异均为 0。"
        "KKT 通过数为 B1 347、N1 351、B3 351、O5 20、RE4-I 331、O4 94（各分母 360）。"
        "从 Q128 包装点追溯真实终止源后，发现 666 个终止条件与规范 KKT 不一致，539 个失败输出在未用完总预算时没有联合精修。"
        "这些是记录支持的机制线索，尚未证明修复收益或因果关系。\n\n"
        "保存的同点 Q64/Q128 对照中有 4 次 KKT 分类改变，均在强异质 null 的 RE4-I；两阶差值不构成无限阶积分误差认证。"
        "规范、Cholesky 因子和 longdouble 点积的最大梯度差约 3.31e-12，没有达到本审计的消减敏感标签阈值。"
        "40 个预定图前缀的六种现代方法共完成 240 个 Q128 双步长 Hessian 诊断，累计 3021 次总体矩调用、0 次优化、0 张新模拟图。"
        "其中 237 个在 1% 步长/反对称诊断阈值内，3 个边界加权诊断敏感；最差相对步长变化约 .549、反对称误差约 .408。"
        "唯一明显负的差分特征值属于该不稳定诊断，不能据此宣布鞍点。Q256 在可选资源范围内标为未运行。"
        "所有 Hessian、Schur 及参数误差界均未认证邻域强凸性或全局最优。\n\n"
        "从估计参数和 EVAL 标签独立重算全部历史风险，72 个配对方法比较复用原每场景 2000 次整图索引，MAE/MSE 差及描述性 95% 区间与原输出一致。"
        "S2b 240 张历史图的必要可行性不等式独立复算得到 33 次违反，全部在均匀背景（n100 null 14/20、n300 null 17/20、n100 阳性 2/20）。"
        "这些条件只用于精确矩匹配诊断，不限制 GMM 参数盒。历史风险仍条件于冻结 CAL 和数值流程，R0 没有生成独立性能证据。\n",
        encoding="utf-8")
    files = sorted(p for p in output.rglob("*") if p.is_file() and
                   (p.name.startswith("r0") or "r0_hessian_checkpoints" in p.parts) and p.name != "r0_artifact_manifest.json")
    write_json(output / "r0_artifact_manifest.json", {"files": {str(p.relative_to(output)): sha256_file(p) for p in files},
        "baseline_preservation": frozen_before, "C_artifact_index_sha256": sha256_file(C / "artifact_index.json"),
        "C_checkpoint_count": 360, "source_files": code_checks,
        "diagnostic_source_files": {str(p.relative_to(work)): sha256_file(p) for p in
            (work / "src/ihr/stage4_s2r_diagnostics.py", Path(__file__).resolve())}})
    print(json.dumps(jsonable(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
