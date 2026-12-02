"""Source-frozen, resumable D0/D1 experiments; historical E/R evidence is read-only."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import argparse
import csv
import json
import math
import time
import traceback

import numpy as np
import yaml

from .io import content_hash, sha256_file, write_json, save_graph, save_truth, jsonable
from .provenance import environment, utc_now, _manifest_lock
from .revision_experiments import revision_version, generate_revision_instance, estimate_parameters, estimate_payload
from .stage3_types import SharedEstimate
from .pooled_moments import network_moments, fit_pooled_moments
from .random_effects_generator import generate_random_effects_instance


def stage3_version(root):
    root = Path(root); version = revision_version(root)
    files = dict(version["source_files"])
    for relative in ("docs/stage3_protocol.md", "STAGE3_CONTRACT.md", "reports/stage3/preregistration.md"):
        if (root / relative).exists(): files[relative] = sha256_file(root / relative)
    return {**version, "source_files": files, "source_sha256": content_hash(files)}


def stage3_seed(master, namespace, scenario, replicate, stream):
    return int(np.random.SeedSequence([int(master), int(namespace), int(scenario), int(replicate), int(stream)]).generate_state(1)[0])


def _csv(path, rows):
    fields = sorted({k for row in rows for k, value in row.items() if not isinstance(value, (dict, list, tuple))})
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(jsonable(rows))


def _register(root, manifest):
    path = root / "reports/stage3/results_manifest.json"
    with _manifest_lock(root / "reports/stage3/.manifest.lock"):
        registry = json.loads(path.read_text()) if path.exists() else {"schema_version": 1, "experiments": []}
        registry["experiments"] = [r for r in registry["experiments"] if r["run_id"] != manifest["run_id"]] + [manifest]
        write_json(path, registry)


def _verified_json(path, value):
    if path.exists():
        if content_hash(json.loads(path.read_text())) != content_hash(value):
            raise ValueError(f"Immutable input changed: {path}")
    else:
        write_json(path, value)


def _read_record(path, version):
    if not path.exists(): return None
    checksum = path.with_name("record.sha256")
    if not checksum.exists() or checksum.read_text().strip() != sha256_file(path):
        raise ValueError(f"Saved record changed: {path}")
    row = json.loads(path.read_text())
    if row["source_sha256"] != version["source_sha256"]: raise ValueError("Saved record source changed")
    for name, digest in row["artifacts"].items():
        if sha256_file(path.parent / name) != digest: raise ValueError(f"Saved artifact changed: {path.parent / name}")
    return row


def _save_record(path, row):
    write_json(path, row)
    path.with_name("record.sha256").write_text(sha256_file(path) + "\n")


def _inputs(directory, graph, truth, latent, meta):
    directory.mkdir(parents=True, exist_ok=True)
    _verified_json(directory / "graph.json", {"n": graph.n, "edges": sorted(graph.edges)})
    _verified_json(directory / "truth.json", {"n": truth.n, "hyperedges": sorted(truth.edges)})
    _verified_json(directory / "generator_parameters.json", latent)
    meta = {**meta, "graph_hash": content_hash({"n": graph.n, "edges": sorted(graph.edges)}),
            "truth_hash": content_hash({"n": truth.n, "hyperedges": sorted(truth.edges)}),
            "input_files_sha256": {p: sha256_file(directory / p) for p in
                                   ("graph.json", "truth.json", "generator_parameters.json")}}
    _verified_json(directory / "instance.json", meta)
    return meta


def _base_row(meta, version, config, method, seed):
    return {**{k: v for k, v in meta.items() if k != "input_files_sha256"},
            "stage": config["experiment"], "split": config.get("split", "development"),
            "method_id": method, "fit_seed": seed, "source_sha256": version["source_sha256"],
            "code_commit": version["code_commit"], "config_hash": content_hash(config),
            "information_regime": "graph_only", "oracle_access": False}


def _statistics(graph, truth):
    moments = network_moments(graph)
    true_z = sum(len(e) == 3 for e in truth.edges)
    return {**{k: v for k, v in moments.items() if k not in ("degrees", "values")},
            "generated_triads": true_z, "generated_dyads": sum(len(e) == 2 for e in truth.edges),
            "false_triangles": moments["T"] - true_z,
            "false_triangles_per_true_triad": (moments["T"] - true_z) / true_z if true_z else None}


def _quality(diag):
    if diag.get("quadrature_warning"): return "quadrature_warning"
    if diag.get("wall_budget_exhausted"): return "time_limit_warning"
    final = diag.get("final_inference", {})
    sampling = (final.get("sampling_quality") in {"warning", "engineering_warning"} or not final.get("declared_draws_completed", True)
                or final.get("candidate_space_restricted", False))
    if not diag.get("converged", False): return "fit_and_sampling_warning" if sampling else "fit_warning"
    if diag.get("weak_identification"): return "weak_identification"
    if sampling or diag.get("sampling_warning") or diag.get("sampling_quality") in {"warning", "engineering_warning"}: return "sampling_warning"
    return "no_warning"


def _fit(graph, method, config, rng):
    if method.startswith("MOM-"):
        mode = method.removesuffix("-PILOT")
        settings = {**config.get("moments", {}), "mode": mode}
        if method.endswith("-PILOT"): settings["pilot_compatibility"] = True
        started = time.perf_counter()
        first = fit_pooled_moments(graph, settings, rng)
        if not method.endswith("-PILOT") and mode.startswith("MOM-RE") and first.diagnostics.get("quadrature_warning"):
            remaining = float(settings.get("time_limit", 90)) - (time.perf_counter() - started)
            if remaining > 0:
                higher = {**settings, "quadrature_order": 128, "quadrature_audit_order": 256, "time_limit": remaining}
                second = fit_pooled_moments(graph, higher, rng)
                escalation = {"rule": "Q64/128 scaled error >1e-4; refit Q128/256 within original total budget",
                              "initial_estimate": asdict(first), "initial_wall_seconds": time.perf_counter()-started- second.diagnostics.get("wall_seconds", 0),
                              "b_change": None if first.kappa3 is None or second.kappa3 is None else second.kappa3-first.kappa3,
                              "tau_change": None if first.tau is None or second.tau is None else second.tau-first.tau}
                return replace(second, diagnostics={**second.diagnostics, "quadrature_escalation": escalation,
                                                    "total_wall_seconds": time.perf_counter()-started}), None
        return first, None
    public = dict(config.get("legacy_estimation", {}))
    if method == "PE05-CAP4":
        public["moments"] = {"kappa3_max": 4.}
        native = "PE05"
    else: native = method
    result = estimate_parameters(graph, native, public, rng)
    a = (graph.n - 1) * result.rho if np.isscalar(result.rho) else 2 * sum(result.rho.values()) / graph.n
    return SharedEstimate(graph.n, result.parameters.get("alpha"), None, result.kappa3, float(a), method,
                          result.information_regime, result.diagnostics), result


def _estimates(directory, graph, truth, meta, config, version, methods):
    rows = []
    for index, method in enumerate(methods):
        seed = stage3_seed(config["seed"], config["seed_namespace"], meta["scenario_id"], meta["replicate"], 100 + index)
        output = directory / "fits" / method; output.mkdir(parents=True, exist_ok=True)
        record_path = output / "record.json"
        saved = _read_record(record_path, version)
        if saved is not None: rows.append(saved); continue
        row = _base_row(meta, version, config, method, seed)
        started = time.perf_counter(); cpu_start = time.process_time()
        import psutil
        from .experiments import monitored_budget
        process = psutil.Process()
        row["rss_before_bytes"] = process.memory_info().rss
        monitor = {}
        try:
            with monitored_budget(config.get("method_time_limit", 90)) as monitor:
                estimate, native = _fit(graph, method, config, np.random.default_rng(seed))
            write_json(output / "estimate.json", asdict(estimate))
            if native is not None: write_json(output / "native_estimate.json", estimate_payload(native))
            diag = estimate.diagnostics
            b = estimate.kappa3; target_b = meta["b"]
            tau = estimate.tau; target_a = meta["a_n"]
            row.update(status="returned", fit_status=diag.get("status"), converged=diag.get("converged", False),
                       quality_status=_quality(diag), information_regime=estimate.information_regime,
                       estimated_b=b, b_error=None if b is None else b-target_b,
                       b_absolute_error=None if b is None else abs(b-target_b),
                       b_squared_error=None if b is None else (b-target_b)**2,
                       estimated_a_n=estimate.expected_dyad_degree,
                       a_n_absolute_error=None if estimate.expected_dyad_degree is None else abs(estimate.expected_dyad_degree-target_a),
                       estimated_tau=tau, tau_absolute_error=None if tau is None else abs(tau-meta["tau"]),
                       alpha=estimate.alpha, objective=diag.get("objective", diag.get("objective_value")),
                       boundary_zero=None if b is None else b == 0,
                       near_zero=None if b is None else b < config.get("near_zero_tolerance", 1e-5),
                       null_expected_triples=None if b is None or target_b != 0 else graph.n*b/3,
                       weak_identification=diag.get("weak_identification"),
                       quadrature_order=diag.get("quadrature_order"), quadrature_warning=diag.get("quadrature_warning"),
                       parameter_target_kind="iid_population" if native is None else "fitted_conditional_background_average",
                       quadrature_refit="quadrature_escalation" in diag,
                       final_sampling_quality=diag.get("final_inference", {}).get("sampling_quality"),
                       actual_structure_fp_evaluated=False)
        except Exception as exc:
            row.update(status="time_limit" if isinstance(exc, TimeoutError) else "numeric_error",
                       quality_status="failed", error_type=type(exc).__name__, error=str(exc))
            write_json(output / "failure.json", {"error_type": type(exc).__name__, "error": str(exc),
                                                 "traceback": traceback.format_exc()})
        row.update(runtime_seconds=time.perf_counter()-started, cpu_seconds=time.process_time()-cpu_start,
                   rss_after_bytes=process.memory_info().rss, peak_memory_bytes=monitor.get("peak_rss_bytes"),
                   memory_scope=monitor.get("memory_scope", "unavailable"),
                   memory_sampling_warning=monitor.get("memory_sampling_warning"))
        row["artifacts"] = {p.name: sha256_file(p) for p in sorted(output.iterdir())
                            if p.is_file() and p.name not in {"record.json", "record.sha256"}}
        _save_record(record_path, row); rows.append(jsonable(row))
    return rows


def _new_data(root, directory, config, version):
    rows = []
    for si, scenario in enumerate(config["scenarios"]):
        methods = scenario.get("methods", config.get("methods", []))
        for rep in range(int(config["repetitions"])):
            seed = stage3_seed(config["seed"], config["seed_namespace"], si, rep, 0)
            graph, truth, rho, pi, latent = generate_random_effects_instance(scenario, seed)
            out = directory / "instances" / f"s{si:03d}-{rep:03d}"
            meta = _inputs(out, graph, truth, latent, {"scenario_id": si, "scenario": scenario["id"], "replicate": rep,
                "generator": scenario["generator"], "graph_seed": seed, "n": graph.n, "tau": scenario["tau"],
                "b": scenario["b"], "a_n": latent.get("a_n", scenario.get("a_n", 5.)),
                "a_infty": scenario.get("a_infty"), "conditional_expected_dyad_degree": latent["conditional_expected_dyad_degree"]})
            summary = _statistics(graph, truth)
            if scenario["generator"] == "GEN-ODDS":
                a, b, m2 = float(scenario["a_infty"]), float(scenario["b"]), math.exp(scenario["tau"]**2)
                summary["false_triangle_expectation_upper_bound"] = math.comb(graph.n, 3)/(graph.n-1)**3 * (
                    a**3*m2**3 + 3*a*a*(2*b)*m2 + 3*a*(2*b)**2 + (2*b)**3)
            _verified_json(out / "statistics.json", summary)
            if config["experiment"] == "d1_odds":
                row = _base_row(meta, version, config, "STATISTICS", None)
                row.update(summary, status="returned", quality_status="not_applicable_statistics_only")
                rows.append(row)
            else:
                fitted = _estimates(out, graph, truth, meta, config, version, methods)
                rows.extend({**row, **summary} for row in fitted)
            print(json.dumps({"instance": out.name, "scenario": scenario["id"], "records_so_far": len(rows)}), flush=True)
    return rows


def _historical(root, directory, config, version):
    from .stage3_diagnostics import profile_composite, composite_decomposition, zero_score_diagnostics
    source = root / config["historical_records"]
    if sha256_file(source) != config["historical_records_sha256"]: raise ValueError("Historical analysis source changed")
    with source.open() as stream:
        records = [r for r in csv.DictReader(stream) if r["method_id"] == "PE07-D" and r["split"] == "development"
                   and r["scenario"].startswith("D-")]
    if len(records) != 60: raise ValueError("Historical selection must contain exactly 60 development graphs")
    rows = []
    for position, old in enumerate(records):
        graph, truth, rho, pi, latent = generate_revision_instance({"n": int(old["n"]), "kappa2": float(old["kappa2"]),
            "kappa3": float(old["kappa3"]), "sigma_u": float(old["sigma_u"])}, int(old["graph_seed"]))
        if content_hash({"n": graph.n, "edges": sorted(graph.edges)}) != old["graph_hash"]: raise ValueError("Historical graph hash mismatch")
        if content_hash({"n": truth.n, "hyperedges": sorted(truth.edges)}) != old["truth_hash"]: raise ValueError("Historical truth hash mismatch")
        out = directory / "instances" / f"h{position:03d}"
        meta = _inputs(out, graph, truth, latent, {"scenario_id": position // 20, "scenario": old["scenario"],
            "replicate": int(old["replicate_id"]), "generator": "GEN-CAL-HISTORICAL", "graph_seed": int(old["graph_seed"]),
            "n": graph.n, "b": float(old["kappa3"]), "tau": float(old["sigma_u"]), "a_n": float(old["kappa2"]),
            "reference_run_id": old["run_id"], "reference_graph_hash": old["graph_hash"]})
        rows.extend(_estimates(out, graph, truth, meta, config, version, config["methods"]))
        output = out / "profile"; output.mkdir(exist_ok=True)
        saved = _read_record(output / "record.json", version)
        if saved is None:
            seed = stage3_seed(config["seed"], config["seed_namespace"], position, 0, 1)
            profile = profile_composite(graph, config["profile"], np.random.default_rng(seed))
            write_json(output / "profile.json", profile)
            oracle = {"information_regime": "oracle_true_background_diagnostic", "oracle_access": True,
                      "points": [composite_decomposition(graph, rho, b, u=latent["u"], lambda_u=1.)
                                 for b in config["profile"]["profile_grid"]],
                      "zero_scores": zero_score_diagnostics(graph, rho, u=latent["u"], lambda_u=1.)}
            write_json(output / "oracle_profile.json", oracle)
            saved = _base_row(meta, version, config, "D0-PROFILE", seed)
            saved.update(status="returned", quality_status=profile["status"],
                         artifacts={p.name: sha256_file(p) for p in output.iterdir()
                                    if p.name not in {"record.json", "record.sha256"}})
            _save_record(output / "record.json", saved)
        rows.append(saved)
        print(json.dumps({"historical": position+1, "records_so_far": len(rows)}), flush=True)
    return rows


def run_stage3(config_path, root, *, resume=True):
    root = Path(root); config = yaml.safe_load(Path(config_path).read_text())
    experiment = config["experiment"]
    allowed = {"d0_validation", "d0_historical", "d1_smoke", "d1_core", "d1_odds"}
    if experiment not in allowed or config.get("split") not in {"validation", "development", "smoke"}:
        raise ValueError("D2/D3/D4 performance and confirmation require a separately frozen decision")
    version = stage3_version(root); cfg_hash = content_hash(config)
    tests = json.loads((root / "reports/stage3/source_tests.json").read_text())
    if tests.get("status") != "passed" or tests["source_sha256"] != version["source_sha256"]:
        raise RuntimeError("Current-source full regression is required")
    if experiment != "d0_validation":
        gate = json.loads((root / "reports/stage3/g0_gate.json").read_text())
        if gate.get("status") != "passed" or gate["source_sha256"] != version["source_sha256"]:
            raise RuntimeError("Current-source G0 mathematical gate is required")
    if experiment in {"d1_core", "d1_odds"}:
        gate = json.loads((root / "reports/stage3/smoke_decision.json").read_text())
        if not gate.get("allow_low_cost_core") or gate["source_sha256"] != version["source_sha256"]:
            raise RuntimeError("Reviewed smoke numerical audit is required before low-cost core")
    directory = root / "stage3_runs" / experiment / cfg_hash[:12] / version["source_sha256"][:12]
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "run_manifest.json"
    if manifest_path.exists() and resume:
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_sha256"] != version["source_sha256"] or manifest["config_hash"] != cfg_hash:
            raise ValueError("Completed manifest source/config changed")
        index = directory / "artifact_index.json"
        if sha256_file(index) != manifest["artifact_index_sha256"]: raise ValueError("Run index changed")
        for name, digest in json.loads(index.read_text()).items():
            if sha256_file(directory / name) != digest: raise ValueError("Run artifact changed")
        _register(root, manifest)
        return directory
    _verified_json(directory / "config.json", config)
    _verified_json(directory / "source_version.json", version)
    if not (directory / "environment.json").exists(): write_json(directory / "environment.json", environment())
    started = time.perf_counter()
    if experiment == "d0_validation":
        from .stage3_validation import run_validation
        result = run_validation(config, root, directory)
        rows = result["records"]
        status = result["status"]
    elif experiment == "d0_historical":
        rows = _historical(root, directory, config, version); status = "completed"
    else:
        rows = _new_data(root, directory, config, version); status = "completed"
    write_json(directory / "records.json", rows); _csv(directory / "records.csv", rows)
    index = {str(p.relative_to(directory)): sha256_file(p) for p in sorted(directory.rglob("*"))
             if p.is_file() and p.name not in {"run_manifest.json", "artifact_index.json"}}
    write_json(directory / "artifact_index.json", index)
    manifest = {"run_id": str(directory.relative_to(root)), "experiment": experiment, "status": status,
                "source_sha256": version["source_sha256"], "code_commit": version["code_commit"], "config_hash": cfg_hash,
                "records": len(rows), "created_at": utc_now(), "wall_seconds": time.perf_counter()-started,
                "artifact_index_sha256": sha256_file(directory / "artifact_index.json"),
                "split": config["split"], "original_E_R_evidence_modified": False}
    write_json(manifest_path, manifest)
    _register(root, manifest)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    print(run_stage3(args.config, args.root))


if __name__ == "__main__": main()
