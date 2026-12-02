#!/usr/bin/env python3
"""Independent post-review R1 development diagnostic; default action is plan only.

Frozen src/tests/configs are read only. --run is explicit; --technical-fixture
uses one deterministic n=8 graph in a temporary directory and never registers a
research run. Estimator and fresh posterior functions receive no truth input.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

SCRIPT = Path(__file__).resolve()
DEFAULT_ROOT = SCRIPT.parents[2]
sys.path.insert(0, str(DEFAULT_ROOT / "src"))

from ihr.data import Graph, Hypergraph, all_pairs, project
from ihr.candidates import enumerate_candidates
from ihr.experiments import monitored_budget
from ihr.io import (content_hash, load_graph, load_truth, save_graph, save_truth,
                    sha256_file, write_json)
from ihr.provenance import environment, utc_now, _manifest_lock
from ihr.revision_experiments import (derive_seed, estimate_parameters,
    estimate_payload, fixed_revision_posterior, parameter_metrics,
    revision_structure_metrics, revision_version, _csv, _quality, _register)
from ihr.revision_types import ParameterEstimate

CALL_COUNTS = {"fit": 0, "posterior": 0}


def read_json(path):
    return json.loads(Path(path).read_text())


def safe_path(base, relative):
    path = (Path(base) / relative).resolve()
    if not path.is_relative_to(Path(base).resolve()):
        raise ValueError(f"Artifact path escapes its run: {relative}")
    return path


def verify_run(directory, expected_manifest=None):
    directory = Path(directory)
    if expected_manifest and sha256_file(directory / "run_manifest.json") != expected_manifest:
        raise ValueError("Reference run manifest hash mismatch")
    manifest = read_json(directory / "run_manifest.json")
    index_path = directory / "artifact_index.json"
    if sha256_file(index_path) != manifest["artifact_index_sha256"]:
        raise ValueError("Run artifact index hash mismatch")
    index = read_json(index_path)
    for relative, digest in index.items():
        if sha256_file(safe_path(directory, relative)) != digest:
            raise ValueError(f"Run artifact changed: {relative}")
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    if actual != set(index) | {"artifact_index.json", "run_manifest.json"}:
        raise ValueError("Run has unindexed or missing artifacts")
    return manifest, index


def freeze_json(path, value):
    if path.exists():
        if content_hash(read_json(path)) != content_hash(value):
            raise ValueError(f"Cached declaration changed: {path}")
    else:
        write_json(path, value)


def freeze_bytes(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Cached source snapshot changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def phase_cache(path, identity):
    if not path.exists():
        return None
    phase = read_json(path)
    if phase.get("identity") != identity:
        raise ValueError(f"Stale phase checkpoint: {path}")
    for name, digest in phase.get("artifact_sha256", {}).items():
        if sha256_file(safe_path(path.parent, name)) != digest:
            raise ValueError(f"Phase artifact changed: {name}")
    return phase


def restore_estimate(payload):
    rho = payload.get("rho") if payload["rho_kind"] == "uniform_scalar" else dict(
        zip(all_pairs(payload["n"]), payload["rho_values"]))
    return ParameterEstimate(payload["n"], payload["method_id"], rho, payload["pi"],
                             payload["information_regime"], payload["parameters"], payload["diagnostics"])


def posterior_payload(post):
    return {"candidate_universe": list(post.candidate_universe),
            "higher_prob": [{"edge": e, "probability": p} for e, p in post.higher_prob.items()],
            "dyad_prob": [{"edge": e, "probability": p} for e, p in post.dyad_prob.items()],
            "cover_prob": [{"edge": e, "probability": p} for e, p in post.cover_prob.items()],
            "marginal_edges": sorted(post.marginal_edges), "feasible_edges": sorted(post.feasible_edges),
            "joint_map_edges": sorted(post.joint_map_edges), "log_evidence": post.log_evidence,
            "diagnostics": post.diagnostics}


def restore_posterior(payload):
    value = dict(payload)
    value["candidate_universe"] = tuple(tuple(e) for e in value["candidate_universe"])
    for key in ("higher_prob", "dyad_prob", "cover_prob"):
        value[key] = {tuple(r["edge"]): r["probability"] for r in value[key]}
    for key in ("marginal_edges", "feasible_edges", "joint_map_edges"):
        value[key] = {tuple(e) for e in value[key]}
    return SimpleNamespace(**value)


def phase_error(exc):
    return {"status": "timeout" if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__ else "failed",
            "error_type": type(exc).__name__, "error_reason": str(exc)}


def fit_phase(graph, method, estimation, seed, budget, output, identity):
    cached = phase_cache(output / "fit_phase.json", identity)
    if cached is not None:
        return cached
    phase = {"identity": identity, "attempted": True, "status": "ok"}
    clock, cpu = time.perf_counter(), time.process_time()
    try:
        CALL_COUNTS["fit"] += 1
        with monitored_budget(budget) as memory:
            # Graph and public settings only: no known_pi/oracle_dyads argument.
            estimate = estimate_parameters(graph, method, deepcopy(estimation), np.random.default_rng(seed))
        write_json(output / "estimate.json", estimate_payload(estimate))
        write_json(output / "fit_diagnostics.json", estimate.diagnostics)
        phase.update(quality_status=_quality(estimate), fit_status=estimate.diagnostics.get("status"),
                     converged=estimate.diagnostics.get("converged"), **memory)
        public_pi = float(estimation["public_kappa3"]) / math.comb(graph.n - 1, 2)
        actual_initial_pi = estimate.diagnostics.get("pi_initial", {}).get(3,
            estimate.diagnostics.get("pi_initial", {}).get("3"))
        if (estimate.information_regime != "graph_and_public_prior" or
            not math.isclose(estimate.pi, public_pi, rel_tol=1e-12, abs_tol=1e-15) or
            actual_initial_pi is None or not math.isclose(actual_initial_pi, public_pi, rel_tol=1e-12, abs_tol=1e-15)):
            raise ValueError("Historical fit did not use the declared fixed public triple prior")
        phase.update(public_pi=public_pi, actual_initial_pi=actual_initial_pi,
                     fixed_public_prior_verified=True)
    except Exception as exc:
        phase.update(phase_error(exc), quality_status="failed")
        write_json(output / "fit_error.json", phase)
    phase.update(wall_seconds=time.perf_counter() - clock, cpu_seconds=time.process_time() - cpu)
    phase["artifact_sha256"] = {name: sha256_file(output / name) for name in
        ("estimate.json", "fit_diagnostics.json", "fit_error.json") if (output / name).exists()}
    write_json(output / "fit_phase.json", phase)
    return phase


def posterior_phase(graph, estimate, inference, seed, budget, candidates, output, identity):
    cached = phase_cache(output / "posterior_phase.json", identity)
    if cached is not None:
        return cached
    phase = {"identity": identity, "attempted": True, "status": "ok", "new_call": True,
             "reused_fit_internal_probabilities": False, "inference_seed": seed}
    clock, cpu = time.perf_counter(), time.process_time()
    try:
        CALL_COUNTS["posterior"] += 1
        with monitored_budget(budget) as memory:
            post = fixed_revision_posterior(graph, estimate.rho, estimate.pi,
                                           deepcopy(inference), np.random.default_rng(seed))
        write_json(output / "matched_posterior.json", posterior_payload(post))
        write_json(output / "matched_posterior_diagnostics.json", post.diagnostics)
        if tuple(post.candidate_universe) != candidates:
            raise ValueError("Fresh posterior and original R1 reference candidate order/universe differ")
        quality = "sampling_warning" if post.diagnostics.get("sampling_quality") == "engineering_warning" else "no_warning"
        if post.diagnostics.get("status") != "complete" or not post.diagnostics.get("declared_draws_completed", True):
            quality = "inference_warning"
        phase.update(quality_status=quality, inference_status=post.diagnostics.get("status"),
                     sampling_quality=post.diagnostics.get("sampling_quality"),
                     inference_kind=post.diagnostics.get("inference_kind"),
                     declared_draws_completed=post.diagnostics.get("declared_draws_completed", True), **memory)
    except Exception as exc:
        phase.update(phase_error(exc), quality_status="failed")
        write_json(output / "posterior_error.json", phase)
    phase.update(wall_seconds=time.perf_counter() - clock, cpu_seconds=time.process_time() - cpu)
    phase["artifact_sha256"] = {name: sha256_file(output / name) for name in
        ("matched_posterior.json", "matched_posterior_diagnostics.json", "posterior_error.json")
        if (output / name).exists()}
    write_json(output / "posterior_phase.json", phase)
    return phase


def prepare(root, config, *, technical=False, reference_override=None):
    version = revision_version(root)
    if version["source_sha256"] != config["required_source_sha256"]:
        raise ValueError("Frozen source changed; overlay cannot silently use a new version")
    reference = Path(reference_override) if reference_override else safe_path(root, config["reference_run"])
    manifest, index = verify_run(reference, config["reference_run_manifest_sha256"])
    if (sha256_file(reference / "artifact_index.json") != config["reference_artifact_index_sha256"] or
        sha256_file(reference / "config.json") != config["reference_config_sha256"]):
        raise ValueError("Reference configuration/index does not match the declaration")
    original = read_json(reference / "config.json")
    if original["experiment"] != "r1" or manifest["source_sha256"] != version["source_sha256"]:
        raise ValueError("Not a matched frozen-source R1 reference")
    if config["methods"] != ["PE01-U", "PE01-D"] or config["seed_namespace"] != 31:
        raise ValueError("This diagnostic fixes the two historical methods and namespace31")
    for key in ("scenarios", "repetitions", "split", "seed", "inference"):
        if content_hash(config[key]) != content_hash(original[key]):
            raise ValueError(f"Overlay changed the original R1 {key}")
    if config["decision_id"] != "revision_marginal_strict_gt_0.5":
        raise ValueError("Unexpected decision rule")
    estimation = config["estimation"]
    if (estimation["public_kappa3"] != 1 or estimation["legacy_fit"]["prior_expected_degree"] != 1
        or "pi" in estimation["legacy_fit"]):
        raise ValueError("Only the declared public kappa3=1 prior is permitted")
    expected = {f"s{s:03d}-{r:03d}" for s in range(len(config["scenarios"]))
                for r in range(config["repetitions"])}
    found = {p.name for p in (reference / "instances").iterdir() if p.is_dir()}
    if found != expected or (not technical and len(expected) != 40):
        raise ValueError("Reference instances do not equal the declared network batch")
    if not technical:
        gate = read_json(root / "reports/revision/r0_gate.json")
        if gate.get("status") != "passed" or gate.get("source_sha256") != version["source_sha256"] or not gate.get("development_authorized"):
            raise ValueError("Current-source development gate is unavailable")
    return version, reference, manifest, index, original, sorted(expected)


def run_overlay(root, config, declaration_bytes, *, technical=False, reference_override=None, output_base=None, register=True):
    version, reference, ref_manifest, ref_index, original, cases = prepare(
        root, config, technical=technical, reference_override=reference_override)
    config_hash = content_hash(config)
    directory = (Path(output_base) if output_base else root / "revision_runs/r1_overlay") / config_hash[:12] / version["source_sha256"][:12]
    identity = {"config_hash": config_hash, "source_sha256": version["source_sha256"],
                "script_sha256": sha256_file(SCRIPT), "declaration_sha256": hashlib.sha256(declaration_bytes).hexdigest(),
                "reference_run_manifest_sha256": config["reference_run_manifest_sha256"],
                "technical_fixture": technical}
    directory.mkdir(parents=True, exist_ok=True)
    # A separate writer lock permits manifest readers and other experiment runs.
    with _manifest_lock(directory.parent / f".{directory.name}.overlay.lock"):
        freeze_json(directory / "run_identity.json", identity)
        if (directory / "run_manifest.json").exists():
            manifest, _ = verify_run(directory)
            if register:
                _register(root, manifest)
            return directory
        freeze_json(directory / "config.json", config)
        freeze_bytes(directory / "config.yaml", declaration_bytes)
        freeze_bytes(directory / "runner.py", SCRIPT.read_bytes())
        freeze_json(directory / "source_version.json", version)
        freeze_json(directory / "reference_run_manifest.json", ref_manifest)
        freeze_json(directory / "reference_artifact_index.json", ref_index)
        freeze_json(directory / "reference_config.json", original)
        if not (directory / "environment.json").exists():
            write_json(directory / "environment.json", environment())
        if not technical:
            freeze_json(directory / "math_stage_gate.json", read_json(root / "reports/revision/r0_gate.json"))
        started = time.perf_counter()
        rows = []
        for case in cases:
            source = reference / "instances" / case
            meta = read_json(source / "instance.json")
            graph = load_graph(source / "graph.json")
            if content_hash({"n": graph.n, "edges": sorted(graph.edges)}) != meta["graph_hash"]:
                raise ValueError("Saved graph content hash mismatch")
            ref_record = read_json(source / "reference/record.json")
            if ref_record["status"] != "ok" or ref_record["decision_id"] != config["decision_id"]:
                raise ValueError("R1 reference is unavailable or used another decision rule")
            common_seed = int(ref_record["inference_seed"])
            expected_seed = derive_seed(original["seed"], original["split"], meta["scenario_id"], meta["replicate_id"], 90, original.get("seed_namespace", 0))
            if common_seed != expected_seed:
                raise ValueError("Original inference seed does not match the declared R1 derivation")
            ref_scores = {tuple(r["edge"]): r["probability"] for r in read_json(source / "reference/higher_prob.json")}
            # Score dictionaries are emitted component by component. Their
            # insertion order is not the public global candidate order.
            index = enumerate_candidates(graph, 3, max_candidates=config["inference"]["max_candidates"])
            candidates = tuple(index.candidates)
            if index.truncated or set(candidates) != set(ref_scores):
                raise ValueError("Reference scores do not cover the complete public candidate universe")
            joint_file = source / "reference_joint_samples.json"
            if joint_file.exists() and tuple(tuple(e) for e in read_json(joint_file)["candidates"]) != candidates:
                raise ValueError("Original R1 candidate order differs from the frozen public enumerator")
            for j, method in enumerate(config["methods"]):
                output = directory / "instances" / case / method
                output.mkdir(parents=True, exist_ok=True)
                method_seed = derive_seed(config["seed"], config["split"], meta["scenario_id"], meta["replicate_id"], 100 + j, 31)
                key = content_hash({**identity, "instance_id": case, "graph_hash": meta["graph_hash"], "method_id": method,
                                    "method_seed": method_seed, "inference_seed": common_seed})
                record_path = output / "record.json"
                if record_path.exists():
                    row = read_json(record_path)
                    if row.get("cache_identity") != key:
                        raise ValueError("Stale method record")
                    for name, digest in row["artifact_sha256"].items():
                        if sha256_file(safe_path(output, name)) != digest:
                            raise ValueError(f"Method artifact changed: {name}")
                    rows.append(row)
                    write_json(directory / "records.json", rows)
                    continue
                row = {**meta, "experiment": "r1_overlay", "method_id": method, "method_seed": method_seed,
                       "algorithm_seed_namespace": 31, "inference_seed": common_seed,
                       "reference_inference_seed": common_seed, "reference_seed_namespace": original.get("seed_namespace", 0),
                       "source_sha256": version["source_sha256"], "config_hash": config_hash,
                       "script_sha256": identity["script_sha256"], "cache_identity": key,
                       "reference_run_id": config["reference_run"],
                       "reference_run_manifest_sha256": config["reference_run_manifest_sha256"],
                       "reference_record_sha256": sha256_file(source / "reference/record.json"),
                       "reference_higher_prob_sha256": sha256_file(source / "reference/higher_prob.json"),
                       "reference_candidate_hash": content_hash(candidates), "candidate_count": len(candidates),
                       "information_regime": "graph_and_public_prior", "public_kappa3": 1.,
                       "post_review_development_diagnostic": True, "not_preregistered_confirmation": True,
                       "status": "ok", "quality_status": "no_warning"}
                write_json(output / "source_inputs.json", {"source_instance": str(source),
                    "input_files_sha256": meta["input_files_sha256"], "reference_record_sha256": row["reference_record_sha256"],
                    "reference_higher_prob_sha256": row["reference_higher_prob_sha256"]})
                fit = fit_phase(graph, method, config["estimation"], method_seed, config["fit_method_time_limit"], output, key)
                row.update(fit_attempted=fit["attempted"], fit_phase_status=fit["status"],
                           fit_status=fit.get("fit_status"), fit_converged=fit.get("converged"),
                           fit_quality_status=fit.get("quality_status"), fit_runtime_seconds=fit["wall_seconds"],
                           fit_cpu_seconds=fit["cpu_seconds"], fit_peak_rss_bytes=fit.get("peak_rss_bytes"),
                           posterior_attempted=False, posterior_status="not_run_fit_failed", posterior_quality_status="not_run",
                           posterior_runtime_seconds=None)
                if fit["status"] == "ok":
                    estimate = restore_estimate(read_json(output / "estimate.json"))
                    row["estimate_sha256"] = sha256_file(output / "estimate.json")
                    posterior_identity = content_hash({"method_identity": key,
                        "estimate_sha256": row["estimate_sha256"], "inference": config["inference"]})
                    fresh = posterior_phase(graph, estimate, config["inference"], common_seed,
                        config["posterior_method_time_limit"], candidates, output, posterior_identity)
                    row.update(posterior_attempted=True, posterior_status=fresh["status"],
                               posterior_inference_status=fresh.get("inference_status"),
                               posterior_quality_status=fresh.get("quality_status"),
                               posterior_sampling_quality=fresh.get("sampling_quality"),
                               posterior_runtime_seconds=fresh["wall_seconds"], posterior_cpu_seconds=fresh["cpu_seconds"],
                               posterior_peak_rss_bytes=fresh.get("peak_rss_bytes"),
                               fresh_parameter_matched_posterior=fresh["status"] == "ok")
                    # Evaluation boundary: truth/oracle parameters are deserialized only here.
                    try:
                        truth = load_truth(source / "truth.json")
                        if content_hash({"n": truth.n, "hyperedges": sorted(truth.edges)}) != meta["truth_hash"]:
                            raise ValueError("Truth content hash mismatch")
                        oracle = restore_estimate(read_json(source / "oracle_parameters.json"))
                        pm = parameter_metrics(graph, truth, oracle.rho, oracle.pi, estimate)
                        write_json(output / "parameter_metrics.json", pm)
                        row.update(pm, public_kappa3_matches_evaluation_truth=math.isclose(estimate.pi, oracle.pi, rel_tol=1e-12, abs_tol=1e-15))
                        if fresh["status"] == "ok":
                            post = restore_posterior(read_json(output / "matched_posterior.json"))
                            structure = revision_structure_metrics(graph, truth, post)
                            write_json(output / "structure_metrics.json", structure)
                            difference = np.array([post.higher_prob[e] - ref_scores[e] for e in candidates])
                            row.update(structure, marginal_mae_from_reference=float(np.abs(difference).mean()) if len(difference) else 0.,
                                max_abs_marginal_difference=float(np.abs(difference).max()) if len(difference) else 0.,
                                strict_decision_disagreement_count=sum((post.higher_prob[e] > .5) != (ref_scores[e] > .5) for e in candidates))
                            write_json(output / "reference_differences.json", [{"edge": e, "reference_probability": ref_scores[e],
                                "estimated_probability": post.higher_prob[e], "difference": float(d)} for e, d in zip(candidates, difference)])
                            for name in ("ap_3", "f1_3", "fp_3", "brier_3_feasible", "nll_3_feasible", "clipped_nll_3_feasible"):
                                row[f"reference_{name}"] = ref_record.get(name)
                                row[f"delta_{name}_from_reference"] = row[name] - ref_record[name] if row[name] is not None and ref_record.get(name) is not None else None
                    except Exception as exc:
                        row.update(status="evaluation_failed", error_type=type(exc).__name__, error_reason=str(exc))
                    if fresh["status"] != "ok":
                        row.update(status=fresh["status"], error_type=fresh.get("error_type"), error_reason=fresh.get("error_reason"))
                else:
                    row.update(status=fit["status"], error_type=fit.get("error_type"), error_reason=fit.get("error_reason"))
                if row["status"] != "ok":
                    row["quality_status"] = "failed"
                elif any(row[k] != "no_warning" for k in ("fit_quality_status", "posterior_quality_status")):
                    row["quality_status"] = "fit_or_posterior_warning"
                row["runtime_seconds"] = row["fit_runtime_seconds"] + (row["posterior_runtime_seconds"] or 0.)
                row["artifact_sha256"] = {str(p.relative_to(output)): sha256_file(p) for p in sorted(output.rglob("*")) if p.is_file() and p.name != "record.json"}
                write_json(record_path, row)
                rows.append(row)
                write_json(directory / "records.json", rows)
                print(f"[r1_overlay] {case} {method}: {row['status']} / {row['quality_status']}", flush=True)
        _csv(directory / "metrics.csv", rows)
        index = {str(p.relative_to(directory)): sha256_file(p) for p in sorted(directory.rglob("*"))
                 if p.is_file() and p.name not in {"artifact_index.json", "run_manifest.json"}}
        write_json(directory / "artifact_index.json", index)
        manifest = {"schema_version": 1, "run_id": str(directory.relative_to(root)) if directory.is_relative_to(root) else str(directory),
            "relative_path": str(directory.relative_to(root)) if directory.is_relative_to(root) else str(directory),
            "experiment": "r1_overlay", "split": config["split"], "status": "completed_with_warnings" if any(r["quality_status"] != "no_warning" for r in rows) else "completed",
            **identity, "code_commit": version["code_commit"], "created_at": utc_now(),
            "wall_seconds": time.perf_counter() - started, "records": len(rows),
            "independent_networks": len(cases), "planned_fits": len(cases) * 2, "planned_matched_posteriors": len(cases) * 2,
            "attempted_fits": sum(r["fit_attempted"] for r in rows), "attempted_matched_posteriors": sum(r["posterior_attempted"] for r in rows),
            "reference_run_id": config["reference_run"], "reference_config_sha256": config["reference_config_sha256"],
            "reference_artifact_index_sha256": config["reference_artifact_index_sha256"],
            "artifact_index_sha256": sha256_file(directory / "artifact_index.json"),
            "coverage": "technical_fixture_only" if technical else "post_review_R1_development_overlay_not_confirmation",
            "original_oracle_gate_unchanged": True, "public_prior_matches_batch_truth": True,
            "causal_error_share_identified": False}
        write_json(directory / "run_manifest.json", manifest)
        verify_run(directory)
        if register:
            _register(root, manifest)
        return directory


def technical_fixture(root, production):
    """Exercise real fit/posterior APIs, both resume stages, and hash rejection."""
    temporary = Path(tempfile.mkdtemp(prefix="ihr-r1-overlay-fixture-", dir="/private/tmp"))
    source = temporary / "reference"
    scenario = {"id": "technical-n8", "n": 8, "kappa2": 1.4, "kappa3": 1., "sigma_u": 0.}
    inference = {"exact_limit": 16, "chains": 2, "burn_in": 10, "samples": 20,
                 "max_candidates": 1000, "time_limit": 10, "gibbs_backend": "auto"}
    config = deepcopy(production)
    config.update(split="smoke", repetitions=1, scenarios=[scenario], inference=inference,
                  reference_run="technical_fixture_reference", fit_method_time_limit=10, posterior_method_time_limit=10)
    config["estimation"]["legacy_fit"].update(outer_iterations=2, stable_iterations=1,
        time_limit=5, inference=inference, inner_inference=inference, final_inference=inference)
    original = {"experiment": "r1", "split": "smoke", "seed": config["seed"], "seed_namespace": 12,
                "repetitions": 1, "scenarios": [scenario], "inference": inference}
    # Two components interleave in global lexicographic candidate order:
    # component A=(0,3,6),(3,6,7), component B=(1,2,4).
    truth = Hypergraph(8, {(0, 3, 6), (3, 6, 7), (1, 2, 4), (0, 3), (4, 5)})
    graph, _ = project(truth)
    rho, pi = .2, 1 / math.comb(7, 2)
    inst = source / "instances/s000-000"
    save_graph(inst / "graph.json", graph)
    save_truth(inst / "truth.json", truth)
    write_json(inst / "oracle_parameters.json", estimate_payload(ParameterEstimate(8, "PE12", rho, pi, "oracle")))
    meta = {"instance_id": "s000-000", "graph_seed": 0, "scenario_id": 0, "replicate_id": 0,
            "scenario": scenario["id"], "n": 8, "sigma_u": 0., "kappa2": 1.4, "kappa3": 1., "split": "smoke",
            "graph_hash": content_hash({"n": 8, "edges": sorted(graph.edges)}),
            "truth_hash": content_hash({"n": 8, "hyperedges": sorted(truth.edges)})}
    meta["input_files_sha256"] = {name: sha256_file(inst / name) for name in ("graph.json", "truth.json", "oracle_parameters.json")}
    write_json(inst / "instance.json", meta)
    seed = derive_seed(config["seed"], "smoke", 0, 0, 90, 12)
    post = fixed_revision_posterior(graph, rho, pi, inference, np.random.default_rng(seed))
    assert tuple(post.higher_prob) != tuple(post.candidate_universe)
    write_json(inst / "reference/higher_prob.json", [{"edge": e, "probability": p} for e, p in post.higher_prob.items()])
    write_json(inst / "reference/record.json", {**meta, **revision_structure_metrics(graph, truth, post), "status": "ok", "inference_seed": seed})
    write_json(source / "config.json", original)
    index = {str(p.relative_to(source)): sha256_file(p) for p in source.rglob("*") if p.is_file()}
    write_json(source / "artifact_index.json", index)
    write_json(source / "run_manifest.json", {"source_sha256": config["required_source_sha256"],
        "artifact_index_sha256": sha256_file(source / "artifact_index.json")})
    for field, name in (("reference_run_manifest_sha256", "run_manifest.json"),
        ("reference_config_sha256", "config.json"), ("reference_artifact_index_sha256", "artifact_index.json")):
        config[field] = sha256_file(source / name)
    declaration = yaml.safe_dump(config, sort_keys=False).encode()
    arguments = {"technical": True, "reference_override": source, "output_base": temporary / "output", "register": False}
    before = dict(CALL_COUNTS)
    out = run_overlay(root, config, declaration, **arguments)
    first_counts = {k: CALL_COUNTS[k] - before[k] for k in before}
    assert first_counts == {"fit": 2, "posterior": 2}
    rows = read_json(out / "records.json")
    assert all(r["status"] == "ok" and r["inference_seed"] == seed for r in rows)
    before = dict(CALL_COUNTS)
    run_overlay(root, config, declaration, **arguments)
    assert CALL_COUNTS == before
    # Simulate interruption after fitting but before its external posterior.
    method = out / "instances/s000-000/PE01-U"
    for name in ("run_manifest.json", "artifact_index.json"):
        (out / name).unlink()
    for name in ("record.json", "posterior_phase.json", "matched_posterior.json", "matched_posterior_diagnostics.json"):
        (method / name).unlink()
    before = dict(CALL_COUNTS)
    run_overlay(root, config, declaration, **arguments)
    resumed_counts = {k: CALL_COUNTS[k] - before[k] for k in before}
    assert resumed_counts == {"fit": 0, "posterior": 1}
    estimate_path = method / "estimate.json"
    saved = estimate_path.read_bytes()
    estimate_path.write_bytes(saved + b"\n")
    rejected = False
    try:
        run_overlay(root, config, declaration, **arguments)
    except ValueError:
        rejected = True
    finally:
        estimate_path.write_bytes(saved)
    assert rejected
    verify_run(out)
    return {"status": "passed", "technical_fixture_only": True, "production_graphs_fitted": 0,
        "fixture_directory": str(temporary), "output_directory": str(out), "initial_calls": first_counts,
        "complete_resume_new_calls": {"fit": 0, "posterior": 0}, "fit_checkpoint_resume_calls": resumed_counts,
        "tampered_artifact_rejected": rejected, "strict_decision_id": config["decision_id"],
        "reference_seed_reused": True, "interleaved_component_candidate_order_checked": True,
        "methods": config["methods"], "script_sha256": sha256_file(SCRIPT),
        "production_config_hash": content_hash(production), "source_sha256": config["required_source_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path, default=SCRIPT.with_name("r1_mcem_overlay.yaml"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Run/resume the declared 40-graph diagnostic")
    action.add_argument("--technical-fixture", action="store_true", help="Only deterministic n=8 API/checkpoint validation")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)
    with threadpool_limits(limits=1):
        if args.technical_fixture:
            result = technical_fixture(args.root.resolve(), config)
            write_json(SCRIPT.with_name("r1_overlay_fixture_validation.json"), result)
            print(json.dumps(result, indent=2))
        elif args.run:
            print(run_overlay(args.root.resolve(), config, config_bytes))
        else:
            *_, cases = prepare(args.root.resolve(), config)
            print(json.dumps({"action": "plan_only_no_fits", "networks": len(cases),
                "planned_fits": len(cases) * 2, "planned_matched_posteriors": len(cases) * 2,
                "config_hash": content_hash(config), "script_sha256": sha256_file(SCRIPT),
                "explicit_run_required": True}, indent=2))


if __name__ == "__main__":
    main()
