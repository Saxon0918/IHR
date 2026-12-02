"""Resource-bounded revision experiments with independent provenance and truth isolation.

Historical E-series runners and records are untouched. R2 estimates parameters;
R1 freezes parameters/candidates/inference and changes one error mechanism.
"""
from __future__ import annotations

from dataclasses import asdict
from itertools import combinations
from pathlib import Path
import csv
import json
import math
import subprocess
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
import yaml

from .data import Graph, Hypergraph, all_pairs, pairs_of, project, sample_uniform, _sample_order
from .candidates import enumerate_candidates
from .io import content_hash, sha256_file, write_json, save_graph, save_truth, save_scores
from .provenance import environment, utc_now, _manifest_lock
from .revision_types import ParameterEstimate

STAGES = {"smoke": 0, "development": 1, "confirmation": 2, "real_holdout": 3}


def revision_version(root):
    root = Path(root)
    paths = sorted(set(list((root / "src").rglob("*.py")) + list((root / "tests").rglob("*.py")) +
                       list((root / "configs").rglob("*.yaml")) + list(root.glob("requirements*.lock")) +
                       [root / "pyproject.toml", root / "docs/research_protocol.md", root / "docs/revision_protocol.md"]))
    files = {str(p.relative_to(root)): sha256_file(p) for p in paths if p.exists()}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"code_commit": commit, "source_sha256": content_hash(files), "source_files": files}


def derive_seed(master, stage, scenario, replicate, stream, namespace=0):
    return int(np.random.SeedSequence([int(master), STAGES[stage], int(namespace), int(scenario), int(replicate), int(stream)]).generate_state(1)[0])


def generate_revision_instance(scenario, seed):
    """Evaluation-side generator. Its oracle outputs never enter graph-only estimators."""
    n = int(scenario["n"])
    k2, k3, sigma = map(float, (scenario.get("kappa2", 5), scenario.get("kappa3", 1), scenario.get("sigma_u", 0)))
    if n < 3 or not 0 <= k2 <= n - 1 or not 0 <= k3 <= math.comb(n - 1, 2) or sigma < 0:
        raise ValueError("Invalid revision generator settings")
    rng_u, rng_d, rng_z = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    pi = k3 / math.comb(n - 1, 2)
    if sigma == 0:
        rho = k2 / (n - 1)
        dyads = set(sample_uniform(n, {2: rho}, rng_d).edges)
        alpha, u = (float(logit(rho)) if 0 < rho < 1 else None), np.zeros(n)
    else:
        pairs = all_pairs(n)
        u = rng_u.normal(0, sigma, n); u -= u.mean()
        offsets = np.array([u[i] + u[j] for i, j in pairs])
        if k2 in (0, n - 1):
            probabilities = np.full(len(pairs), k2 / (n - 1)); alpha = None
        else:
            alpha = float(brentq(lambda a: 2 * expit(a + offsets).sum() / n - k2, -100, 100))
            probabilities = expit(alpha + offsets)
        rho = dict(zip(pairs, map(float, probabilities)))
        dyads = {a for a, p in rho.items() if rng_d.random() < p}
    triples = _sample_order(n, 3, pi, rng_z)
    truth = Hypergraph(n, dyads | triples)
    graph, _ = project(truth)
    return graph, truth, rho, pi, {"alpha": alpha, "u": u.tolist(), "expected_dyad_degree": k2,
                                  "expected_triple_degree": k3, "parameterization": "kappa2/(n-1)_or_exact_expected_degree_logistic"}


def rho_values(rho, pairs):
    return np.full(len(pairs), float(rho)) if np.isscalar(rho) else np.array([rho[a] for a in pairs], dtype=float)


def estimate_payload(estimate):
    payload = {"n": estimate.n, "method_id": estimate.method_id, "pi": estimate.pi,
               "kappa3": estimate.kappa3, "information_regime": estimate.information_regime,
               "parameters": estimate.parameters, "diagnostics": estimate.diagnostics}
    if np.isscalar(estimate.rho):
        payload.update(rho_kind="uniform_scalar", rho=float(estimate.rho))
    else:
        payload.update(rho_kind="all_pairs_lexicographic", rho_values=rho_values(estimate.rho, all_pairs(estimate.n)).tolist())
    return payload


def parameter_metrics(graph, truth, true_rho, true_pi, estimate):
    pairs = all_pairs(graph.n)
    real, fitted = rho_values(true_rho, pairs), rho_values(estimate.rho, pairs)
    if fitted.shape != real.shape or not np.isfinite(fitted).all() or np.any((fitted < 0) | (fitted > 1)):
        raise ValueError("Invalid estimated pair probabilities")
    index = enumerate_candidates(graph, 3, max_candidates=1_000_000)
    candidate_pairs = {a for e in index.candidates for a in pairs_of(e)}
    truth_pairs = {a for e in truth.edges if len(e) == 3 for a in pairs_of(e)}
    subsets = {"all": np.ones(len(pairs), bool),
               "observed": np.array([a in graph.edges for a in pairs]),
               "candidate": np.array([a in candidate_pairs for a in pairs]),
               "true_triple": np.array([a in truth_pairs for a in pairs])}
    result = {"estimated_kappa2": float(2 * fitted.sum() / graph.n),
              "true_kappa2": float(2 * real.sum() / graph.n), "estimated_kappa3": estimate.kappa3,
              "true_kappa3": true_pi * math.comb(graph.n - 1, 2),
              "candidate_count": len(index.candidates), "candidate_pairs": len(candidate_pairs),
              "generated_dyads": sum(len(e) == 2 for e in truth.edges),
              "generated_triads": sum(len(e) == 3 for e in truth.edges)}
    for name, keep in subsets.items():
        r, f = real[keep], fitted[keep]
        valid = (r > 0) & (f > 0)
        undefined = int(np.sum(r == 0))
        infinite = bool(np.any((r > 0) & (f == 0)))
        result.update({f"pair_count_{name}": int(keep.sum()),
                       f"mse_rho_{name}": float(np.mean((f - r) ** 2)) if len(r) else None,
                       f"logmae_rho_{name}": float(np.mean(np.abs(np.log(f / r)))) if len(r) and valid.all() else None,
                       f"logmae_infinite_{name}": infinite, f"zero_true_rho_{name}": undefined,
                       f"zero_estimated_rho_{name}": int(np.sum(f == 0))})
    result["kappa2_error"] = result["estimated_kappa2"] - result["true_kappa2"]
    result["kappa3_error"] = None if estimate.kappa3 is None else estimate.kappa3 - result["true_kappa3"]
    result["kappa3_absolute_error"] = None if estimate.kappa3 is None else abs(result["kappa3_error"])
    result["null_false_expected_triples"] = math.comb(graph.n, 3) * estimate.pi if true_pi == 0 and estimate.pi is not None else None
    return result


def estimate_parameters(graph, method_id, public_config, rng, *, known_pi=None, oracle_dyads=None):
    """Dispatch with explicit information permissions; truth is not a normal input."""
    from .moment_estimation import estimate_moments
    from .composite_likelihood import fit_naive_logistic, fit_edge_composite, fit_triad_composite
    config = dict(public_config)
    forbidden = {"truth", "true_rho", "true_pi", "true_communities", "true_hyperedges", "oracle_data"} & set(config)
    if forbidden:
        raise ValueError(f"Evaluation-only fields in public configuration: {sorted(forbidden)}")
    model = "degree" if method_id.endswith("-D") else "uniform"
    config["model"] = model
    if known_pi is not None and not method_id.startswith(("PE02", "PE06", "PE11")):
        raise ValueError("This graph-only method is not permitted oracle pi")
    if oracle_dyads is not None and method_id != "PE10-D":
        raise ValueError("Oracle dyads are reserved for PE10-D")
    if method_id in {"PE04", "PE05"}:
        return estimate_moments(graph, "wedge" if method_id == "PE04" else "triangle", config.get("moments", {}))
    if method_id.startswith("PE00"):
        return fit_naive_logistic(graph, config, rng)
    if method_id.startswith("PE06"):
        if known_pi is None:
            raise ValueError("PE06 requires explicitly provided known_pi")
        return fit_edge_composite(graph, known_pi, config, rng)
    if method_id.startswith(("PE07", "PE08")):
        if method_id.startswith("PE07"): config["omega"] = 1.0
        return fit_triad_composite(graph, config, rng)
    if method_id == "PE10-D":
        if oracle_dyads is None:
            raise ValueError("PE10-D requires explicit oracle dyads")
        result = fit_naive_logistic(oracle_dyads, config, rng)
        result.method_id = method_id; result.information_regime = "oracle_D"
        result.diagnostics["oracle_input"] = "actual_dyadic_subgraph"
        return result
    if method_id.startswith(("PE01", "PE02", "PE03")):
        from .background import fit_background
        fit = dict(config.get("legacy_fit", {}))
        fit["lambda_u"] = float(config.get("lambda_u", 1))
        fit["learn_pi"] = method_id.startswith("PE03")
        # Native historical fitting reads prior_expected_degree. Both public
        # declarations may be supplied, but must describe the same triple prior.
        if "public_kappa3" in config and "prior_expected_degree" in fit:
            degrees = fit["prior_expected_degree"]
            native_degree = degrees.get(3, degrees.get("3", 1.0)) if isinstance(degrees, dict) else degrees
            if float(config["public_kappa3"]) != float(native_degree):
                raise ValueError("Conflicting public_kappa3 and legacy_fit.prior_expected_degree")
        fit.setdefault("prior_expected_degree", float(config.get("public_kappa3", 1)))
        if method_id.startswith("PE02"):
            if known_pi is None: raise ValueError("PE02 requires known pi")
            fit["pi"] = {3: known_pi}
        started = time.perf_counter()
        result = fit_background(graph, model, 3, fit, rng)
        regime = "oracle_pi" if method_id.startswith("PE02") else "graph_and_public_prior" if method_id.startswith("PE01") else "graph_only"
        return ParameterEstimate(graph.n, method_id, result.rho, result.pi[3], regime,
                                 {"alpha": result.diagnostics.get("alpha"), "u": result.diagnostics.get("u")},
                                 {**result.diagnostics, "wall_seconds": time.perf_counter() - started,
                                  "legacy_positive_pi_floor_preserved": True,
                                  "objective_type": "historical_regularized_EM_or_MCEM"})
    raise ValueError(f"Unsupported parameter estimator {method_id}")


def _register(root, manifest):
    path = root / "reports/revision/results_manifest.json"
    with _manifest_lock(root / "reports/revision/.manifest.lock"):
        data = json.loads(path.read_text()) if path.exists() else {"schema_version": 1, "experiments": []}
        data["experiments"] = [r for r in data["experiments"] if r["run_id"] != manifest["run_id"]] + [manifest]
        write_json(path, data)


def _csv(path, rows):
    keys = sorted({k for row in rows for k, v in row.items() if not isinstance(v, (dict, list, tuple))})
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)


def _quality(estimate):
    if not estimate.diagnostics.get("converged", False): return "fit_warning"
    final = estimate.diagnostics.get("final_posterior", estimate.diagnostics.get("final_inference", {}))
    if final.get("sampling_quality") == "engineering_warning": return "sampling_warning"
    return "no_warning"


def _verify_cached_row(output, row, version, meta):
    if row.get("source_sha256") != version["source_sha256"]:
        raise ValueError("Stale cached method source")
    if row.get("graph_hash") != meta["graph_hash"] or row.get("truth_hash") != meta["truth_hash"]:
        raise ValueError("Cached method input mismatch")
    for name, digest in row.get("artifact_sha256", {}).items():
        if sha256_file(output / name) != digest:
            raise ValueError(f"Cached method artifact changed: {name}")


def _method_artifacts(output):
    return {str(p.relative_to(output)): sha256_file(p) for p in sorted(output.rglob("*"))
            if p.is_file() and p.name != "record.json"}


def run_revision(config_path, root, *, resume=True):
    root = Path(root); config = yaml.safe_load(Path(config_path).read_text())
    experiment = config.get("experiment")
    if experiment not in {"r0", "r0_em", "r1", "r2"}:
        raise ValueError("This Phase A/B release supports r0, r0_em, r1 and r2; later stages are gated")
    stage = config.get("split", "development")
    if stage not in {"smoke", "development"}:
        raise ValueError("Confirmation/real holdout requires a separately frozen stage decision")
    version = revision_version(root); cfg_hash = content_hash(config)
    directory = root / "revision_runs" / experiment / cfg_hash[:12] / version["source_sha256"][:12]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "run_manifest.json").exists() and resume:
        manifest = json.loads((directory / "run_manifest.json").read_text())
        if manifest["source_sha256"] != version["source_sha256"]: raise ValueError("Source changed")
        index_file = directory / "artifact_index.json"
        if sha256_file(index_file) != manifest["artifact_index_sha256"]:
            raise ValueError("Run artifact index changed")
        for relative, digest in json.loads(index_file.read_text()).items():
            if sha256_file(directory / relative) != digest:
                raise ValueError(f"Run artifact changed: {relative}")
        _register(root, manifest); return directory
    for name, value in [("config.json", config), ("source_version.json", version), ("environment.json", environment())]:
        write_json(directory / name, value)
    if experiment != "r0":
        gate_path = root / "reports/revision/r0_gate.json"
        if not gate_path.exists(): raise RuntimeError("Run current-source revision R0 first")
        gate = json.loads(gate_path.read_text())
        if gate.get("status") != "passed" or gate.get("source_sha256") != version["source_sha256"]:
            raise RuntimeError("Current-source mathematical and regression gate has not passed")
        if stage == "development" and not gate.get("development_authorized", False):
            raise RuntimeError("Review the matched EM and integration smoke before development runs")
        if config.get("requires_gate_b_development_support"):
            support_path = root / "reports/revision/gate_b_development.json"
            support = json.loads(support_path.read_text()) if support_path.exists() else {}
            if not support.get("development_support") or support.get("source_sha256") != version["source_sha256"]:
                raise RuntimeError("Degree development requires current-source uniform Gate B development support")
            write_json(directory / "uniform_development_gate.json", support)
        write_json(directory / "math_stage_gate.json", gate)
    started = time.perf_counter()
    if experiment == "r0":
        from .revision_validation import run_revision_validation
        report = run_revision_validation(root, config)
        write_json(directory / "validation.json", report)
        status = "completed" if report.get("status") in {"passed", "pass", "PASS"} else "completed_with_warnings" if report.get("status") == "partial" else "failed"
        rows = []
    elif experiment == "r0_em":
        rows = _run_em(root, directory, config, version, resume)
        status = "completed_with_warnings" if any(r["status"] != "ok" for r in rows) else "completed"
    elif experiment == "r1":
        rows = _run_sensitivity(root, directory, config, version, resume)
        status = "completed_with_warnings" if any(r["status"] != "ok" for r in rows) else "completed"
    else:
        rows = _run_parameters(root, directory, config, version, resume)
        status = "completed_with_warnings" if any(r["status"] != "ok" for r in rows) else "completed"
    if rows:
        write_json(directory / "records.json", rows); _csv(directory / "metrics.csv", rows)
    index = {str(p.relative_to(directory)): sha256_file(p) for p in sorted(directory.rglob("*"))
             if p.is_file() and p.name not in {"run_manifest.json", "artifact_index.json"}}
    write_json(directory / "artifact_index.json", index)
    manifest = {"schema_version": 1, "run_id": str(directory.relative_to(root)), "experiment": experiment,
                "status": status, "split": stage, "config_hash": cfg_hash,
                "source_sha256": version["source_sha256"], "code_commit": version["code_commit"],
                "created_at": utc_now(), "wall_seconds": time.perf_counter() - started,
                "records": len(rows), "original_oracle_gate_unchanged": True,
                "artifact_index_sha256": sha256_file(directory / "artifact_index.json"),
                "relative_path": str(directory.relative_to(root)), "coverage": "declared_resource_bounded_development"}
    write_json(directory / "run_manifest.json", manifest); _register(root, manifest)
    return directory


def _instance(directory, config, scenario, scenario_id, rep):
    seed = derive_seed(config["seed"], config["split"], scenario_id, rep, 0, config.get("seed_namespace", 0))
    graph, truth, rho, pi, latent = generate_revision_instance(scenario, seed)
    identity = f"s{scenario_id:03d}-{rep:03d}"
    out = directory / "instances" / identity
    graph_digest = content_hash({"n": graph.n, "edges": sorted(graph.edges)})
    truth_digest = content_hash({"n": truth.n, "hyperedges": sorted(truth.edges)})
    if (out / "instance.json").exists():
        previous = json.loads((out / "instance.json").read_text())
        if previous["graph_hash"] != graph_digest or previous["truth_hash"] != truth_digest:
            raise ValueError("Deterministic instance mismatch on resume")
        for filename, digest in previous.get("input_files_sha256", {}).items():
            if sha256_file(out / filename) != digest:
                raise ValueError(f"Saved input changed: {filename}")
    save_graph(out / "graph.json", graph); save_truth(out / "truth.json", truth)
    oracle = ParameterEstimate(graph.n, "PE12", rho, pi, "oracle", latent)
    write_json(out / "oracle_parameters.json", estimate_payload(oracle))
    meta = {"instance_id": identity, "graph_seed": seed, "graph_hash": graph_digest,
            "truth_hash": truth_digest, "scenario": scenario.get("id", str(scenario_id)),
            "scenario_id": scenario_id, "replicate_id": rep, "n": graph.n,
            "kappa2": scenario.get("kappa2", 5), "kappa3": scenario.get("kappa3", 1),
            "sigma_u": scenario.get("sigma_u", 0), "split": config["split"]}
    meta["input_files_sha256"] = {name: sha256_file(out / name) for name in ("graph.json", "truth.json", "oracle_parameters.json")}
    write_json(out / "instance.json", meta)
    return graph, truth, rho, pi, out, meta


def _run_parameters(root, directory, config, version, resume):
    from .experiments import monitored_budget
    rows = []
    for s, scenario in enumerate(config["scenarios"]):
        for rep in range(int(scenario.get("repetitions", config.get("repetitions", 5)))):
            graph, truth, rho, pi, out, meta = _instance(directory, config, scenario, s, rep)
            methods = scenario.get("methods", config.get("methods"))
            if not methods:
                raise ValueError("Each parameter scenario needs declared methods")
            for j, method in enumerate(methods):
                output = out / method; record_path = output / "record.json"
                if resume and record_path.exists():
                    row = json.loads(record_path.read_text())
                    _verify_cached_row(output, row, version, meta)
                    if row.get("estimate_sha256") and sha256_file(output / "estimate.json") != row["estimate_sha256"]:
                        raise ValueError("Saved estimate changed")
                    rows.append(row); continue
                method_seed = derive_seed(config["seed"], config["split"], s, rep, 100 + j, config.get("seed_namespace", 0))
                row = {**meta, "method_id": method, "method_seed": method_seed,
                       "source_sha256": version["source_sha256"], "status": "ok"}
                clock = time.perf_counter()
                try:
                    with monitored_budget(float(config.get("method_time_limit", 90))) as memory:
                        extra = {"known_pi": pi} if method.startswith(("PE02", "PE06")) else {}
                        if method == "PE10-D": extra["oracle_dyads"] = Graph(graph.n, [e for e in truth.edges if len(e) == 2])
                        estimate = estimate_parameters(graph, method, config.get("estimation", {}),
                                                       np.random.default_rng(method_seed), **extra)
                    write_json(output / "estimate.json", estimate_payload(estimate))
                    row["estimate_sha256"] = sha256_file(output / "estimate.json")
                    row.update(parameter_metrics(graph, truth, rho, pi, estimate))
                    row.update(information_regime=estimate.information_regime, quality_status=_quality(estimate),
                               fit_status=estimate.diagnostics.get("status"), converged=estimate.diagnostics.get("converged"),
                               boundary_zero=estimate.pi == 0, boundary_upper=estimate.diagnostics.get("boundary_upper", estimate.diagnostics.get("boundary_flags", {}).get("kappa_upper")),
                               moment_negative_raw=estimate.diagnostics.get("negative_raw_pi"),
                               moment_lower_clipped=estimate.diagnostics.get("lower_clipped"),
                               moment_upper_clipped=estimate.diagnostics.get("upper_clipped"),
                               **memory)
                    if estimate.pi is None and method != "PE10-D" and not method.startswith("PE00"):
                        row["status"] = "not_applicable"
                        row["quality_status"] = "not_applicable"
                except Exception as exc:
                    row.update(status="timeout" if isinstance(exc, TimeoutError) else "numeric_error",
                               error_type=type(exc).__name__, error_reason=str(exc), quality_status="failed")
                row["runtime_seconds"] = time.perf_counter() - clock
                row["artifact_sha256"] = _method_artifacts(output)
                write_json(record_path, row); rows.append(row)
            write_json(directory / "records.json", rows)
            print(f"[r2] {scenario.get('id',s)} {rep+1}/{scenario.get('repetitions',config.get('repetitions',5))}", flush=True)
    return rows


def revision_structure_metrics(graph, truth, post):
    """Versioned decision/NLL rules; do not relabel historical clipped fields."""
    from .evaluation import probability_metrics
    candidates = tuple(post.candidate_universe)
    actual = {e for e in truth.edges if len(e) == 3}
    selected = {e for e in candidates if post.higher_prob.get(e, 0) > 0.5}
    tp, fp, fn = len(selected & actual), len(selected - actual), len(actual - selected)
    labels = [int(e in actual) for e in candidates]; scores = [post.higher_prob.get(e, 0) for e in candidates]
    metrics = probability_metrics(labels, scores)
    inf = metrics["nll_is_theoretically_infinite"]
    nll = None if inf else (float(np.mean([-math.log(p) if z else -math.log1p(-p) for z, p in zip(labels, scores)])) if labels else None)
    return {"tp_3": tp, "fp_3": fp, "fn_3": fn,
            "f1_3": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
            "recall_3": tp / len(actual) if actual else None,
            "ap_3": metrics["ap"], "brier_3_feasible": metrics["brier"],
            "nll_3_feasible": nll, "nll_3_is_infinite": inf,
            "clipped_nll_3_feasible": metrics["nll"], "nll_epsilon": metrics["nll_epsilon"],
            "probability_zero_one_conflicts": metrics["zero_one_reverse_errors"],
            "prediction_count_3": len(selected), "any_fp_3": int(fp > 0),
            "decision_id": "revision_marginal_strict_gt_0.5", "empty_empty_f1": 1,
            "evaluation_universe": "all_observed_triangles"}


def fixed_revision_posterior(graph, rho, pi, inference, rng):
    from .inference import posterior, PosteriorResult
    if pi != 0:
        return posterior(graph, rho, {3: pi}, 3, inference, rng)
    pairs = all_pairs(graph.n); values = rho_values(rho, pairs)
    likelihood = [p if a in graph.edges else 1 - p for a, p in zip(pairs, values)]
    if any(p == 0 for p in likelihood): raise ValueError("Observation impossible under null background")
    index = enumerate_candidates(graph, 3, max_candidates=inference.get("max_candidates", 100000))
    if index.truncated:
        raise ValueError("Null inference still requires the complete declared evaluation candidate universe")
    candidates = tuple(index.candidates)
    return PosteriorResult(higher_prob={e: 0.0 for e in candidates}, dyad_prob={a: float(a in graph.edges) for a in pairs},
                           cover_prob={a: 0.0 for a in pairs}, marginal_edges=set(graph.edges),
                           feasible_edges=set(graph.edges), joint_map_edges=set(graph.edges),
                           log_evidence=sum(math.log(p) for p in likelihood), candidate_universe=candidates,
                           diagnostics={"status": "complete", "inference_kind": "analytic_null", "sampling_quality": "not_applicable_exact", "declared_draws_completed": True})


def _run_sensitivity(root, directory, config, version, resume):
    from .parameter_sensitivity import conditional_perturbation, posterior_sensitivity_bound, posterior_max_probability
    from .experiments import monitored_budget
    rows = []
    for s, scenario in enumerate(config["scenarios"]):
        for rep in range(int(config.get("repetitions", 5))):
            graph, truth, rho, pi, out, meta = _instance(directory, config, scenario, s, rep)
            pairs = all_pairs(graph.n); real = rho_values(rho, pairs)
            seed = derive_seed(config["seed"], config["split"], s, rep, 50, config.get("seed_namespace", 0))
            rng = np.random.default_rng(seed)
            independent = rng.normal(size=len(pairs)); nodes = rng.normal(0, 1 / math.sqrt(2), graph.n)
            shared = np.array([nodes[i] + nodes[j] for i, j in pairs])
            directions = {"independent": independent, "node_shared": shared}
            write_json(out / "error_directions.json", {k: v.tolist() for k, v in directions.items()})
            direction_hash = content_hash({k: v.tolist() for k, v in directions.items()})
            from .revision_sampling import sample_fixed_joint
            joint_path = out / "reference_joint_samples.json"
            if resume and joint_path.exists():
                joint_data = json.loads(joint_path.read_text())
                if joint_data["source_sha256"] != version["source_sha256"]:
                    raise ValueError("Stale joint-reference source")
                if content_hash({"candidates": joint_data["candidates"], "joint_samples": joint_data["joint_samples"]}) != joint_data["samples_content_hash"]:
                    raise ValueError("Saved reference joint samples changed")
            else:
                auxiliary_seed = derive_seed(config["seed"], config["split"], s, rep, 51, config.get("seed_namespace", 0))
                try:
                    joint = sample_fixed_joint(graph, rho, pi, {**config["inference"], "diagnostic_stride": min(32, int(config["inference"].get("samples", 1000))),
                                                               "max_joint_samples": 128}, np.random.default_rng(auxiliary_seed))
                    joint_data = {"candidates": list(joint.candidates), "joint_samples": joint.joint_samples.tolist(), "diagnostics": joint.diagnostics}
                except Exception as exc:
                    index = enumerate_candidates(graph, 3, max_candidates=config["inference"].get("max_candidates", 100000))
                    joint_data = {"candidates": list(index.candidates), "joint_samples": [],
                                  "diagnostics": {"status": "failed", "error_type": type(exc).__name__, "error_reason": str(exc)}}
                joint_data.update(source_sha256=version["source_sha256"], graph_hash=meta["graph_hash"],
                                  inference_seed=auxiliary_seed, purpose="sparse_reference_conditioning_only_not_main_marginals")
                joint_data["samples_content_hash"] = content_hash({"candidates": joint_data["candidates"], "joint_samples": joint_data["joint_samples"]})
                write_json(joint_path, joint_data)
            joint_candidates = tuple(tuple(e) for e in joint_data["candidates"])
            joint_states = np.asarray(joint_data["joint_samples"], dtype=np.int8).reshape((-1, len(joint_candidates))) if joint_candidates else np.empty((len(joint_data["joint_samples"]), 0))
            pair_columns = {a: [] for e in joint_candidates for a in pairs_of(e)}
            for col, edge in enumerate(joint_candidates):
                for a in pairs_of(edge): pair_columns[a].append(col)
            joint_cover_counts = {a: joint_states[:, columns].sum(axis=1) for a, columns in pair_columns.items()}
            reference = None
            for j, condition in enumerate(config["perturbations"]):
                output = out / condition["id"]; path = output / "record.json"
                common_seed = derive_seed(config["seed"], config["split"], s, rep, 90, config.get("seed_namespace", 0))
                kind, amount = condition["kind"], float(condition["value"])
                error = np.full(len(pairs), amount) if kind == "bias" else amount * directions[kind] if kind in directions else np.zeros(len(pairs))
                changed = real * amount if kind == "multiply" else expit(logit(real) + error)
                changed_pi = float(expit(logit(pi) + amount)) if kind == "prior" else pi
                estimated = dict(zip(pairs, map(float, changed)))
                row = {**meta, "condition_id": condition["id"], "perturbation_kind": kind,
                       "perturbation_value": amount, "inference_seed": common_seed,
                       "source_sha256": version["source_sha256"], "error_direction_hash": direction_hash,
                       "reference_joint_samples": len(joint_states),
                       "reference_joint_diagnostic_status": joint_data["diagnostics"].get("status"),
                       "reference_joint_samples_hash": joint_data["samples_content_hash"],
                       "status": "ok", "information_regime": "oracle_parameter_intervention"}
                if resume and path.exists():
                    previous = json.loads(path.read_text())
                    _verify_cached_row(output, previous, version, meta)
                    rows.append(previous)
                    # Reference marginals are loaded, not recomputed with different RNG.
                    if condition["id"] == "reference" and previous["status"] == "ok":
                        reference = {tuple(r["edge"]): r["probability"] for r in json.loads((output / "higher_prob.json").read_text())}
                    continue
                clock = time.perf_counter()
                if np.any(changed > 1) or np.any(changed < 0):
                    row.update(status="not_applicable", error_reason="Uniform multiplier violates probability bounds; no clipping or inference attempted",
                               quality_status="not_applicable", runtime_seconds=None, artifact_sha256={})
                    write_json(path, row); rows.append(row); continue
                try:
                    with monitored_budget(float(config.get("method_time_limit", 90))) as memory:
                        post = fixed_revision_posterior(graph, estimated, changed_pi, config["inference"], np.random.default_rng(common_seed))
                    if condition["id"] == "reference": reference = dict(post.higher_prob)
                    if reference is None: raise ValueError("Reference must be the first perturbation")
                    candidates = tuple(post.candidate_universe)
                    if candidates != joint_candidates:
                        raise ValueError("Joint-reference and main candidate universes differ")
                    bounds = posterior_sensitivity_bound(candidates, rho, estimated, pi, changed_pi, exact_max_candidates=8)
                    true_high = [e for e in truth.edges if len(e) == 3]
                    conditional = []
                    for col, edge in enumerate(candidates):
                        for conditioning, selected in [("empty_others", ()), ("true_others_oracle", [e for e in true_high if e != edge])]:
                            value = conditional_perturbation(edge, selected, rho, estimated, pi, changed_pi)
                            conditional.append({"edge": edge, "conditioning": conditioning, **value})
                        if not len(joint_states):
                            conditional.append({"edge": edge, "conditioning": "fixed_reference_sparse_joint_samples", "status": "unavailable", "samples": 0})
                            continue
                        edge_pairs = pairs_of(edge)
                        new_pair_mask = np.column_stack([joint_cover_counts[a] - joint_states[:, col] == 0 for a in edge_pairs])
                        log_error = np.array([math.log(estimated[a]) - math.log(rho[a] if isinstance(rho, dict) else rho) for a in edge_pairs])
                        local_bound = new_pair_mask @ np.abs(log_error) + abs(float(logit(changed_pi) - logit(pi)))
                        signed_error = new_pair_mask @ log_error
                        conditional.append({"edge": edge, "conditioning": "fixed_reference_sparse_joint_samples",
                                            "samples": len(joint_states), "mean_signed_background_log_error": float(signed_error.mean()),
                                            "mean_absolute_log_odds_bound": float(local_bound.mean()),
                                            "q05_absolute_log_odds_bound": float(np.quantile(local_bound, .05)),
                                            "q95_absolute_log_odds_bound": float(np.quantile(local_bound, .95)),
                                            "joint_samples_hash": joint_data["samples_content_hash"]})
                    write_json(output / "conditional_errors.json", conditional)
                    write_json(output / "sensitivity_bounds.json", bounds)
                    write_json(output / "higher_prob.json", [{"edge": e, "probability": p} for e, p in post.higher_prob.items()])
                    write_json(output / "diagnostics.json", post.diagnostics)
                    row.update(revision_structure_metrics(graph, truth, post))
                    pm = parameter_metrics(graph, truth, rho, pi, ParameterEstimate(graph.n, "R1", estimated, changed_pi, "oracle"))
                    row.update({k: v for k, v in pm.items() if not k.startswith("generated_")})
                    pmax = [posterior_max_probability(e, estimated, changed_pi) for e in candidates]
                    row.update(marginal_mae_from_reference=float(np.mean([abs(post.higher_prob[e] - reference[e]) for e in candidates])) if candidates else 0,
                               tv_global_bound=bounds["tv_bound"],
                               mean_component_bound=float(np.mean([c["tv_bound"] for c in bounds["components"]])) if bounds["components"] else 0,
                               pmax_below_half_fraction=float(np.mean(np.array(pmax) < .5)) if pmax else None,
                               quality_status="sampling_warning" if post.diagnostics.get("sampling_quality") == "engineering_warning" else "no_warning",
                               **memory)
                    if not len(joint_states): row["quality_status"] = "reference_sampling_warning"
                except Exception as exc:
                    row.update(status="timeout" if isinstance(exc, TimeoutError) else "numeric_error", error_type=type(exc).__name__, error_reason=str(exc), quality_status="failed")
                row["runtime_seconds"] = time.perf_counter() - clock
                row["artifact_sha256"] = _method_artifacts(output)
                write_json(path, row); rows.append(row)
            write_json(directory / "records.json", rows)
            print(f"[r1] {scenario.get('id',s)} {rep+1}/{config.get('repetitions',5)}", flush=True)
    return rows


def _run_em(root, directory, config, version, resume):
    from .revision_em import exact_em_compare
    rows = []
    for s, scenario in enumerate(config["scenarios"]):
        for rep in range(int(config.get("repetitions", 5))):
            graph, truth, rho, pi, out, meta = _instance(directory, config, scenario, s, rep)
            for j, setting in enumerate(config["comparisons"]):
                key = setting["id"]; path = out / key / "comparison.json"
                seed = derive_seed(config["seed"], config["split"], s, rep, 200 + j, config.get("seed_namespace", 0))
                row = {**meta, "comparison_id": key, "method_seed": seed,
                       "source_sha256": version["source_sha256"], "status": "ok"}
                record_path = path.parent / "record.json"
                if resume and record_path.exists():
                    previous = json.loads(record_path.read_text())
                    _verify_cached_row(path.parent, previous, version, meta)
                    rows.append(previous); continue
                clock = time.perf_counter()
                try:
                    cfg = {**config["estimation"], **{k: v for k, v in setting.items() if k not in {"id", "fixed_pi"}}}
                    kwargs = {"known_pi": pi} if setting.get("fixed_pi") else {}
                    result = exact_em_compare(graph, cfg, np.random.default_rng(seed), **kwargs)
                    write_json(path, result)
                    row.update(comparison_status=result.get("status"), same_initialization=result.get("same_initialization"),
                               same_penalty=result.get("same_penalty"), artifact_path=str(path.relative_to(root)))
                    if result.get("status") in {"resource_skipped", "resource_skip", "skipped"}:
                        row["status"] = "resource_skipped"
                    elif result.get("status") != "completed":
                        row["status"] = "numeric_error"
                    elif not result.get("same_initialization") or not result.get("same_penalty"):
                        row["status"] = "invalid_control"
                    for name in ("exact", "mcem"):
                        diagnostic = (result.get(f"{name}_estimate") or {}).get("diagnostics", {})
                        row[f"{name}_fit_status"] = diagnostic.get("status")
                        row[f"{name}_converged"] = diagnostic.get("converged")
                    row["quality_status"] = "no_warning" if row["status"] == "ok" and row.get("exact_converged") and row.get("mcem_converged") else "fit_warning"
                except Exception as exc:
                    row.update(status="resource_skipped" if "component" in str(exc).lower() and "limit" in str(exc).lower() else "numeric_error",
                               error_type=type(exc).__name__, error_reason=str(exc))
                row["runtime_seconds"] = time.perf_counter() - clock
                row["artifact_sha256"] = _method_artifacts(path.parent)
                write_json(record_path, row); rows.append(row)
            write_json(directory / "records.json", rows)
            print(f"[r0_em] {scenario.get('id',s)} {rep+1}/{config.get('repetitions',5)}", flush=True)
    return rows
