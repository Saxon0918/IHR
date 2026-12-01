"""E0--E6 runners. Data generation, inference and evaluation have separate inputs.

The default smoke budget is deliberately finite. Full configurations are runnable
research designs, not a promise that the corresponding results already exist.
"""
from __future__ import annotations

from contextlib import contextmanager
from itertools import product, combinations
from math import comb
from pathlib import Path
import json
import os
import signal
import sys
import threading
import time
import traceback
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
from scipy.optimize import brentq
from scipy.special import expit
import yaml
from threadpoolctl import threadpool_limits

from .api import reconstruct, oracle_reconstruct, local_from_estimate
from .candidates import enumerate_candidates
from .data import Graph, Hypergraph, all_pairs, pairs_of, project, sample_uniform, sample_controlled
from .evaluation import aggregate, evaluate, structural_stats
from .external import ExternalUnavailable
from .io import content_hash, dumps, load_graph, load_truth, save_graph, save_truth, save_scores, sha256_file, write_json
from .provenance import environment, register_manifest, source_version, utc_now
from .theory import uniform_stats, heterogeneous_stats, oracle_exact_ceiling_given_higher, exact_distribution_summary


def load_config(path):
    result = yaml.safe_load(Path(path).read_text())
    if not isinstance(result, dict) or result.get("experiment") not in {"e0", "e1", "e2", "e3", "e4", "e5", "e6"}:
        raise ValueError("Configuration must declare experiment e0..e6")
    if int(result.get("repetitions", 1)) < 1:
        raise ValueError("repetitions must be positive")
    return result


@contextmanager
def monitored_budget(seconds):
    """Sample process-tree RSS; POSIX timer bounds Python work, solver has own cap.

    Report the sampling scope; do not call end-RSS a peak or system lifetime RSS
    a per-run allocation. External processes have subprocess timeouts as well.
    """
    process, stop = psutil.Process(), threading.Event()
    state = {"peak_rss_bytes": 0, "memory_scope": "sampled_process_tree_rss_10ms"}
    def sample():
        while not stop.is_set():
            try:
                processes = [process] + process.children(recursive=True)
                state["peak_rss_bytes"] = max(state["peak_rss_bytes"], sum(p.memory_info().rss for p in processes if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError) as exc:
                state["memory_scope"] = "sampled_current_process_rss_10ms_children_unavailable"
                state["memory_sampling_warning"] = type(exc).__name__
                try:
                    state["peak_rss_bytes"] = max(state["peak_rss_bytes"], process.memory_info().rss)
                except (psutil.Error, OSError):
                    state["memory_sampling_warning"] = "rss_unavailable"
            stop.wait(.01)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    old_handler = None
    if hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread():
        old_handler = signal.getsignal(signal.SIGALRM)
        def expired(*_):
            raise TimeoutError(f"Method exceeded predeclared {seconds}s wall budget")
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield state
    finally:
        if old_handler is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        stop.set()
        thread.join(timeout=1)


def specifications(config):
    exp = config["experiment"]
    if config.get("conditions") is not None:
        for specified in config["conditions"]:
            defaults = {"sigma_u": 0., "background_degree": 2., "higher_degree": 1., "pure_dyad": False,
                        "background_kind": config.get("background_kind", "degree"),
                        "blocks": config.get("blocks", 2), "gamma": config.get("gamma", 0.)}
            yield {**defaults, **specified}
        return
    if exp == "e1":
        for n, d2, d3 in product(config["n"], config["delta2"], config["delta3"]):
            yield {"n": n, "delta2": d2, "delta3": d3, "c2": config.get("c2", 1.), "c3": config.get("c3", 1.)}
    elif exp == "e2":
        for n, kind, strength in product(config["n"], config["stress_kind"], config["strength"]):
            yield {"n": n, "stress_kind": kind, "strength": strength,
                   "m2": config.get("m2", n), "m3": config.get("m3", n // 3)}
    elif exp == "e5":
        for dataset in config.get("datasets", []):
            yield {"dataset": dataset}
    else:
        for n, sigma, degree, d3, pure in product(config["n"], config.get("sigma_u", [0.]),
                                                config.get("background_degree", [2.]),
                                                config.get("higher_degree", [1.]),
                                                config.get("pure_dyad", [False])):
            common = {"n": n, "sigma_u": sigma, "background_degree": degree, "higher_degree": d3,
                      "pure_dyad": pure, "background_kind": config.get("background_kind", "degree"),
                      "blocks": config.get("blocks", 2), "gamma": config.get("gamma", 0.)}
            if exp == "e4" and config.get("condition_mode", "noise") == "noise":
                noise_conditions = config.get("noise_conditions")
                if noise_conditions is None:
                    noise_conditions = [{"sensitivity": s, "noise_ratio": g} for s, g in
                                        product(config.get("sensitivity", [1.]), config.get("noise_ratio", [0.]))]
                for point in noise_conditions:
                    yield {**common, **point}
            else:
                yield common


def heterogeneous_parameters(spec, rng):
    n = int(spec["n"])
    pairs = all_pairs(n)
    mean = float(spec["background_degree"]) / n
    if not 0 < mean < 1:
        raise ValueError("background_degree/n must be in (0,1)")
    u = rng.normal(0, float(spec["sigma_u"]), size=n)
    u -= u.mean()
    labels = np.arange(n) % int(spec.get("blocks", 2))
    rng.shuffle(labels)
    kind = spec.get("background_kind", "degree")
    offsets = np.asarray([(u[i] + u[j] if kind in {"degree", "degree_block"} else 0.) +
                          (float(spec.get("gamma", 0.)) * (labels[i] == labels[j]) if kind in {"block", "degree_block"} else 0.)
                          for i, j in pairs])
    alpha = brentq(lambda a: expit(a + offsets).mean() - mean, -100 - abs(offsets).max(), 100 + abs(offsets).max())
    rho = dict(zip(pairs, expit(alpha + offsets)))
    assumed_pi = {3: float(spec["higher_degree"]) / comb(n - 1, 2)}
    return rho, assumed_pi, {"alpha": alpha, "u": u.tolist(), "communities": labels.tolist(),
                              "target_mean_rho": mean, "actual_mean_rho": float(np.mean(list(rho.values())))}


def make_instance(spec, config, seed):
    rng = np.random.default_rng(seed)
    exp, n = config["experiment"], spec.get("n")
    max_order = config.get("max_order", 3)
    metadata = {"generator_seed": int(seed)}
    theory = {}
    if exp == "e1":
        p2, p3 = spec["c2"] * n ** (-1 + spec["delta2"]), spec["c3"] * n ** (-2 + spec["delta3"])
        truth = sample_uniform(n, {2: p2, 3: p3}, rng)
        rho, pi = p2, {3: p3}
        theory = uniform_stats(n, p2, p3)
        metadata.update(generator="S0_independent_Bernoulli", p2=p2, p3=p3)
    elif exp == "e2":
        truth = sample_controlled(n, spec["m2"], spec["m3"], spec["stress_kind"], spec["strength"], rng)
        rho, pi = None, None
        metadata.update(generator="controlled_nonindependent", theory_applicable=False)
    elif exp == "e5":
        data = spec["dataset"]
        graph_path, truth_path = Path(data["graph"]), Path(data["truth"])
        data_root = Path(config.get("project_root", Path(__file__).resolve().parents[2]))
        if not graph_path.is_absolute(): graph_path = data_root / graph_path
        if not truth_path.is_absolute(): truth_path = data_root / truth_path
        truth, graph = load_truth(truth_path), load_graph(graph_path)
        if truth.n != graph.n:
            raise ValueError("Real graph and truth have different node universes")
        if any(len(e) > max_order for e in truth.edges):
            raise ValueError("Real truth contains edges above public L; filter events before projection")
        if project(truth)[0] != graph:
            raise ValueError("Prepared real graph must equal the projection of the retained truth")
        metadata.update(generator="real_event_records", dataset_id=data["id"])
        return truth, graph, None, metadata, {}
    elif config.get("generator") == "uniform_sparse":
        rho = float(spec["background_degree"]) / n
        pi = {3: float(spec["higher_degree"]) / comb(n - 1, 2)}
        generated_pi = {3: 0. if spec["pure_dyad"] else pi[3]}
        truth = sample_uniform(n, {2: rho, **generated_pi}, rng)
        theory = uniform_stats(n, rho, generated_pi[3])
        metadata.update(generator="S0_uniform_sparse_efficiency", generator_pi=generated_pi,
                        background_probability=rho, mean_degree_approx=spec["background_degree"])
    else:
        rho, pi, latent = heterogeneous_parameters(spec, rng)
        # Generate background first, then independently sample higher edges. Paired
        # pure/positive controls with the same seed reuse precisely the same D.
        dyads = {a for a, p in rho.items() if rng.random() < p}
        generated_pi = {3: 0. if spec["pure_dyad"] else pi[3]}
        higher = sample_uniform(n, generated_pi, rng).edges
        truth = Hypergraph(n, dyads | set(higher))
        metadata.update(generator="conditional_independent_heterogeneous", latent=latent,
                        prior_given_to_oracle="positive_control_prior_even_for_pure_dyad", generator_pi=generated_pi)
        if config.get("compute_theory", True):
            theory = heterogeneous_stats(n, rho, generated_pi)
        else:
            metadata["theory_status"] = "not_computed_for_runtime_experiment"
    graph, _ = project(truth)
    oracle = None if rho is None else {"rho": rho, "pi": pi, "higher_edges": {e for e in truth.edges if len(e) >= 3}}
    if exp == "e4" and "sensitivity" in spec:
        s = spec["sensitivity"]
        nonedges = comb(n, 2) - len(graph.edges)
        f = spec["noise_ratio"] * len(graph.edges) / nonedges if nonedges else 0.
        if not 0 <= f < s <= 1:
            raise ValueError("Noise probabilities require 0 <= f < s <= 1")
        metadata["noise"] = {"s": s, "f": f, "true_projection_edges": sorted(graph.edges)}
        graph = Graph(n, [a for a in all_pairs(n) if rng.random() < (s if a in graph.edges else f)])
    return truth, graph, oracle, metadata, theory


def _scalar_rows(record):
    row = {k: v for k, v in record.items() if not isinstance(v, (dict, list, tuple, set, frozenset))}
    for k, item in record.get("metrics", {}).get("per_order", {}).items():
        for field in ["tp", "fp", "fn", "true_count", "f1", "ap", "precision", "recall", "jaccard", "brier", "nll", "exact"]:
            row[f"{field}_{k}"] = item.get(field)
        row[f"false_clique_fpr_{k}"] = item.get("strata", {}).get("false_clique_fpr", {}).get("value")
    row.update(record.get("metrics", {}).get("global", {}))
    return row


def _merge_settings(base, updates):
    result = deepcopy(base)
    for key, value in updates.items():
        result[key] = _merge_settings(result.get(key, {}), value) if isinstance(value, dict) else deepcopy(value)
    return result


def _decisions_for_method(method):
    if method == "oracle_z": return ["oracle_z"]
    if method.startswith("local_"): return ["local_threshold_residual"]
    if method.startswith("estimated_") or method.startswith("oracle_") or method == "public_uniform":
        return ["marginal_0.5", "feasible_map", "joint_map"]
    return ["set"]


def _resource_estimate(graph, method, candidate_count):
    """Conservative declared all-pair model working-set estimate, not a measurement."""
    if "estimated" in method or method.startswith("oracle_") or method == "public_uniform":
        return 128 * 2**20 + comb(graph.n, 2) * 640 + candidate_count * 4096
    return 64 * 2**20 + len(graph.edges) * 512 + candidate_count * 256


def _execute(graph, truth, oracle, method, algorithm, directory, metadata, base, fit_cache=None):
    directory.mkdir(parents=True, exist_ok=True)
    config = {**algorithm, "method": method}
    write_json(directory / "public_method_config.json", config)
    regime = ("oracle_structure" if method == "oracle_z" else "oracle_mean_background" if method.startswith("oracle_uniform") else
              "oracle_background" if "oracle" in method else "estimated" if "estimated" in method else
              "public_fixed" if method == "public_uniform" else "graph_only")
    record = {**base, "method": method, "information_regime": regime, "status": "ok", "error_reason": None}
    start, cpu = time.perf_counter(), time.process_time()
    try:
        with monitored_budget(algorithm.get("time_limit", 120)) as monitor, threadpool_limits(limits=algorithm.get("cpu_threads", 1)):
            rng = np.random.default_rng(base["method_seed"])
            fit_key = (algorithm.get("shared_fit_group"), base["method_seed"])
            if method.startswith("local_estimated_") and fit_cache is not None and fit_key in fit_cache:
                cached = fit_cache[fit_key]
                prediction = local_from_estimate(graph, cached["fit"], config)
                prediction.diagnostics.update(shared_fit_source=cached["source"], shared_fit_wall_seconds=cached["wall_seconds"],
                                              shared_fit_cost_excluded_from_wall_seconds=True)
            elif "oracle" in method:
                if oracle is None:
                    raise ValueError("Oracle not defined for this generator")
                prediction = oracle_reconstruct(graph, oracle, config, rng)
            else:
                prediction = reconstruct(graph, config, rng)
        record.update(wall_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu,
                      requested_cpu_threads=algorithm.get("cpu_threads", 1), **monitor)
        record["information_regime"] = prediction.information_regime
        diagnostics = prediction.diagnostics
        child_rss = diagnostics.get("author_run", {}).get("child_peak_rss_bytes")
        if child_rss is not None:
            record["runner_peak_rss_bytes"] = record["peak_rss_bytes"]
            record["peak_rss_bytes"] = child_rss
            record["memory_scope"] = "external_child_self_reported_process_peak_rss"
            record["external_child_cpu_seconds"] = diagnostics["author_run"].get("child_cpu_seconds")
        if prediction.fit_result is not None:
            fitted = prediction.fit_result
            fit_artifact = {"rho": [[a, p] for a, p in sorted(fitted.rho.items())], "pi": fitted.pi,
                            "fit_diagnostics": fitted.diagnostics, "input_sha256": base.get("input_sha256"),
                            "method_seed": base["method_seed"], "information_regime": "estimated_from_graph_only"}
            fit_artifact["parameter_sha256"] = content_hash({"rho": fit_artifact["rho"], "pi": fitted.pi})
            write_json(directory / "fitted_background.json", fit_artifact)
            diagnostics["fitted_parameter_sha256"] = fit_artifact["parameter_sha256"]
            record["fitted_parameter_sha256"] = fit_artifact["parameter_sha256"]
            if fit_cache is not None and algorithm.get("shared_fit_group") and not method.startswith("local_"):
                fit_cache[(algorithm["shared_fit_group"], base["method_seed"])] = {"fit": fitted, "source": str(directory), "wall_seconds": record["wall_seconds"]}
        record.update(inference_kind=diagnostics.get("inference_kind"), inference_status=diagnostics.get("status"),
                      sampling_quality=diagnostics.get("sampling_quality"))
        fit = diagnostics.get("background_fit", {})
        record["fit_status"] = fit.get("status")
        record["fit_converged"] = fit.get("converged")
        record["quality_status"] = ("nonconverged" if fit and not fit.get("converged", False) else
                                    "sampling_warning" if diagnostics.get("sampling_quality") not in {None, "exact", "not_applicable_exact", "no_engineering_warning", "not_applicable", "no_warning"} else "no_warning")
        for field in ("candidate_enumeration_seconds", "terms_setup_seconds", "inference_seconds", "ess_per_second", "declared_draws_completed"):
            record[field] = diagnostics.get(field)
        if diagnostics.get("truncated") or diagnostics.get("status") == "truncated":
            record["status"] = "truncated"
        if diagnostics.get("status") == "time_limit":
            record["status"] = "timeout"
        write_json(directory / "diagnostics.json", diagnostics)
        if prediction.scores is not None:
            save_scores(directory / "posterior_scores.jsonl", prediction.scores)
        if prediction.candidate_edges is not None:
            write_json(directory / "candidate_universe.json", {"kind": "algorithm_enumerated_support",
                       "edges": prediction.candidate_edges, "input_sha256": base.get("input_sha256"),
                       "note": "Candidate membership is separate from a zero Monte Carlo inclusion estimate."})
        decisions = prediction.decisions or {"set": prediction.edges}
        records = []
        for decision, edges in decisions.items():
            eval_start = time.perf_counter()
            metrics = evaluate(edges, truth, graph, scores=prediction.scores, max_order=config.get("max_order", 3),
                               score_orders=prediction.score_orders, method_candidates=prediction.candidate_edges)
            shared = None
            if metadata.get("noise"):
                if graph.n <= int(config.get("inference", {}).get("noise_full_max_n", 8)):
                    shared = [e for k in range(2, config.get("max_order", 3) + 1) for e in combinations(range(graph.n), k)]
                else:
                    from .inference import noise_candidate_universe
                    common_config = {**config.get("inference", {}), "noise": {k: metadata["noise"][k] for k in ("s", "f")}}
                    common = noise_candidate_universe(graph, config.get("max_order", 3), common_config)
                    shared = list(all_pairs(graph.n)) + list(common["candidates"])
            feasible = evaluate(edges, truth, graph, scores=prediction.scores, max_order=config.get("max_order", 3),
                                universe="feasible", candidate_universe=shared, score_orders=prediction.score_orders,
                                method_candidates=prediction.candidate_edges)
            item = {**record, "decision": decision, "metrics": metrics,
                    "evaluation_seconds": time.perf_counter() - eval_start}
            write_json(directory / f"metrics_{decision}.json", metrics)
            write_json(directory / f"metrics_feasible_{decision}.json", feasible)
            write_json(directory / f"predicted_hyperedges_{decision}.json", {"hyperedges": sorted(edges)})
            records.append(item)
        write_json(directory / "records.json", records)
        return records
    except Exception as exc:
        status = "timeout" if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__ else "unavailable" if isinstance(exc, ExternalUnavailable) else "failed"
        record.update(status=status, error_reason=f"{type(exc).__name__}: {exc}",
                      wall_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu,
                      traceback=traceback.format_exc())
        decisions = _decisions_for_method(method)
        failed = [{**record, "decision": decision} for decision in decisions]
        write_json(directory / "records.json", failed)
        return failed


def run_experiment(config_path, root=None, *, resume=True):
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    config = load_config(config_path)
    exp = config["experiment"]
    if exp == "e0":
        return run_e0(root)
    _check_gates(config, root)
    version = source_version(root)
    cfg_hash = content_hash(config)[:16]
    run_id = f"{exp}/{cfg_hash}/{version['source_sha256'][:12]}"
    directory = root / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", config)
    write_json(directory / "environment.json", environment())
    write_json(directory / "source_version.json", version)
    continuation = _continuation_metadata(config, root)
    write_json(directory / "research_stage.json", continuation)
    started, rows, theory_rows, generation_failures = time.perf_counter(), [], [], []
    algorithm = {"max_order": config.get("max_order", 3), "time_limit": config.get("time_limit", 120),
                 **config.get("algorithm", {}), "project_root": str(root)}
    inference = algorithm.setdefault("inference", {})
    inference.setdefault("time_limit", algorithm["time_limit"])
    conditions = list(specifications(config))
    if exp == "e5" and not conditions:
        raise ValueError("E5 needs actual prepared graph/truth dataset paths; no substitute data are generated")
    for condition_index, spec in enumerate(conditions):
        condition_id = content_hash(spec)[:12]
        print(f"[{exp}] condition {condition_index + 1}/{len(conditions)} {spec}", flush=True)
        for repeat in range(int(config.get("repetitions", 1))):
            # Positive and pure controls deliberately use equal underlying seeds.
            seed_spec = {k: v for k, v in spec.items() if k not in {"pure_dyad", "sensitivity", "noise_ratio"}}
            graph_seed = int(np.random.SeedSequence([int(config.get("seed", 20261202)), int(content_hash(seed_spec)[:8], 16), repeat]).generate_state(1)[0])
            instance_id = f"{condition_id}-{repeat:03d}"
            base_spec = {k: v for k, v in spec.items() if k not in {"sensitivity", "noise_ratio"}}
            base_instance_id = f"{content_hash(base_spec)[:12]}-{repeat:03d}"
            paired_background_id = f"{content_hash(seed_spec)[:12]}-{repeat:03d}"
            case_dir = directory / "instances" / instance_id
            case_dir.mkdir(parents=True, exist_ok=True)
            try:
                gen_start = time.perf_counter()
                truth, graph, oracle, metadata, theoretical = make_instance(spec, {**config, "project_root": str(root)}, graph_seed)
                generation_seconds = time.perf_counter() - gen_start
                save_graph(case_dir / "graph.json", graph, config.get("max_order", 3))
                save_truth(case_dir / "truth.json", truth, metadata)
                if oracle:
                    rho = oracle["rho"]
                    write_json(case_dir / "oracle_parameters.json", {"rho": [[a, p] for a, p in rho.items()] if isinstance(rho, dict) else rho,
                                                                     "pi": oracle["pi"], "information_regime": "oracle_only"})
                stats = structural_stats(truth, graph, config.get("max_order", 3))
                write_json(case_dir / "structural_stats.json", stats)
                write_json(case_dir / "theory.json", theoretical)
                high = {e for e in truth.edges if len(e) >= 3}
                covered = {a for e in high for a in pairs_of(e)}
                hidden2 = len({e for e in truth.edges if len(e) == 2} & covered)
                enumeration_start = time.perf_counter()
                index = enumerate_candidates(graph, config.get("max_order", 3), algorithm.get("inference", {}).get("max_candidates", 100000))
                observed_enumeration_seconds = time.perf_counter() - enumeration_start
                false3 = len({e for e in index.candidates if len(e) == 3} - set(truth.edges)) if not index.truncated else None
                upper = None
                if oracle is not None:
                    r = oracle["rho"]
                    upper = float(np.exp(len(covered) * np.log(max(r, 1-r)))) if not isinstance(r, dict) else oracle_exact_ceiling_given_higher(graph.n, high, r)
                trow = {**spec, "instance_id": instance_id, "base_instance_id": base_instance_id,
                        "paired_background_id": paired_background_id, "hidden2": hidden2, "false3": false3,
                        **{"theory_" + k: v for k, v in theoretical.items() if isinstance(v, (int, float))},
                        "oracle_upper_sample": upper}
                theory_rows.append(trow)
            except Exception as exc:
                failure = {"instance_id": instance_id, "specification": spec, "status": "generation_failed", "error_reason": f"{type(exc).__name__}: {exc}"}
                write_json(case_dir / "generation_failure.json", failure)
                generation_failures.append(failure)
                continue
            fit_cache = {}
            for method_index, method in enumerate(config["methods"]):
                public = _merge_settings(algorithm, config.get("method_settings", {}).get(method, {}))
                shared_group = next((str(i) for i, group in enumerate(config.get("shared_fit_groups", [])) if method in group), None)
                seed_index = method_index if shared_group is None else 10000 + int(shared_group)
                if shared_group is not None:
                    engine_method = public.get("implementation_method", method).removeprefix("local_")
                    fit_settings_hash = content_hash({"engine": engine_method, "fit": public.get("fit", {}),
                        "inference": public.get("inference", {}), "pi_fixed": public.get("pi_fixed"), "prior_degree": public.get("prior_degree", 1.)})
                    public["shared_fit_group"] = shared_group + ":" + fit_settings_hash
                for method_repeat in range(int(config.get("method_repetitions", 1))):
                    method_seed = int(np.random.SeedSequence([graph_seed, seed_index, method_repeat]).generate_state(1)[0])
                    out = case_dir / method / str(method_seed)
                    if resume and (out / "records.json").exists():
                        cached = json.loads((out / "records.json").read_text())
                        current_hash = sha256_file(case_dir / "graph.json")
                        if all(r.get("input_sha256") == current_hash and r.get("source_sha256") == version["source_sha256"] for r in cached):
                            rows.extend(cached)
                            params = out / "fitted_background.json"
                            if shared_group is not None and not method.startswith("local_") and params.exists():
                                obj = json.loads(params.read_text())
                                fit_cache[(public["shared_fit_group"], method_seed)] = {"fit": SimpleNamespace(rho={tuple(a): p for a, p in obj["rho"]},
                                    pi={int(k): p for k, p in obj["pi"].items()}, diagnostics=obj["fit_diagnostics"]),
                                    "source": str(out), "wall_seconds": cached[0]["wall_seconds"]}
                            continue
                    if "noise" in metadata and config.get("noise_parameters_known", False):
                        public["inference"] = {**public.get("inference", {}), "noise": {k: metadata["noise"][k] for k in ("s", "f")}}
                    base = {**spec, "dataset_id": exp, "condition_id": condition_id, "instance_id": instance_id,
                            "graph_seed": graph_seed, "method_seed": method_seed, "config_hash": cfg_hash,
                            "code_commit": version["code_commit"], "source_sha256": version["source_sha256"],
                            "input_sha256": sha256_file(case_dir / "graph.json"), "n": graph.n, "L": config.get("max_order", 3),
                            "num_candidates": len(index.candidates), "max_component": max(map(len, index.components), default=0),
                            "generation_seconds": generation_seconds, "observed_candidate_enumeration_seconds": observed_enumeration_seconds,
                            "base_instance_id": base_instance_id, "paired_background_id": paired_background_id,
                            "research_stage": continuation["research_stage"],
                            "noise_parameter_information": "known" if metadata.get("noise") and config.get("noise_parameters_known") else "not_given"}
                    if exp == "e5":
                        dataset = spec["dataset"]
                        base.update(real_dataset_id=dataset["id"], source_dataset=dataset.get("source_dataset", dataset["id"]),
                                    window_index=dataset.get("window_index"),
                                    correlation_group=dataset.get("correlation_group", dataset.get("statistical_group", dataset["id"])),
                                    statistical_unit="real_window_within_source; method seeds are algorithm randomness")
                    estimated_bytes = _resource_estimate(graph, public.get("implementation_method", method), len(index.candidates))
                    limit = config.get("resource_limits", {}).get("max_method_rss_bytes")
                    if limit is not None and estimated_bytes > int(limit):
                        skipped = [{**base, "method": method, "decision": decision, "information_regime": "estimated" if "estimated" in method else "graph_only",
                                    "status": "skipped", "quality_status": "resource_preflight_skip", "estimated_working_set_bytes": estimated_bytes,
                                    "resource_limit_bytes": int(limit), "error_reason": "Declared working-set estimate exceeds memory budget; no allocation attempted"}
                                   for decision in _decisions_for_method(method)]
                        write_json(out / "records.json", skipped)
                        rows.extend(skipped)
                    else:
                        rows.extend(_execute(graph, truth, oracle, method, public, out, metadata, base, fit_cache=fit_cache))
            # Checkpoint after each independent network.
            pd.DataFrame([_scalar_rows(r) for r in rows]).to_csv(directory / "metrics.csv", index=False)
            write_json(directory / "records.json", rows)
    pd.DataFrame(theory_rows).to_csv(directory / "theory.csv", index=False)
    summary = aggregate(rows, seed=int(config.get("seed", 0)), bootstrap=config.get("bootstrap", 2000),
                        group_by=("condition_id", "method", "information_regime", "decision"))
    execution_groups = {}
    for record in rows:
        key = (record["condition_id"], record["method"], record["information_regime"])
        ident = (record["instance_id"], record["method_seed"])
        execution_groups.setdefault(key, {})[ident] = record
    summary["execution_rates"] = []
    for key, runs in execution_groups.items():
        count = len(runs)
        summary["execution_rates"].append({"condition_id": key[0], "method": key[1], "information_regime": key[2],
            "attempted_runs": count, "completed_runs": sum(r["status"] == "ok" for r in runs.values()),
            "run_success_rate": sum(r["status"] == "ok" for r in runs.values()) / count,
            "quality_accepted_runs": sum(r["status"] == "ok" and r.get("quality_status") == "no_warning" for r in runs.values()),
            "quality_accepted_rate": sum(r["status"] == "ok" and r.get("quality_status") == "no_warning" for r in runs.values()) / count,
            "interpretation": "Completion and inference quality are separate; approximate scores remain labelled."})
    write_json(directory / "summary.json", summary)
    write_json(directory / "generation_failures.json", generation_failures)
    manifest = {"run_id": run_id, "experiment": exp, "status": "completed_with_failures" if generation_failures or any(r["status"] != "ok" for r in rows) else "completed",
                "config_hash": cfg_hash, **{k: version[k] for k in ["code_commit", "source_sha256", "code_dirty"]},
                "relative_path": str(directory.relative_to(root)), "created_at": utc_now(),
                "wall_seconds": time.perf_counter() - started, "planned_networks": len(conditions) * config.get("repetitions", 1),
                "generated_networks": len(theory_rows), "generation_failures": len(generation_failures),
                "method_decision_records": len(rows), "failures": sum(r["status"] != "ok" for r in rows),
                "coverage": "smoke" if config.get("smoke", False) else "configured_scope", "no_unrun_results": True}
    manifest.update(continuation)
    write_json(directory / "run_manifest.json", manifest)
    register_manifest(root, manifest)
    return directory


def _check_gates(config, root):
    gate = root / "reports/e0/run_manifest.json"
    if not gate.exists() or json.loads(gate.read_text()).get("status") != "passed":
        raise RuntimeError("E0 gate not passed; first run: python -m ihr e0")
    if json.loads(gate.read_text()).get("source_sha256") != source_version(root)["source_sha256"]:
        raise RuntimeError("Sources/configuration changed since E0; rerun E0 before research experiments")
    exploratory = _continuation_metadata(config, root)["research_stage"] == "user_authorized_exploratory_continuation"
    if any("estimated" in m for m in config.get("methods", [])) and not exploratory:
        oracle_gate = root / "reports/oracle_gate.json"
        if not oracle_gate.exists() or json.loads(oracle_gate.read_text()).get("status") != "passed_smoke":
            raise RuntimeError("Unknown-background experiments require supported Oracle smoke gate; see oracle-gate command")
        if json.loads(oracle_gate.read_text()).get("source_sha256") != source_version(root)["source_sha256"]:
            raise RuntimeError("Oracle gate belongs to different sources; reassess current Oracle results")


def _continuation_metadata(config, root):
    if not config.get("exploratory_continuation", False):
        return {"research_stage": "initial_protocol", "original_oracle_gate_overridden": False}
    relative = config.get("continuation_authorization", "reports/continuation_authorization.json")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Continuation authorization must be a project-relative evidence file")
    path = root / path
    if not path.exists():
        raise RuntimeError("Exploratory continuation needs the explicit human authorization record")
    authorization = json.loads(path.read_text())
    if authorization.get("authorized_by") != "human_user" or authorization.get("authorized") is not True or not authorization.get("user_instruction"):
        raise RuntimeError("Invalid human authorization record for exploratory continuation")
    return {"research_stage": "user_authorized_exploratory_continuation", "authorization_sha256": sha256_file(path),
            "authorization_evidence": relative, "original_oracle_gate_overridden": False,
            "original_oracle_gate_status": authorization.get("original_gate_status", "not_reassessed")}


def assess_oracle_gate(run_directory, root=None, bootstrap=2000):
    """Predeclared smoke screen, not a definitive scientific acceptance test."""
    root = Path(root or Path(__file__).resolve().parents[2])
    directory = Path(run_directory)
    rows = json.loads((directory / "records.json").read_text())
    selected = [r for r in rows if r.get("decision") == "marginal_0.5" and r.get("status") == "ok" and
                r.get("quality_status", "no_warning") == "no_warning" and
                r.get("method") in {"oracle_uniform", "oracle_heterogeneous"}]
    conditions = sorted({r["condition_id"] for r in selected})
    rng = np.random.default_rng(20261202)
    comparisons, supported = [], 0
    pure_ok, pure_conditions = True, 0
    for condition in conditions:
        subset = [r for r in selected if r["condition_id"] == condition]
        methods = {}
        for method in ["oracle_uniform", "oracle_heterogeneous"]:
            instances = {}
            for record in subset:
                if record["method"] == method:
                    instances.setdefault(record["instance_id"], []).append(record)
            methods[method] = instances
        common = sorted(set(methods["oracle_uniform"]) & set(methods["oracle_heterogeneous"]))
        if not common:
            continue
        first = subset[0]
        row = {"condition_id": condition, "n": first["n"], "sigma_u": first.get("sigma_u"),
               "pure_dyad": first.get("pure_dyad"), "paired_networks": len(common)}
        for metric in ["f1", "ap", "recall", "fp"]:
            differences = []
            for instance in common:
                values = []
                for method in ["oracle_uniform", "oracle_heterogeneous"]:
                    seeds = [r["metrics"]["per_order"]["3"].get(metric) for r in methods[method][instance]]
                    defined = [v for v in seeds if v is not None]
                    values.append(float(np.mean(defined)) if defined else None)
                if all(v is not None for v in values):
                    differences.append(values[1] - values[0])
            if differences:
                values = np.asarray(differences)
                boot = rng.choice(values, (bootstrap, len(values)), replace=True).mean(axis=1)
                row[metric + "_difference"] = {"mean": float(values.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()}
        if first.get("sigma_u", 0) > 0:
            if first.get("pure_dyad"):
                pure_conditions += 1
                pure_ok &= len(common) >= 10 and row.get("fp_difference", {"mean": float("inf")})["mean"] <= 0
            else:
                f1 = row.get("f1_difference", {})
                recall = row.get("recall_difference", {}).get("mean", -1)
                row["supported_condition"] = len(common) >= 10 and f1.get("mean", -1) >= .03 and f1.get("ci95", [-1])[0] > 0 and recall >= -.1
                supported += int(row["supported_condition"])
        comparisons.append(row)
    result = {"status": "passed_smoke" if supported >= 2 and pure_ok and pure_conditions >= 1 else "inconclusive_or_no_go",
              "criteria": "at least 2 heterogeneous positive conditions: mean F1_3 gain >=0.03, paired 95% bootstrap CI lower >0, recall loss <=0.10; pure-dyad FP does not increase",
              "supported_conditions": supported, "pure_dyad_fp_condition": pure_ok, "pure_dyad_conditions": pure_conditions,
              "pure_dyad_control_observed": pure_conditions > 0,
              "comparisons": comparisons, "source_run": str(directory), "created_at": utc_now(),
              "source_sha256": json.loads((directory / "source_version.json").read_text())["source_sha256"],
              "source_config_hash": json.loads((directory / "run_manifest.json").read_text())["config_hash"],
              "quality_excluded_records": sum(r.get("decision") == "marginal_0.5" and r.get("method") in {"oracle_uniform", "oracle_heterogeneous"} for r in rows) - len(selected),
              "interpretation": "finite smoke evidence only; not novelty, asymptotic proof, or full method validation"}
    write_json(root / "reports/oracle_gate.json", result)
    return result


def run_e0(root):
    import subprocess
    root = Path(root)
    out = root / "reports/e0"
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    env["MPLCONFIGDIR"] = str(root / ".cache/matplotlib")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={out / 'junit.xml'}"],
                          cwd=root, env=env, capture_output=True, text=True)
    (out / "pytest.log").write_text(proc.stdout + proc.stderr)
    appendix = {}
    for name, rho, pi in [("uniform", .15, {3: .2}),
                           ("heterogeneous", dict(zip(all_pairs(4), [.05, .13, .45, .25, .31, .77])),
                            dict(zip([(0,1,2),(0,1,3),(0,2,3),(1,2,3)], [.1,.2,.3,.4])))]:
        full = exact_distribution_summary(4, rho, pi)
        appendix[name] = {k: v for k, v in full.items() if not isinstance(v, np.ndarray) and k != "candidates"}
    write_json(out / "appendix_reproduction.json", appendix)
    if proc.returncode == 0:
        monte_carlo = e0_monte_carlo()
        pd.DataFrame(monte_carlo).to_csv(out / "monte_carlo_formulas.csv", index=False)
    else:
        monte_carlo = []
    version = source_version(root)
    mc_ok = not any(r["status"] == "investigate" for r in monte_carlo)
    manifest = {"run_id": "e0/" + version["source_sha256"][:12], "experiment": "e0", "status": "passed" if proc.returncode == 0 and mc_ok else "failed",
                "relative_path": "reports/e0", "created_at": utc_now(), "wall_seconds": time.perf_counter()-start,
                "pytest_exit_code": proc.returncode, "mc_groups": len(monte_carlo),
                "mc_max_abs_standardized_error": max([abs(r["standardized_error"]) for r in monte_carlo if r["standardized_error"] is not None], default=None),
                **{k: version[k] for k in ["code_commit", "source_sha256", "code_dirty"]}}
    write_json(out / "run_manifest.json", manifest)
    register_manifest(root, manifest)
    print(proc.stdout + proc.stderr)
    if proc.returncode or not mc_ok:
        raise RuntimeError("E0 failed: see reports/e0/pytest.log; E1 must not proceed")
    return out


def e0_monte_carlo(repetitions=500):
    """Protocol 7.2: 3 sizes x 6 independent Bernoulli parameter groups.

    This records Monte Carlo uncertainty and rare-event zeros. Small exact tests
    remain the deterministic correctness gate; individual 95% CI misses are not
    mechanically treated as failed mathematics.
    """
    rows = []
    for n, d2, d3 in product([20, 50, 100], [2., 5.], [.5, 1., 3.]):
        p2, p3 = d2 / n, d3 / comb(n - 1, 2)
        theory = uniform_stats(n, p2, p3)
        rng = np.random.default_rng(np.random.SeedSequence([20261202, n, int(d2 * 10), int(d3 * 10)]))
        values = {"hidden2": [], "false3": [], "oracle_risk2": []}
        for _ in range(repetitions):
            truth = sample_uniform(n, {2: p2, 3: p3}, rng)
            graph, _ = project(truth)
            high = {e for e in truth.edges if len(e) == 3}
            covered = {a for e in high for a in pairs_of(e)}
            values["hidden2"].append(len({e for e in truth.edges if len(e) == 2} & covered))
            values["false3"].append(len(enumerate_candidates(graph, 3, None).candidates) - len(high))
            values["oracle_risk2"].append(len(covered) * min(p2, 1 - p2))
        for metric, observed in values.items():
            a = np.asarray(observed, float)
            mean, se = float(a.mean()), float(a.std(ddof=1) / np.sqrt(repetitions))
            z = (mean - theory[metric]) / se if se > 0 else None
            rows.append({"n": n, "p2": p2, "p3": p3, "metric": metric, "repetitions": repetitions,
                         "mean": mean, "theory": theory[metric], "standard_error": se,
                         "ci95_low": mean - 1.95996398454 * se, "ci95_high": mean + 1.95996398454 * se,
                         "standardized_error": z,
                         "status": "rare_event_zero_no_automatic_failure" if not a.any() and theory[metric] > 0 else
                                   "investigate" if z is not None and abs(z) > 6 else "within_predeclared_MC_tolerance"})
        print(f"[e0 MC] n={n} expected dyad degree~{d2}, higher degree={d3}, {repetitions} networks", flush=True)
    return rows
