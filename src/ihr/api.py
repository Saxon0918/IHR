"""Graph-only reconstruction API, with an explicitly separate Oracle interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from numbers import Integral
from pathlib import Path
import time

import numpy as np
from scipy.special import expit, logit

from .baselines import reconstruct_baseline
from .candidates import enumerate_candidates
from .data import all_pairs, pairs_of
from .external import klmdl, young
from .inference import posterior


@dataclass
class Prediction:
    edges: set
    scores: dict | None = None
    decisions: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    information_regime: str = "graph_only"
    score_orders: tuple | None = None
    fit_result: object | None = None
    candidate_edges: tuple | None = None


def _from_posterior(result, regime, extra=None, max_order=3, graph=None):
    scores = {e: p for field in (result.dyad_prob, result.higher_prob) for e, p in field.items() if p != 0.0}
    noise = result.diagnostics.get("noise", {})
    noisy = noise.get("sensitivity", 1.) != 1. or noise.get("false_positive", 0.) != 0.
    dyad_candidates = tuple(result.dyad_prob) if noisy or graph is None else tuple(graph.edges)
    candidates = dyad_candidates + tuple(getattr(result, "candidate_universe", result.higher_prob))
    return Prediction(set(result.marginal_edges), scores,
                      {"marginal_0.5": set(result.marginal_edges), "feasible_map": set(result.feasible_edges),
                       "joint_map": set(result.joint_map_edges)},
                      {**result.diagnostics, **(extra or {}), "log_evidence": result.log_evidence,
                       "score_storage": "sparse; omitted reported posterior estimates are zero", "default_score": 0.0}, regime,
                      tuple(range(2, max_order + 1)), candidate_edges=candidates)


def public_prior(n, max_order, expected_degree=1.0):
    return {k: expected_degree / comb(n - 1, k - 1) for k in range(3, min(n, max_order) + 1)}


def _max_order(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
        raise ValueError("max_order must be an integer >=2")
    return int(value)


def _local(graph, rho, pi, max_order, config):
    index = enumerate_candidates(graph, max_order, config.get("max_candidates", 100000))
    scores = {}
    for e in index.candidates:
        p = pi.get(e, pi.get(len(e), 0.0)) if isinstance(pi, dict) else pi
        if p == 0:
            scores[e] = 0.0
        elif p == 1:
            scores[e] = 1.0
        else:
            rs = [rho[a] if isinstance(rho, dict) else rho for a in pairs_of(e)]
            scores[e] = 1.0 if any(r == 0 for r in rs) else float(expit(logit(p) - sum(np.log(rs))))
    higher = {e for e, p in scores.items() if p >= 0.5}
    covered = {a for e in higher for a in pairs_of(e)}
    # Explicit residual heuristic, not a posterior dyad probability.
    edges = higher | (set(graph.edges) - covered)
    return Prediction(edges, scores, {"local_threshold_residual": edges},
                      {"status": index.status, "candidate_count": len(index.candidates),
                       "truncated": index.truncated, "dyad_rule": "thresholded_higher_residual",
                       "inference_kind": "independent_candidate_score_not_global_posterior"},
                      score_orders=tuple(range(3, max_order + 1)),
                      candidate_edges=tuple(graph.edges) + tuple(index.candidates))


def reconstruct(graph, public_config=None, rng=None):
    """Accepts only G, public settings and algorithm RNG. Never accepts truth."""
    config = dict(public_config or {})
    rng = np.random.default_rng() if rng is None else rng
    requested_method = config.get("method", "estimated_degree")
    method = config.get("implementation_method", requested_method)
    max_order = _max_order(config.get("max_order", 3))
    inference = dict(config.get("inference", {}))
    if method in {"pairwise", "all_cliques", "triangles_residual", "maximal_cliques", "r7_maximal"}:
        edges = reconstruct_baseline(graph, method, max_order)
        return Prediction(set(edges), decisions={"set": set(edges)},
                          diagnostics={"status": "ok", "inference_kind": "deterministic_set",
                                       "capped_maximal": method == "maximal_cliques"})
    if method in {"public_uniform", "local_public"}:
        rho = float(config["rho_fixed"])
        pi = config.get("pi_fixed", public_prior(graph.n, max_order, config.get("prior_degree", 1.0)))
        if method == "local_public":
            return _local(graph, rho, pi, max_order, inference)
        return _from_posterior(posterior(graph, rho, pi, max_order, inference, rng), "public_fixed", max_order=max_order, graph=graph)
    if method.startswith("estimated_") or method.startswith("local_estimated_"):
        from .background import fit_background
        model = method.removeprefix("local_").removeprefix("estimated_")
        fit_config = {**config.get("fit", {}), "inference": inference}
        if "pi_fixed" in config:
            fit_config["pi"] = config["pi_fixed"]
        fit_config.setdefault("prior_expected_degree", config.get("prior_degree", 1.0))
        result = fit_background(graph, model=model, max_order=max_order, config=fit_config, rng=rng)
        if method.startswith("local_"):
            return local_from_estimate(graph, result, config)
        prediction = _from_posterior(result.posterior, "estimated", {"background_fit": result.diagnostics}, max_order=max_order, graph=graph)
        prediction.fit_result = result
        return prediction
    if method == "klmdl":
        root = Path(config.get("project_root", Path(__file__).resolve().parents[2]))
        edges, diagnostics = klmdl(graph, root, seed=int(rng.integers(2**31)), max_order=max_order,
                                   time_limit=inference.get("time_limit", 120),
                                   max_iterations=config.get("external_iterations", 1000))
        return Prediction(edges, decisions={"set": edges}, diagnostics={"status": "ok", **diagnostics})
    if method == "young_2021":
        edges, diagnostics = young(graph, seed=int(rng.integers(2**31)), max_order=max_order,
                                   burn_in=inference.get("burn_in", 500), samples=inference.get("samples", 1000))
        return Prediction(edges, decisions={"set": edges}, diagnostics={"status": "ok", **diagnostics})
    raise ValueError(f"Unknown graph-only method: {method}")


def local_from_estimate(graph, fitted, public_config=None):
    """M4 diagnostic using exactly the same graph-derived rho/pi as global M5."""
    config = dict(public_config or {})
    pred = _local(graph, fitted.rho, fitted.pi, _max_order(config.get("max_order", 3)), config.get("inference", {}))
    pred.diagnostics["background_fit"] = fitted.diagnostics
    pred.diagnostics["shared_graph_derived_fit"] = True
    pred.information_regime = "estimated"
    pred.fit_result = fitted
    return pred


def oracle_reconstruct(graph, oracle_parameters, public_config=None, rng=None):
    """Separate diagnostic adapter: all nonpublic inputs are labelled Oracle."""
    config = dict(public_config or {})
    config["max_order"] = _max_order(config.get("max_order", 3))
    rng = np.random.default_rng() if rng is None else rng
    method = config.get("method", "oracle_heterogeneous")
    if method.endswith("_hard"):
        method = method.removesuffix("_hard")
        config["inference"] = {k: v for k, v in config.get("inference", {}).items() if k != "noise"}
    rho = oracle_parameters["rho"]
    pi = oracle_parameters["pi"]
    regime = "oracle_background"
    if method == "oracle_z":
        noise = config.get("inference", {}).get("noise", {})
        if noise.get("s", noise.get("sensitivity", 1.)) != 1. or noise.get("f", noise.get("false_positive", 0.)) != 0.:
            raise NotImplementedError("oracle_z structure ceiling adapter is defined only for noiseless projection")
        higher = set(oracle_parameters["higher_edges"])
        covered = {a for e in higher for a in pairs_of(e)}
        edges = higher | {a for a in graph.edges if a not in covered or (rho[a] if isinstance(rho, dict) else rho) >= .5}
        scores = {e: 1.0 for e in higher}
        scores.update({a: (rho[a] if isinstance(rho, dict) else rho) if a in covered else 1.0
                       for a in graph.edges})
        return Prediction(edges, scores, {"oracle_z": edges}, {"status": "ok", "true_Z_given": True}, "oracle_structure",
                          tuple(range(2, int(config.get("max_order", 3)) + 1)))
    if method == "oracle_uniform":
        rho = float(np.mean(list(rho.values()))) if isinstance(rho, dict) and rho else float(rho)
        regime = "oracle_mean_background"
    if method == "local_oracle":
        pred = _local(graph, rho, pi, int(config.get("max_order", 3)), config.get("inference", {}))
        pred.information_regime = regime
        return pred
    result = posterior(graph, rho, pi, int(config.get("max_order", 3)), config.get("inference", {}), rng)
    return _from_posterior(result, regime, max_order=int(config.get("max_order", 3)), graph=graph)
