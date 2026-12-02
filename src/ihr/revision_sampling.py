"""Sparse fixed-parameter joint draws for R1 conditioning diagnostics.

This adapter leaves the historical posterior and its marginal estimator alone.
It reuses the native Gibbs transition kernel, retaining only selected sweep
block endpoints. These rows are diagnostic joint states, not new primary
marginal estimates or a completed large-scale Expected-F1 evaluation.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral
import time

import numpy as np
from scipy.special import logsumexp

from .candidates import enumerate_candidates
from .data import Graph, pairs_of, specified_orders, validate_pi, validate_rho
from .inference import (
    InferenceTimeout, _absent_prior_constant, _component_layout, _gibbs_backend,
    _gibbs_sweep_block, _pair_terms, _prob, chain_diagnostics,
)


@dataclass
class FixedJointSamples:
    candidates: tuple
    joint_samples: np.ndarray
    diagnostics: dict


def _integer(config, key, default, minimum=1):
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return int(value)


def _exact_component_draws(edges, terms, pi, draws, rng):
    states = np.arange(1 << len(edges), dtype=np.uint64)
    logweights = np.zeros(len(states))
    pair_masks = {}
    for i, edge in enumerate(edges):
        p = _prob(pi, edge)
        logp = math.log(p) if p else -math.inf
        log1mp = math.log1p(-p) if p < 1 else -math.inf
        logweights += np.where((states & np.uint64(1 << i)) != 0, logp, log1mp)
        for pair in pairs_of(edge):
            pair_masks[pair] = pair_masks.get(pair, 0) | (1 << i)
    for pair, mask in pair_masks.items():
        covered = (states & np.uint64(mask)) != 0
        logweights += np.where(covered, terms[pair][1], terms[pair][0])
    normalization = float(logsumexp(logweights))
    if not math.isfinite(normalization):
        raise ValueError("Observation has zero probability in a candidate component")
    probabilities = np.exp(logweights - normalization)
    selected = rng.choice(len(states), size=draws, p=probabilities)
    masks = states[selected]
    samples = ((masks[:, None] >> np.arange(len(edges), dtype=np.uint64)) & 1).astype(np.int8)
    return samples


def sample_fixed_joint(graph, rho, pi, config=None, rng=None):
    """Draw a bounded set of joint states using only G and fixed parameters.

    Defaults: four chains, burn_in=500, samples=1000 post-burn native draws,
    thin=1, diagnostic_stride=32 sweeps, and max_joint_samples=128. With these
    values 124 endpoint states are retained (31 per chain). A cap below all
    available endpoints takes a deterministic evenly spaced subset. All
    declared Gibbs sweeps still run. Exact components are independently sampled
    and concatenated row by row; their Cartesian product is the joint posterior.

    Config also accepts exact_limit, exact_memory_mb, memory_cap_mb,
    max_candidates, gibbs_backend/backend, gibbs_chunk_sweeps, rng_buffer_mb,
    time_limit, tracked_candidates, and cache_candidates. Noise is unsupported.
    The memory cap uses a conservative estimate of new Python structures and
    numeric workspaces; caller-owned input objects and JIT runtime are excluded.
    """
    started = time.perf_counter()
    if not isinstance(graph, Graph):
        raise TypeError("sample_fixed_joint expects a Graph")
    if rng is None:
        rng = np.random.default_rng()
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    config = dict(config or {})
    allowed = {"chains", "burn_in", "samples", "thin", "diagnostic_stride", "max_joint_samples",
               "memory_cap_mb", "exact_limit", "exact_memory_mb", "max_candidates",
               "gibbs_backend", "backend", "gibbs_chunk_sweeps", "rng_buffer_mb", "time_limit",
               "tracked_candidates", "cache_candidates"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown graph-only joint sampling configuration: {sorted(unknown)}")
    chains = _integer(config, "chains", 4)
    burn = _integer(config, "burn_in", 500, 0)
    draws = _integer(config, "samples", 1000)
    thin = _integer(config, "thin", 1)
    stride = _integer(config, "diagnostic_stride", 32)
    maximum = _integer(config, "max_joint_samples", 128)
    exact_limit = _integer(config, "exact_limit", 18, 0)
    max_candidates = _integer(config, "max_candidates", 100000, 0)
    chunk = _integer(config, "gibbs_chunk_sweeps", 32)
    tracked = _integer(config, "tracked_candidates", 16, 0)
    if maximum > 128 or maximum < chains:
        raise ValueError("max_joint_samples must be between chains and 128")
    if exact_limit > 24:
        raise ValueError("exact_limit must be <=24")
    memory_mb = float(config.get("memory_cap_mb", 64))
    exact_memory_mb = float(config.get("exact_memory_mb", memory_mb))
    buffer_mb = float(config.get("rng_buffer_mb", min(32.0, memory_mb)))
    budget = float(config.get("time_limit", 120))
    if not all(math.isfinite(value) and value > 0 for value in (memory_mb, exact_memory_mb, buffer_mb, budget)):
        raise ValueError("Memory and time budgets must be finite and positive")
    deadline = started + budget
    post_sweeps = draws * thin
    endpoint_count = post_sweeps // stride
    if not endpoint_count:
        raise ValueError("Post-burn budget must include at least one diagnostic stride")
    cap_per_chain = maximum // chains
    if endpoint_count > cap_per_chain:
        endpoints = (np.linspace(0, endpoint_count - 1, cap_per_chain, dtype=np.int64) + 1) * stride
    else:
        endpoints = np.arange(1, endpoint_count + 1, dtype=np.int64) * stride
    per_chain = len(endpoints)
    retained = chains * per_chain
    # Check the all-pair native term structure before allocating it.
    memory_limit = memory_mb * 2 ** 20
    base_bytes = 320 * math.comb(graph.n, 2)
    if base_bytes > memory_limit:
        raise MemoryError("Native all-pair terms exceed declared joint-sampler memory cap")
    if isinstance(rho, Mapping):
        rho = dict(rho)
    if isinstance(pi, Mapping):
        pi = dict(pi)
    validate_rho(graph.n, rho)
    validate_pi(graph.n, pi)
    if specified_orders(pi) != (3,):
        raise ValueError("Fixed joint diagnostic sampler supports only L=3")
    index = enumerate_candidates(graph, 3, max_candidates=max_candidates)
    if index.truncated:
        raise ValueError("Joint diagnostic sampling requires the complete feasible candidate universe")
    candidates = tuple(index.candidates)
    base_bytes += len(candidates) * (retained + 384)
    if base_bytes > memory_limit:
        raise MemoryError("Joint samples and candidate structures exceed declared memory cap")
    terms = _pair_terms(graph, rho, {})
    involved = set(index.pair_to_candidates)
    constant = _absent_prior_constant(graph.n, candidates, pi, 3)
    constant += sum(term[0] for pair, term in terms.items() if pair not in involved)
    if not math.isfinite(constant):
        raise ValueError("Observation has zero probability under supplied parameters")
    samples = np.zeros((retained, len(candidates)), dtype=np.int8)
    component_records = []
    for component in index.components:
        if time.perf_counter() >= deadline:
            raise InferenceTimeout("Joint diagnostic sampling budget expired")
        edges = tuple(candidates[i] for i in component)
        pairs, offsets, pair_ids = _component_layout(edges)
        p = np.asarray([_prob(pi, edge) for edge in edges])
        record = {"candidate_indices": tuple(component), "candidates": len(edges),
                  "chain_draws": [per_chain] * chains, "chain_seeds": [],
                  "completed_sweeps": 0, "diagnostic_stride": stride,
                  "retained_post_burn_sweeps": endpoints.tolist()}
        if np.all(p == 0) or np.all(p == 1):
            present = bool(p[0])
            if not present and any(not math.isfinite(terms[pair][0]) for pair in pairs):
                raise ValueError("Observation has zero probability under null component")
            samples[:, component] = int(present)
            record.update(kind="analytic_all_one" if present else "analytic_null", mixing_guaranteed=True)
        elif len(edges) <= exact_limit and 48 * (1 << len(edges)) <= min(exact_memory_mb * 2 ** 20, memory_limit - base_bytes):
            record.update(kind="exact_independent_component_draws", mixing_guaranteed=True)
            for chain in range(chains):
                seed = int(rng.integers(0, 2 ** 63 - 1))
                record["chain_seeds"].append(seed)
                component_samples = _exact_component_draws(edges, terms, pi, per_chain, np.random.default_rng(seed))
                samples[chain * per_chain:(chain + 1) * per_chain, component] = component_samples
        else:
            l0 = np.asarray([terms[pair][0] for pair in pairs])
            l1 = np.asarray([terms[pair][1] for pair in pairs])
            if np.any((p == 0) | (p == 1)) or not np.isfinite(l0).all() or not np.isfinite(l1).all():
                raise ValueError("Boundary/hard-zero component requires exact sampling; Gibbs support may disconnect")
            requested = config.get("gibbs_backend", config.get("backend", "auto"))
            kernel, backend, fallback = _gibbs_backend(requested)
            eta, weights = np.log(p) - np.log1p(-p), l1 - l0
            base = float(np.log1p(-p).sum() + l0.sum())
            correction0 = np.asarray([math.log(max(terms[a][2], 1 - terms[a][2])) for a in pairs])
            correction1 = np.asarray([math.log(max(terms[a][3], 1 - terms[a][3])) for a in pairs])
            working_bytes = 128 * len(edges) + 128 * len(pairs)
            available = min(buffer_mb * 2 ** 20, memory_limit - base_bytes - working_bytes)
            if available < 16 * len(edges):
                raise MemoryError("Gibbs workspace exceeds declared joint-sampler memory cap")
            actual_chunk = min(chunk, max(1, int(available // (16 * len(edges)))))
            traces = []
            for chain in range(chains):
                seed = int(rng.integers(0, 2 ** 63 - 1))
                record["chain_seeds"].append(seed)
                chain_rng = np.random.default_rng(seed)
                state = (np.zeros(len(edges), dtype=np.int8) if chain == 0 else
                         np.ones(len(edges), dtype=np.int8) if chain == 1 else
                         (chain_rng.random(len(edges)) < (p if chain % 2 == 0 else .5)).astype(np.int8))
                counts = np.zeros(len(pairs), dtype=np.int64)
                for i in np.flatnonzero(state):
                    counts[pair_ids[offsets[i]:offsets[i + 1]]] += 1
                first, capture = 0, 0
                trace = []
                total_sweeps = burn + post_sweeps
                while first < total_sweeps:
                    if time.perf_counter() >= deadline:
                        raise InferenceTimeout("Joint diagnostic sampling budget expired")
                    count = min(actual_chunk, total_sweeps - first)
                    if capture < per_chain:
                        count = min(count, burn + int(endpoints[capture]) - first)
                    orders = np.empty((count, len(edges)), dtype=np.int64)
                    uniforms = np.empty((count, len(edges)))
                    for row in range(count):
                        orders[row] = chain_rng.permutation(len(edges))
                        uniforms[row] = chain_rng.random(len(edges))
                    try:
                        # Retention arguments affect only native summaries, not
                        # transitions. We capture the final state ourselves.
                        kernel(state, counts, offsets, pair_ids, eta, weights, base,
                               correction0, correction1, orders, uniforms, first,
                               total_sweeps, 1, 0)
                    except Exception as exc:
                        if requested != "auto" or backend != "numba" or getattr(kernel, "signatures", ()):
                            raise
                        fallback = f"Numba compilation failed: {type(exc).__name__}: {exc}"
                        kernel, backend = _gibbs_sweep_block, "python"
                        kernel(state, counts, offsets, pair_ids, eta, weights, base,
                               correction0, correction1, orders, uniforms, first,
                               total_sweeps, 1, 0)
                    first += count
                    if capture < per_chain and first == burn + endpoints[capture]:
                        samples[chain * per_chain + capture, component] = state
                        score = base + float(eta @ state) + float(weights @ (counts > 0))
                        trace.append(np.r_[state[:tracked], state.sum(), score])
                        capture += 1
                traces.append(np.asarray(trace))
                record["completed_sweeps"] += first
            record.update(kind="native_kernel_gibbs_endpoints", backend=backend,
                          backend_fallback_reason=fallback, mixing_guaranteed=False,
                          sampling_diagnostics=chain_diagnostics(traces))
        component_records.append(record)
    all_exact = all(record["mixing_guaranteed"] for record in component_records)
    diagnostics = {
        "status": "complete", "purpose": "R1_fixed_reference_conditioning_diagnostics",
        "information_regime": "graph_only_fixed_parameters", "fixed_parameters": True,
        "truth_used": False, "primary_marginal_estimator": False,
        "chains": chains, "burn_in": burn, "samples": draws, "thin": thin,
        "diagnostic_stride": stride, "max_joint_samples": maximum,
        "joint_sample_count": retained, "chain_draws": [per_chain] * chains,
        "chain_ids": np.repeat(np.arange(chains), per_chain).tolist(),
        "retained_post_burn_sweeps": endpoints.tolist(),
        "retention_rule": "stride_sweep_block_endpoints_with_evenly_spaced_cap_subset",
        "candidate_count": len(candidates), "complete_candidate_support": True,
        "components": component_records, "joint_assembly": "independent_components_concatenated_by_row",
        "all_components_exact": all_exact, "mixing_guaranteed": all_exact,
        "memory_cap_mb": memory_mb, "estimated_base_bytes": base_bytes,
        "memory_cap_scope": "estimated_new_structures_and_numeric_workspaces_excludes_caller_inputs_and_JIT_runtime",
        "declared_draws_completed": True, "wall_seconds": time.perf_counter() - started,
    }
    return FixedJointSamples(candidates, samples, diagnostics)
