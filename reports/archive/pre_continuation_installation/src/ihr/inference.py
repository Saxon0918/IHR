"""Posterior inference for independent simple hyperedges and an OR projection.

All exact calculations use log P(observation, Z), including constants.  This
avoids infinity subtraction at rho/pi = 0 or 1.  ``score`` exposes the paper's
constant-free F for interior parameters; ``full_log_score`` exposes the complete
quantity.  Gibbs is deliberately limited to positive-support components.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
import time
from typing import Any

import numpy as np
from scipy.special import expit, logsumexp, ndtri
from scipy.stats import rankdata

from .data import all_pairs, pairs_of, validate_rho, validate_pi
from .candidates import enumerate_candidates


class InferenceTimeout(RuntimeError):
    """The budget expired before any valid posterior samples were available."""


@dataclass
class PosteriorResult:
    higher_prob: dict = field(default_factory=dict)
    dyad_prob: dict = field(default_factory=dict)
    cover_prob: dict = field(default_factory=dict)
    marginal_edges: set = field(default_factory=set)
    feasible_edges: set = field(default_factory=set)
    joint_map_edges: set = field(default_factory=set)
    diagnostics: dict = field(default_factory=dict)
    log_evidence: float | None = None


def _prob(spec, edge, default=0.0):
    value = spec.get(edge, spec.get(len(edge), default)) if isinstance(spec, dict) else spec
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Probability outside [0,1] for {edge}: {value}")
    return value


def _log(p):
    return -math.inf if p == 0 else math.log(p)


def _log1m(p):
    return -math.inf if p == 1 else math.log1p(-p)


def _times(count, value):
    return 0.0 if count == 0 else count * value


def _noise(config):
    noise = config.get("noise")
    if noise is None:
        return 1.0, 0.0
    s = float(noise.get("sensitivity", noise.get("s", 1.0)))
    f = float(noise.get("false_positive", noise.get("f", 0.0)))
    if not 0 <= f < s <= 1:
        raise ValueError("Noise requires 0 <= false_positive < sensitivity <= 1")
    return s, f


def _pair_terms(graph, rho, config):
    s, f = _noise(config)
    result = {}
    if isinstance(rho, dict) and any(a not in rho and 2 not in rho for a in all_pairs(graph.n)):
        raise ValueError("Background probabilities must specify every pair")
    for a in all_pairs(graph.n):
        r = _prob(rho, a)
        observed = a in graph.edges
        q0 = f + (s - f) * r
        q1 = s
        l0 = _log(q0) if observed else _log1m(q0)
        l1 = _log(q1) if observed else _log1m(q1)
        # Conditional dyad posterior when the pair is not high-order covered.
        numerator = r * (s if observed else 1 - s)
        denominator = q0 if observed else 1 - q0
        d0 = numerator / denominator if denominator > 0 else 0.0
        result[a] = (l0, l1, d0, r)
    return result


def _absent_prior_constant(n, candidates, pi, max_order):
    """Prior of every noncandidate being zero, without enumerating the universe."""
    candidate_set = set(candidates)
    total = 0.0
    explicit = {}
    if isinstance(pi, dict):
        for e in pi:
            if isinstance(e, tuple) and 3 <= len(e) <= max_order:
                if tuple(sorted(e)) != e or len(set(e)) != len(e) or min(e) < 0 or max(e) >= n:
                    raise ValueError(f"Invalid explicit prior candidate: {e}")
                explicit[e] = _prob(pi, e)
    for k in range(3, min(max_order, n) + 1):
        generic = float(pi.get(k, 0.0)) if isinstance(pi, dict) else float(pi)
        if not math.isfinite(generic) or not 0 <= generic <= 1:
            raise ValueError("Invalid grouped high-order prior")
        overrides = [e for e in explicit if len(e) == k]
        generic_candidates = sum(len(e) == k and e not in explicit for e in candidates)
        count = math.comb(n, k) - len(overrides) - generic_candidates
        total += _times(count, _log1m(generic))
        for e in overrides:
            if e not in candidate_set:
                total += _log1m(explicit[e])
    return total


def _components(candidates):
    parent = list(range(len(candidates)))
    incidence = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, e in enumerate(candidates):
        for a in pairs_of(e):
            if a in incidence:
                parent[find(i)] = find(incidence[a][0])
                incidence[a].append(i)
            else:
                incidence[a] = [i]
    groups = {}
    for i in range(len(candidates)):
        groups.setdefault(find(i), []).append(i)
    return tuple(tuple(v) for v in groups.values()), incidence


def full_log_score(graph, selected, rho, pi, max_order=3, config=None):
    """Full log P(observation, Z); every other high-order variable is absent."""
    config = dict(config or {})
    selected = set(selected)
    if any(len(e) < 3 or len(e) > max_order for e in selected):
        raise ValueError("selected must contain higher hyperedges of allowed sizes")
    covered = {a for e in selected for a in pairs_of(e)}
    value = _absent_prior_constant(graph.n, tuple(selected), pi, max_order)
    for e in selected:
        value += _log(_prob(pi, e))
    for a, terms in _pair_terms(graph, rho, config).items():
        value += terms[1 if a in covered else 0]
    return float(value)


def score(graph, selected, rho, pi, max_order=3, config=None, include_constant=False):
    """The protocol's F; at prior/background boundaries use the full convention.

    ``include_constant=True`` always returns full_log_score.  Constant-free F
    differences equal full log-score differences whenever all parameters are
    interior. Boundary values do not have a finite constant-free convention.
    """
    config = dict(config or {})
    if include_constant:
        return full_log_score(graph, selected, rho, pi, max_order, config)
    selected = set(selected)
    covered = {a for e in selected for a in pairs_of(e)}
    terms = _pair_terms(graph, rho, config)
    candidate_probs = [_prob(pi, e) for e in selected]
    relevant = [terms[a] for a in covered]
    prior_values = pi.values() if isinstance(pi, dict) else (pi,)
    if any(float(p) in (0, 1) for p in prior_values) or any(t[3] in (0, 1) for t in terms.values()) or any(not math.isfinite(t[0]) or not math.isfinite(t[1]) for t in relevant):
        return full_log_score(graph, selected, rho, pi, max_order, config)
    return float(sum(terms[a][1] - terms[a][0] for a in covered) + sum(math.log(p) - math.log1p(-p) for p in candidate_probs))


def local_delta(graph, selected, edge, rho, pi, operation="add", max_order=3, config=None):
    """Exact increase in F for a legal add/remove, with safe boundary handling."""
    config = dict(config or {})
    selected = set(selected)
    edge = tuple(edge)
    if operation == "remove":
        if edge not in selected:
            raise ValueError("Cannot remove an absent edge")
        other = selected - {edge}
        return -local_delta(graph, other, edge, rho, pi, "add", max_order, config)
    if operation != "add" or edge in selected:
        raise ValueError("Invalid add/remove operation")
    p = _prob(pi, edge)
    covered = {a for e in selected for a in pairs_of(e)}
    terms = _pair_terms(graph, rho, config)
    new = [a for a in pairs_of(edge) if a not in covered]
    if 0 < p < 1 and all(math.isfinite(terms[a][0]) and math.isfinite(terms[a][1]) for a in new):
        return float(math.log(p) - math.log1p(-p) + sum(terms[a][1] - terms[a][0] for a in new))
    a = full_log_score(graph, selected, rho, pi, max_order, config)
    b = full_log_score(graph, selected | {edge}, rho, pi, max_order, config)
    if a == b == -math.inf:
        raise ValueError("Both states have zero joint probability")
    return b - a


def _exact_component(edges, terms, pi):
    m = len(edges)
    states = np.arange(1 << m, dtype=np.uint64)
    weights = np.zeros(len(states), dtype=float)
    pair_masks = {}
    for i, e in enumerate(edges):
        selected = (states & np.uint64(1 << i)) != 0
        p = _prob(pi, e)
        weights += np.where(selected, _log(p), _log1m(p))
        for a in pairs_of(e):
            pair_masks[a] = pair_masks.get(a, 0) | (1 << i)
    for a, mask in pair_masks.items():
        covered = (states & np.uint64(mask)) != 0
        weights += np.where(covered, terms[a][1], terms[a][0])
    norm = float(logsumexp(weights))
    if not math.isfinite(norm):
        raise ValueError("Observation has zero probability under supplied parameters")
    probabilities = np.exp(weights - norm)
    higher = {e: float(probabilities[(states & np.uint64(1 << i)) != 0].sum()) for i, e in enumerate(edges)}
    coverage = {}
    joint_weights = weights.copy()
    for a, mask in pair_masks.items():
        covered = (states & np.uint64(mask)) != 0
        coverage[a] = float(probabilities[covered].sum())
        d0, d1 = terms[a][2:]
        joint_weights += np.where(covered, math.log(max(d1, 1-d1)), math.log(max(d0, 1-d0)))
    map_state = int(states[int(np.argmax(weights))])
    joint_state = int(states[int(np.argmax(joint_weights))])
    high_map = {e for i, e in enumerate(edges) if map_state & (1 << i)}
    joint_map = {e for i, e in enumerate(edges) if joint_state & (1 << i)}
    return higher, coverage, high_map, joint_map, norm, {"kind": "exact", "candidates": m, "states": len(states), "status": "complete"}


def _basic_rhat(x):
    m, n = x.shape
    within = float(np.var(x, axis=1, ddof=1).mean())
    between = float(n * np.var(x.mean(axis=1), ddof=1))
    if within == 0:
        return None if between == 0 else math.inf
    return math.sqrt(((n - 1) / n * within + between / n) / within)


def _ess(x):
    m, n = x.shape
    within = float(np.var(x, axis=1, ddof=1).mean())
    between = float(n * np.var(x.mean(axis=1), ddof=1))
    varplus = (n-1)/n * within + between/n
    if varplus <= 0:
        return None
    centered = x - x.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(centered, n=1 << (2*n-1).bit_length(), axis=1)
    acov = np.fft.irfft(fft * np.conjugate(fft), axis=1)[:, :n] / n
    rho = 1 - (within - acov.mean(axis=0)) / varplus
    accepted, previous = 0.0, math.inf
    for t in range(1, n-1, 2):
        pair = float(rho[t] + rho[t+1])
        if pair < 0:
            break
        pair = min(pair, previous)
        accepted += pair
        previous = pair
    return float(min(m*n, max(1.0, m*n/max(1.0, 1+2*accepted))))


def chain_diagnostics(chains):
    """Rank-normalized folded split R-hat and initial-positive-sequence ESS.

    Equal tails from each chain are used; constant quantities are explicitly
    undefined, rather than assigned a fabricated R-hat=1 or an ESS.
    """
    if len(chains) < 2 or min(map(len, chains), default=0) < 8:
        return {"status": "insufficient_draws", "rhat": None, "ess": None}
    n = min(map(len, chains)) // 2
    split = np.asarray([part for c in chains for part in (np.asarray(c)[-2*n:-n], np.asarray(c)[-n:])], dtype=float)
    if split.ndim == 2:
        split = split[:, :, None]
    entries = []
    for j in range(split.shape[-1]):
        x = split[:, :, j]
        if np.all(x == x.flat[0]):
            entries.append({"rhat": None, "ess": None, "status": "constant"})
            continue
        rank = rankdata(x.ravel()).reshape(x.shape)
        z = ndtri((rank - .375) / (rank.size + .25))
        folded = np.abs(x - np.median(x))
        fr = rankdata(folded.ravel()).reshape(x.shape)
        fz = ndtri((fr - .375) / (fr.size + .25))
        rhats = [_basic_rhat(z), _basic_rhat(fz)]
        valid = [r for r in rhats if r is not None]
        rhat = max(valid) if valid else None
        entries.append({"rhat": rhat if rhat is None or math.isfinite(rhat) else None, "ess": _ess(z), "status": "chains_disagree" if rhat == math.inf else "defined"})
    r = [e["rhat"] for e in entries if e["rhat"] is not None]
    ess = [e["ess"] for e in entries if e["ess"] is not None]
    warnings = []
    if any(e["status"] == "chains_disagree" for e in entries): warnings.append("chains_disagree")
    if r and max(r) > 1.01: warnings.append("rank_split_rhat_above_1.01")
    if ess and min(ess) < 100: warnings.append("effective_sample_size_below_100")
    if not r: warnings.append("rhat_undefined_for_all_tracked_quantities")
    return {"status": "computed", "rhat": max(r) if r else None, "ess": min(ess) if ess else None, "quantities": entries, "warnings": warnings, "convergence_assessment": "engineering_warning" if warnings else "no_engineering_warning", "definition": "rank-normalized folded split R-hat; initial-positive monotone paired autocorrelation ESS", "mixing_guaranteed": False}


def _gibbs_component(edges, terms, pi, config, rng, deadline):
    m = len(edges)
    pairs = tuple(sorted({a for e in edges for a in pairs_of(e)}))
    pair_id = {a: i for i, a in enumerate(pairs)}
    incidence = [np.asarray([pair_id[a] for a in pairs_of(e)], dtype=int) for e in edges]
    p = np.asarray([_prob(pi, e) for e in edges])
    l0 = np.asarray([terms[a][0] for a in pairs]); l1 = np.asarray([terms[a][1] for a in pairs])
    if np.any((p == 0) | (p == 1)) or not np.isfinite(l0).all() or not np.isfinite(l1).all():
        raise ValueError("Boundary/hard-zero components require exact inference; Gibbs support may disconnect")
    eta = np.log(p) - np.log1p(-p)
    weights = l1-l0
    base = float(np.log1p(-p).sum() + l0.sum())
    correction0 = np.asarray([math.log(max(terms[a][2], 1-terms[a][2])) for a in pairs])
    correction1 = np.asarray([math.log(max(terms[a][3], 1-terms[a][3])) for a in pairs])
    sums = np.zeros(m); covered_sums = np.zeros(len(pairs)); total = 0
    best = -math.inf; best_joint = -math.inf; best_state = set(); best_joint_state = set()
    traces = []; chain_draws = []; status = "complete"; state_frequencies = {}
    chains = int(config.get("chains", 4)); burn = int(config.get("burn_in", 500)); draws = int(config.get("samples", 1000)); thin = int(config.get("thin", 1))
    if min(chains, draws, thin) < 1 or burn < 0:
        raise ValueError("Invalid Gibbs budget")
    tracked = min(m, int(config.get("tracked_candidates", 16)))
    for chain in range(chains):
        if time.perf_counter() >= deadline:
            status = "time_limit"; break
        if chain == 0:
            state = np.zeros(m, dtype=np.int8)
        elif chain == 1:
            state = np.ones(m, dtype=np.int8)
        else:
            state = (rng.random(m) < (p if chain % 2 == 0 else .5)).astype(np.int8)
        counts = np.zeros(len(pairs), dtype=np.int64)
        for i in np.flatnonzero(state):
            counts[incidence[i]] += 1
        trace = []
        for sweep in range(burn + draws * thin):
            if time.perf_counter() >= deadline:
                status = "time_limit"; break
            for i in rng.permutation(m):
                ids = incidence[i]
                if state[i]: counts[ids] -= 1
                probability = expit(eta[i] + weights[ids[counts[ids] == 0]].sum())
                state[i] = rng.random() < probability
                if state[i]: counts[ids] += 1
            covered = counts > 0
            current = float(base + eta @ state + weights @ covered)
            joint = float(current + np.where(covered, correction1, correction0).sum())
            if current > best:
                best = current; best_state = {edges[i] for i in np.flatnonzero(state)}
            if joint > best_joint:
                best_joint = joint; best_joint_state = {edges[i] for i in np.flatnonzero(state)}
            if sweep >= burn and (sweep-burn) % thin == 0:
                sums += state; covered_sums += covered; total += 1
                trace.append(np.r_[state[:tracked], state.sum(), current])
                if m <= 16:
                    mask = sum(1 << int(i) for i in np.flatnonzero(state))
                    state_frequencies[mask] = state_frequencies.get(mask, 0) + 1
        traces.append(np.asarray(trace)); chain_draws.append(len(trace))
        if status == "time_limit": break
    if total == 0:
        raise InferenceTimeout("Gibbs budget expired before a retained draw")
    diagnostics = {"kind": "gibbs", "candidates": m, "status": status, "retained_draws": total, "chain_draws": chain_draws, "burn_in": burn, "thin": thin, "map_status": "best_visited_approximation", "sampling_diagnostics": chain_diagnostics(traces), "mixing_guaranteed": False}
    diagnostics["small_component_state_probabilities"] = {str(mask): count/total for mask,count in state_frequencies.items()} if m <= 16 else None
    return dict(zip(edges, sums/total)), dict(zip(pairs, covered_sums/total)), best_state, best_joint_state, None, diagnostics


def posterior(graph, rho, pi, max_order=3, config=None, rng=None):
    config = dict(config or {})
    if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 2:
        raise ValueError("max_order must be an integer >=2")
    validate_rho(graph.n, rho); validate_pi(graph.n, pi)
    rng = np.random.default_rng() if rng is None else rng
    started = time.perf_counter()
    budget = float(config.get("time_limit", 120.0))
    if budget <= 0: raise InferenceTimeout("Nonpositive inference budget")
    deadline = started + budget
    s, f = _noise(config)
    noisy = (s, f) != (1.0, 0.0)
    truncated = False
    if noisy:
        if graph.n > int(config.get("noise_max_n", 8)):
            raise NotImplementedError("Noisy inference currently supports small graphs only (default n<=8); no silent clique truncation")
        candidates = tuple(e for k in range(3, min(max_order, graph.n)+1) for e in combinations(range(graph.n), k))
        if len(candidates) > int(config.get("max_candidates", 100000)):
            raise ValueError("Full noisy candidate universe exceeds declared candidate budget")
        components, _ = _components(candidates)
    else:
        index = enumerate_candidates(graph, max_order=max_order, max_candidates=int(config.get("max_candidates", 100000)))
        candidates = tuple(index.candidates); components = tuple(index.components); truncated = index.truncated
    terms = _pair_terms(graph, rho, config)
    involved = {a for e in candidates for a in pairs_of(e)}
    constant = _absent_prior_constant(graph.n, candidates, pi, max_order)
    constant += sum(t[0] for a, t in terms.items() if a not in involved)
    if not math.isfinite(constant):
        raise ValueError("Observation has zero probability under supplied parameters/candidate restriction")
    result = PosteriorResult(cover_prob={a: 0.0 for a in terms})
    high_map = set(); joint_map = set(); norms = []; infos = []
    exact_count = 0
    exact_limit = int(config.get("exact_limit", 18))
    if not 0 <= exact_limit <= 24:
        raise ValueError("exact_limit must be between 0 and 24; enumeration is exponential")
    for component in components:
        if time.perf_counter() >= deadline:
            raise InferenceTimeout("Inference budget expired before all components were processed")
        edges = tuple(candidates[i] for i in component)
        memory_estimate = 48 * (1 << len(edges)) if len(edges) <= 24 else math.inf
        if len(edges) <= exact_limit and memory_estimate <= float(config.get("exact_memory_mb",256))*2**20:
            out = _exact_component(edges, terms, pi); exact_count += len(edges)
        else:
            out = _gibbs_component(edges, terms, pi, config, rng, deadline)
        hp, cp, hm, jm, norm, diagnostics = out
        result.higher_prob.update({e:float(np.clip(p,0.,1.)) for e,p in hp.items()}); result.cover_prob.update(cp)
        high_map.update(hm); joint_map.update(jm); norms.append(norm); infos.append(diagnostics)
    for a, (_, _, d0, d1) in terms.items():
        cover = min(1.0, max(0.0, result.cover_prob[a]))
        result.cover_prob[a] = cover
        result.dyad_prob[a] = float((1-cover)*d0 + cover*d1)
    def complete(higher):
        covered = {a for e in higher for a in pairs_of(e)}
        return set(higher) | {a for a, t in terms.items() if t[3 if a in covered else 2] >= .5}
    result.marginal_edges = {e for e, p in {**result.dyad_prob, **result.higher_prob}.items() if p >= .5}
    result.feasible_edges = complete(high_map)
    result.joint_map_edges = complete(joint_map)
    restricted_log_mass = float(constant + sum(norms)) if all(x is not None for x in norms) else None
    # With omitted feasible candidates, this is P(G, omitted Z=0), not P(G).
    # Do not expose that lower joint mass as the complete-model log evidence.
    result.log_evidence = restricted_log_mass if not truncated else None
    sampling = [d["sampling_diagnostics"] for d in infos if d["kind"] == "gibbs"]
    result.diagnostics = {"status": "time_limit" if any(d["status"] == "time_limit" for d in infos) else ("truncated" if truncated else "complete"), "inference_kind": "exact" if exact_count == len(candidates) else "component_exact_gibbs", "candidate_count": len(candidates), "candidate_truncated": truncated, "candidate_universe": "full_higher_universe" if noisy else "all_observed_cliques", "components": infos, "max_component": max(map(len, components), default=0), "exact_candidate_fraction": exact_count/len(candidates) if candidates else 1.0, "wall_seconds": time.perf_counter()-started, "fixed_parameters": True, "noise": {"sensitivity": s, "false_positive": f}, "noise_support": "small_graph_full_candidates" if noisy else "hard_noiseless_projection", "evidence_scope": "candidate_restricted_model" if truncated else "complete_model", "decision_objectives": {"marginal_edges": "unconstrained_Hamming_Bayes_at_0.5", "feasible_edges": "marginalized_higher_MAP_then_conditional_dyad_modes", "joint_map_edges": "joint_D_Z_MAP"}, "map_status": "exact" if not sampling else "best_visited_approximation", "mixing_guaranteed": not bool(sampling)}
    warnings=[]
    for diagnostic in sampling:
        warnings.extend(diagnostic.get("warnings",[]))
        if diagnostic["status"]=="insufficient_draws": warnings.append("insufficient_draws_for_multichain_diagnostics")
    if truncated: warnings.append("omitted_feasible_candidates_forced_absent")
    if any(d["status"]=="time_limit" for d in infos): warnings.append("incomplete_sampling_budget")
    result.diagnostics.update({"posterior_exact_for_complete_model":not sampling and not truncated,"posterior_condition":"omitted feasible candidates fixed to zero" if truncated else "complete candidate support","restricted_log_joint_mass_G_and_omitted_zero":restricted_log_mass if truncated else None,"sampling_quality":"not_applicable_exact" if not sampling else ("engineering_warning" if warnings else "no_engineering_warning"),"quality_warnings":sorted(set(warnings)),"mixing_guaranteed":False,"finite_time_mixing_guaranteed":False})
    return result


def milp_map(graph, rho, pi, max_order=3, joint=False, time_limit=120.0):
    """HiGHS MAP verification, with exact hard constraints at rho/pi boundaries."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    index = enumerate_candidates(graph, max_order=max_order)
    if index.truncated: raise ValueError("MILP requires the complete candidate universe")
    edges = tuple(index.candidates)
    if not edges:
        value = full_log_score(graph, set(), rho, pi, max_order)
        if not math.isfinite(value): raise ValueError("Zero probability observation")
        return {"higher_edges": set(), "objective": score(graph, set(), rho, pi, max_order), "full_log_score": value, "status": "optimal", "optimality_gap": 0.0, "joint": joint}
    pairs = tuple(sorted({a for e in edges for a in pairs_of(e)})); pair_id = {a:i for i,a in enumerate(pairs)}
    m, pcount = len(edges), len(pairs)
    objective = np.zeros(m+pcount); lower = np.zeros(m+pcount); upper = np.ones(m+pcount)
    for i,e in enumerate(edges):
        p = _prob(pi,e)
        if p == 0: upper[i] = 0
        elif p == 1: lower[i] = 1
        else: objective[i] = -(math.log(p)-math.log1p(-p))
    for a,j in pair_id.items():
        r = _prob(rho,a)
        if r == 0: lower[m+j] = 1
        else:
            weight = -math.log(r)
            if joint: weight += math.log(max(r,1-r))
            objective[m+j] = -weight
    rows=[]; cols=[]; vals=[]; row=0
    for a,j in pair_id.items():
        rows.append(row); cols.append(m+j); vals.append(1)
        for i in index.pair_to_candidates[a]: rows.append(row); cols.append(i); vals.append(-1)
        row+=1
    for i,e in enumerate(edges):
        for a in pairs_of(e):
            rows.extend((row,row)); cols.extend((i,m+pair_id[a])); vals.extend((1,-1)); row+=1
    matrix = coo_matrix((vals,(rows,cols)),shape=(row,m+pcount)).tocsr()
    fitted = milp(objective,integrality=np.ones(m+pcount),bounds=Bounds(lower,upper),constraints=LinearConstraint(matrix,-np.inf,np.zeros(row)),options={"time_limit":float(time_limit)})
    if fitted.x is None:
        return {"higher_edges": set(), "objective": None, "status": "infeasible" if fitted.status==2 else "failed", "solver_status":int(fitted.status), "message": fitted.message, "optimality_gap": None, "joint":joint}
    selected={e for i,e in enumerate(edges) if fitted.x[i]>.5}
    full=full_log_score(graph,selected,rho,pi,max_order)
    if not math.isfinite(full): raise ValueError("MILP state has zero probability under supplied model")
    value=score(graph,selected,rho,pi,max_order)
    if joint:
        covered={a for e in selected for a in pairs_of(e)}
        correction=sum(math.log(max(_prob(rho,a),1-_prob(rho,a))) for a in covered)
        value += correction; full += correction
    return {"higher_edges":selected,"objective":value,"full_log_score":full,"status":"optimal" if fitted.status==0 else "approx_map","solver_status":int(fitted.status),"message":fitted.message,"optimality_gap":float(fitted.mip_gap) if getattr(fitted,"mip_gap",None) is not None else None,"joint":joint}
