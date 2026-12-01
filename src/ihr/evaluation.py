"""Strict hyperedge-set, sparse probability, and network-level evaluation.

The full universe is counted combinatorially, including unscored positives at
the declared default score. Probability ties are grouped for non-interpolated
AP. Calibration uses equal *mass* bins with proportional splitting of ties;
risk-coverage retains whole confidence ties. No candidate is a statistical
replicate in the network-level summaries.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import math
from typing import Iterable, Mapping

import numpy as np

Edge = tuple[int, ...]


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _fraction(numerator, denominator):
    return {"numerator": int(numerator), "denominator": int(denominator),
            "value": _ratio(numerator, denominator)}


def _edges(value, n=None, max_order=None):
    raw = value.edges if hasattr(value, "edges") else value
    result = set()
    for edge in raw:
        e = tuple(sorted(edge))
        if len(e) < 2 or len(set(e)) != len(e):
            raise ValueError("Hyperedges require at least two distinct nodes")
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in e):
            raise ValueError("Node identifiers must be integers")
        if n is not None and any(v < 0 or v >= n for v in e):
            raise ValueError("Hyperedge node is outside the graph node set")
        if max_order is not None and len(e) > max_order:
            raise ValueError("Hyperedge size exceeds the public maximum order")
        result.add(tuple(int(v) for v in e))
    return result


def _pairset(edges):
    return {a for e in edges for a in combinations(e, 2)}


def _cliques(n, graph_edges, max_order, limit=1_000_000):
    """Enumerate the *shared original-graph* feasible universe, never per method."""
    adjacency = [set() for _ in range(n)]
    for i, j in graph_edges:
        adjacency[i].add(j)
        adjacency[j].add(i)
    found = []

    def extend(prefix, available):
        for position, v in enumerate(available):
            edge = prefix + (v,)
            if len(edge) >= 2:
                found.append(edge)
                if len(found) > limit:
                    raise ValueError("Complete evaluation clique universe exceeds limit; "
                                     "supply a declared shared universe or raise limit")
            if len(edge) < max_order:
                extend(edge, [u for u in available[position + 1:] if u in adjacency[v]])

    # Start from actual adjacency lists: a sparse graph with a very large node
    # universe must not perform an O(n^2) scan of nonexistent pair candidates.
    for v in range(n):
        extend((v,), sorted(u for u in adjacency[v] if u > v))
    return frozenset(found)


@lru_cache(maxsize=2)
def _structure(n, truth_tuple, graph_tuple, max_order):
    truth = frozenset(truth_tuple)
    pair_counts = defaultdict(int)
    high_counts = defaultdict(int)
    for e in truth:
        for a in combinations(e, 2):
            pair_counts[a] += 1
            if len(e) >= 3:
                high_counts[a] += 1
    hidden = {e for e in truth if all(pair_counts[a] > 1 for a in combinations(e, 2))}
    nested = set()
    for f in truth:
        for k in range(2, len(f)):
            nested.update(e for e in combinations(f, k) if e in truth)
    feasible = _cliques(n, graph_tuple, max_order)
    false = feasible - truth
    dyads = {e for e in truth if len(e) == 2}
    false3 = {e for e in false if len(e) == 3}
    pure = {e for e in false3 if all(a in dyads and high_counts[a] == 0
                                   for a in combinations(e, 2))}
    induced = {e for e in false3 if all(high_counts[a] > 0 for a in combinations(e, 2))}
    # Enumerate triples of actual larger hyperedges once; scanning every truth
    # edge for every false triangle costs O(false_triangles * true_edges).
    larger_contained_triples = {e for f in truth if len(f) > 3 for e in combinations(f, 3)}
    contained = induced & larger_contained_triples
    return {"truth": truth, "pair_counts": dict(pair_counts), "high_counts": dict(high_counts),
            "hidden": frozenset(hidden), "nested": frozenset(nested), "feasible": feasible,
            "false": false, "pure_dyad": frozenset(pure), "higher_induced": frozenset(induced),
            "single_higher_containment": frozenset(contained),
            "joint_higher_cover": frozenset(induced - contained),
            "mixed_false3": frozenset(false3 - pure - induced)}


def structural_stats(truth, graph, max_order=3):
    """Truth-only diagnostics. These must never be forwarded to inference."""
    actual = _edges(truth, graph.n, max_order)
    observed = _edges(graph, graph.n, 2)
    context = _structure(graph.n, tuple(sorted(actual)), tuple(sorted(observed)), max_order)
    high_counts = context["high_counts"]
    degrees = np.zeros(graph.n, dtype=float)
    for i, j in observed:
        degrees[i] += 1
        degrees[j] += 1
    per_order = {}
    for k in range(2, max_order + 1):
        ek = {e for e in actual if len(e) == k}
        ck = {e for e in context["feasible"] if len(e) == k}
        private = [sum(context["pair_counts"][a] == 1 for a in combinations(e, 2)) /
                   math.comb(k, 2) for e in ek]
        per_order[str(k)] = {
            "true_count": len(ek), "candidate_count": len(ck),
            "hidden": _fraction(len(ek & context["hidden"]), len(ek)),
            "nested": _fraction(len(ek & context["nested"]), len(ek)),
            "false_candidate": _fraction(len(ck - actual), len(ck)),
            "mean_private_pair_fraction": float(np.mean(private)) if private else None,
            "private_pairs_include_dyads": True,
        }
    return {"n": graph.n, "projection_edges": len(observed),
            "projection_density": _ratio(len(observed), math.comb(graph.n, 2)),
            "isolated_nodes": int(np.sum(degrees == 0)),
            "degree_cv": float(np.std(degrees) / np.mean(degrees)) if degrees.size and np.mean(degrees) else None,
            "pair_overlap_fraction": _fraction(sum(v >= 2 for v in high_counts.values()), len(high_counts)),
            "per_order": per_order,
            "false_triangle_types": {name: len(context[name]) for name in
                                     ("pure_dyad", "higher_induced", "single_higher_containment",
                                      "joint_higher_cover", "mixed_false3")},
            "evaluation_candidate_universe": "all_original_graph_cliques"}


def _groups(labels, scores, weights=None, implicit_negatives=0, default_score=0.0):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    weights = np.ones(len(labels), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or weights.shape != labels.shape:
        raise ValueError("labels, scores, weights must be equally sized one-dimensional arrays")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be nonnegative and finite")
    if implicit_negatives < 0 or not math.isfinite(implicit_negatives):
        raise ValueError("implicit_negatives must be finite and nonnegative")
    if not math.isfinite(default_score) or not 0 <= default_score <= 1:
        raise ValueError("default_score must be in [0, 1]")
    grouped = defaultdict(lambda: [0.0, 0.0])
    for y, p, w in zip(labels, scores, weights):
        grouped[float(p)][0 if y else 1] += float(w)
    if implicit_negatives:
        grouped[float(default_score)][1] += float(implicit_negatives)
    return {p: tuple(mass) for p, mass in grouped.items() if sum(mass) > 0}


def _calibration_groups(groups, bins=10):
    if bins < 1:
        raise ValueError("bins must be positive")
    total = sum(sum(m) for m in groups.values())
    if total == 0:
        return {"bins": [], "ece": None, "binning": "equal_mass", "tie_policy": "proportional_split"}
    # Integer counts are split into integer bin sizes. With inverse-probability
    # weights, bins represent equal total weight instead of raw row count.
    if float(total).is_integer():
        count = min(bins, int(total))
        edges = np.floor(np.linspace(0, total, count + 1))
    else:
        count = bins
        edges = np.linspace(0, total, count + 1)
    records = [{"count": float(edges[i + 1] - edges[i]), "positive_count": 0.0,
                "probability_sum": 0.0, "lower_probability": None, "upper_probability": None}
               for i in range(count)]
    cursor = 0.0
    index = 0
    for p, (positive, negative) in sorted(groups.items()):
        mass = positive + negative
        remaining = mass
        while remaining > 1e-9 and index < count:
            take = min(remaining, float(edges[index + 1] - cursor))
            if take <= 1e-10:
                index += 1
                continue
            row = records[index]
            row["positive_count"] += take * positive / mass
            row["probability_sum"] += take * p
            row["lower_probability"] = p if row["lower_probability"] is None else row["lower_probability"]
            row["upper_probability"] = p
            remaining -= take
            cursor += take
            if cursor >= edges[index + 1] - 1e-9:
                index += 1
    for row in records:
        row["mean_probability"] = row.pop("probability_sum") / row["count"]
        row["observed_frequency"] = row["positive_count"] / row["count"]
        if row["count"].is_integer():
            row["count"] = int(row["count"])
    ece = sum(row["count"] * abs(row["mean_probability"] - row["observed_frequency"])
              for row in records) / total
    return {"bins": records, "ece": float(ece), "binning": "equal_mass",
            "tie_policy": "proportional_split", "mass": float(total)}


def calibration(labels, scores, bins=10, weights=None, implicit_negatives=0, default_score=0.0):
    """Equal-mass reliability bins, including implicit negatives without allocation."""
    return _calibration_groups(_groups(labels, scores, weights, implicit_negatives, default_score), bins)


def _risk_groups(groups, max_points=101):
    total = sum(sum(m) for m in groups.values())
    positives = sum(m[0] for m in groups.values())
    confidence = defaultdict(lambda: [0.0, 0.0])
    for p, (positive, negative) in groups.items():
        confidence[max(p, 1 - p)][0] += positive + negative
        confidence[max(p, 1 - p)][1] += negative if p >= 0.5 else positive
    curve = []
    retained = errors = 0.0
    for conf, (mass, wrong) in sorted(confidence.items(), reverse=True):
        retained += mass
        errors += wrong
        curve.append({"coverage": _ratio(retained, total), "risk": _ratio(errors, retained),
                      "retained_count": retained, "error_count": errors, "minimum_confidence": conf})
    positive_curve = []
    tp = kept = 0.0
    for p, (positive, negative) in sorted(groups.items(), reverse=True):
        if p < 0.5:
            break
        tp += positive
        kept += positive + negative
        positive_curve.append({"threshold": p, "precision": _ratio(tp, kept),
                               "retained_true_recall": _ratio(tp, positives),
                               "true_positive_count": tp, "predicted_positive_count": kept})
    def compact(rows):
        if len(rows) <= max_points:
            return rows
        return [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, max_points).astype(int))]
    return {"curve": compact(curve), "positive_prediction_curve": compact(positive_curve),
            "confidence_tie_policy": "retain_whole_ties", "decision_threshold": 0.5,
            "curve_points_are_observed_boundaries": True, "total_mass": total}


def risk_coverage(labels, scores, weights=None, implicit_negatives=0, default_score=0.0, max_points=101):
    return _risk_groups(_groups(labels, scores, weights, implicit_negatives, default_score), max_points)


def probability_metrics(labels, scores, weights=None, implicit_negatives=0, default_score=0.0,
                        epsilon=1e-12, bins=10):
    """Non-interpolated weighted AP, Brier, and clipped NLL, with exact ties.

    `weights` may be inverse inclusion probabilities for an explicitly sampled
    universe. That produces a weighted *sample estimate*, not exact full AP.
    """
    if not 0 < epsilon < 0.5:
        raise ValueError("NLL epsilon must be between 0 and 0.5")
    grouped = _groups(labels, scores, weights, implicit_negatives, default_score)
    positive = sum(m[0] for m in grouped.values())
    negative = sum(m[1] for m in grouped.values())
    total = positive + negative
    cumulative_pos = cumulative_total = ap = 0.0
    pos_bs = neg_bs = pos_nll = neg_nll = 0.0
    reverse_errors = 0.0
    for p, (pos, neg) in sorted(grouped.items(), reverse=True):
        cumulative_pos += pos
        cumulative_total += pos + neg
        if positive:
            ap += pos / positive * cumulative_pos / cumulative_total
        pos_bs += pos * (1 - p) ** 2
        neg_bs += neg * p ** 2
        clipped = min(1 - epsilon, max(epsilon, p))
        pos_nll -= pos * math.log(clipped)
        neg_nll -= neg * math.log1p(-clipped)
        reverse_errors += pos if p == 0 else (neg if p == 1 else 0)
    return {"ap": float(ap) if positive else None, "brier": _ratio(pos_bs + neg_bs, total),
            "nll": _ratio(pos_nll + neg_nll, total),
            "positive_brier": _ratio(pos_bs, positive), "negative_brier": _ratio(neg_bs, negative),
            "positive_nll": _ratio(pos_nll, positive), "negative_nll": _ratio(neg_nll, negative),
            "zero_one_reverse_errors": reverse_errors, "nll_is_theoretically_infinite": reverse_errors > 0,
            "nll_epsilon": epsilon, "universe_mass": total, "positive_mass": positive,
            "prevalence": _ratio(positive, total),
            "ap_kind": "weighted_sample_ap" if weights is not None else "noninterpolated_tie_grouped_ap",
            "calibration": _calibration_groups(grouped, bins), "risk_coverage": _risk_groups(grouped)}


def _set_metrics(predicted, actual):
    tp, fp, fn = len(predicted & actual), len(predicted - actual), len(actual - predicted)
    return {"tp": tp, "fp": fp, "fn": fn, "true_count": len(actual),
            "predicted_count": len(predicted), "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "jaccard": _ratio(tp, tp + fp + fn), "exact": int(predicted == actual),
            "symmetric_difference": fp + fn, "normalized_risk": _ratio(fp + fn, len(actual)),
            "both_empty": not predicted and not actual}


def evaluate(predicted, truth, graph, scores=None, max_order=3, universe="full", *,
             candidate_universe=None, default_score=0.0, epsilon=1e-12, score_orders=None,
             method_candidates=None):
    """Evaluate complete sets; score universes do not change set-level FN.

    `candidate_universe`, when supplied, must be the same predeclared universe
    for all methods (e.g. noisy candidates). Otherwise `feasible` means every
    original-graph clique, independent of method-specific filtering.

    `score_orders` declares which orders a method actually scores. If omitted,
    it is inferred from keys in `scores`. An empty sparse dictionary therefore
    declares no scored orders unless this argument is explicit. In particular,
    high-order-only local scores do not become fictitious zero dyad scores.
    Full posterior adapters should explicitly declare all supported orders,
    including when an empty graph has no feasible higher-order candidates.

    `method_candidates` is separate from the comparison score universe. When
    supplied, candidate recall measures this enumerated support, including
    candidates whose estimated probability is zero and was sparsely omitted.
    Scored-positive coverage is reported separately; zero probability does not
    mean a candidate was never enumerated. Without this argument the historical
    score-key/shared-universe candidate-recall behavior is retained and labelled.
    """
    if universe not in {"full", "feasible"}:
        raise ValueError("universe must be full or feasible")
    actual = _edges(truth, graph.n, max_order)
    prediction = _edges(predicted, graph.n, max_order)
    observed = _edges(graph, graph.n, 2)
    context = _structure(graph.n, tuple(sorted(actual)), tuple(sorted(observed)), max_order)
    score_map = None
    if scores is not None:
        score_map = {}
        for edge, value in scores.items():
            e = next(iter(_edges([edge], graph.n, max_order)))
            p = float(value)
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Posterior scores must be finite probabilities in [0, 1]")
            if e in score_map:
                raise ValueError("Duplicate canonical score key")
            score_map[e] = p
    if score_orders is None:
        available_orders = {len(e) for e in score_map} if score_map is not None else set()
        availability_source = "inferred_from_score_keys"
    else:
        available_orders = set(score_orders)
        if any(isinstance(k, bool) or not isinstance(k, (int, np.integer))
               or not 2 <= k <= max_order for k in available_orders):
            raise ValueError("score_orders must contain supported integer hyperedge sizes")
        if score_map is None and available_orders:
            raise ValueError("Explicit score_orders require a score dictionary, possibly empty")
        availability_source = "explicit_score_orders"
    shared = _edges(candidate_universe, graph.n, max_order) if candidate_universe is not None else context["feasible"]
    enumerated = _edges(method_candidates, graph.n, max_order) if method_candidates is not None else None
    per_order = {}
    for k in range(2, max_order + 1):
        ek = {e for e in actual if len(e) == k}
        pk = {e for e in prediction if len(e) == k}
        row = _set_metrics(pk, ek)
        ck = {e for e in shared if len(e) == k}
        full = universe == "full"
        positive_in_universe = ek if full else ek & ck
        size = math.comb(graph.n, k) if full else len(ck)
        row.update({"universe": universe, "universe_size": size,
                    "candidate_recall": _fraction(len(ek & ck), len(ek)),
                    "candidate_recall_source": "shared_universe_legacy",
                    "default_unscored_probability": default_score,
                    "scores_available": k in available_orders,
                    "scored_positive_coverage": None})
        row["strata"] = {}
        for name in ("hidden", "nested"):
            subset = {e for e in context[name] if len(e) == k}
            row["strata"][name + "_recall"] = _fraction(len(pk & subset), len(subset))
        nonhidden = ek - context["hidden"]
        row["strata"]["nonhidden_recall"] = _fraction(len(pk & nonhidden), len(nonhidden))
        false = {e for e in context["false"] if len(e) == k}
        row["strata"]["false_clique_fpr"] = _fraction(len(pk & false), len(false))
        if k == 3:
            for name in ("pure_dyad", "higher_induced", "single_higher_containment", "joint_higher_cover", "mixed_false3"):
                subset = context[name]
                row["strata"][name + "_fpr"] = _fraction(len(pk & subset), len(subset))
        if score_map is None or k not in available_orders:
            row.update({"ap": None, "brier": None, "nll": None, "ap_kind": None,
                        "calibration": None, "risk_coverage": None,
                        "score_unavailable_reason": "method_did_not_supply_scores_for_this_order"})
        else:
            scored = {e: p for e, p in score_map.items() if len(e) == k and (full or e in ck)}
            explicit = set(scored) | positive_in_universe
            labels = [int(e in positive_in_universe) for e in explicit]
            probabilities = [scored.get(e, default_score) for e in explicit]
            metrics = probability_metrics(labels, probabilities, implicit_negatives=size - len(explicit),
                                          default_score=default_score, epsilon=epsilon)
            if all(p in (0, 1) for p in scored.values()) and default_score in (0, 1):
                metrics["ap_kind"] = "binary_score_ap"
            row.update(metrics)
            row["candidate_recall"] = _fraction(len(ek & set(scored)), len(ek))
            row["candidate_recall_source"] = "scored_keys_legacy"
            # This storage-coverage diagnostic is independent of the chosen
            # full/feasible scoring universe and does not assert candidate recall.
            stored = {e for e in score_map if len(e) == k}
            row["scored_positive_coverage"] = _fraction(len(ek & stored), len(ek))
            row["scored_candidate_count"] = len(scored)
        if enumerated is not None:
            support = {e for e in enumerated if len(e) == k}
            row["candidate_recall"] = _fraction(len(ek & support), len(ek))
            row["candidate_recall_source"] = "method_candidates"
            row["method_candidate_count"] = len(support)
        per_order[str(k)] = row
    total = _set_metrics(prediction, actual)
    total["projection_violation"] = len(_pairset(prediction) ^ observed)
    total["projection_violation_true_graph"] = len(_pairset(prediction) ^ _pairset(actual))
    total["macro_orders"] = [int(k) for k, row in per_order.items() if row["f1"] is not None]
    total["macro_f1"] = float(np.mean([row["f1"] for row in per_order.values() if row["f1"] is not None])) if total["macro_orders"] else None
    total["higher_micro_f1"] = _set_metrics({e for e in prediction if len(e) >= 3},
                                           {e for e in actual if len(e) >= 3})["f1"]
    return {"per_order": per_order, "global": total,
            "score_universe": universe,
            "candidate_universe_source": "provided_shared" if candidate_universe is not None else "all_original_graph_cliques",
            "probability_scores_provided": scores is not None,
            "method_candidates_provided": enumerated is not None,
            "score_orders": sorted(int(k) for k in available_orders),
            "score_availability_source": availability_source}


def wilson_interval(successes, trials, z=1.959963984540054):
    if trials == 0:
        return [None, None]
    if not 0 <= successes <= trials:
        raise ValueError("success count must be between zero and trials")
    p = successes / trials
    den = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / den
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / den
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _flatten(metrics):
    out = {}
    for key in ("exact", "jaccard", "projection_violation", "macro_f1", "higher_micro_f1"):
        out[key] = metrics.get("global", {}).get(key)
    for order, row in metrics.get("per_order", {}).items():
        for key in ("tp", "fp", "fn", "true_count", "f1", "ap", "precision", "recall", "jaccard", "brier", "nll", "exact"):
            out[f"{key}_{order}"] = row.get(key)
        for name, fraction in row.get("strata", {}).items():
            out[f"{name}_{order}"] = fraction.get("value")
    return out


def _mean_interval(values, rng, bootstrap):
    values = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if not len(values):
        return {"mean": None, "median": None, "ci95": [None, None], "n_networks": 0}
    if bootstrap and len(values) > 1:
        estimates = np.mean(rng.choice(values, size=(bootstrap, len(values)), replace=True), axis=1)
        ci = np.quantile(estimates, [0.025, 0.975]).tolist()
    else:
        ci = [float(values[0]), float(values[0])] if len(values) == 1 else [None, None]
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "ci95": ci,
            "n_networks": len(values), "ci_method": "network_percentile_bootstrap"}


def aggregate(records, seed=0, bootstrap=2000, *, group_by=("method", "information_regime", "decision")):
    """Network-level summaries; method seeds are averaged within a network.

    Pass one comparable experimental condition, or include its identifier in
    `group_by`. Failed/time-limited records remain in success-rate denominators.
    Paired comparisons use the common network subset and are exploratory.
    """
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative")
    rng = np.random.default_rng(seed)
    grouped = defaultdict(list)
    for record in records:
        grouped[tuple(str(record.get(key, "unspecified")) for key in group_by)].append(record)
    summary = []
    network_cache = {}
    fatal = {"failed", "error", "timeout", "unavailable", "skipped", "oom_risk", "truncated"}
    for group, items in sorted(grouped.items()):
        network_rows = defaultdict(list)
        usable_runs = 0
        statuses = defaultdict(int)
        for item in items:
            status = str(item.get("status", "ok"))
            statuses[status] += 1
            if status in fatal or item.get("metrics") is None:
                continue
            usable_runs += 1
            identity = (str(item.get("dataset_id", "")), str(item.get("instance_id", "")))
            if not identity[1]:
                raise ValueError("Network-level aggregation requires instance_id")
            row = _flatten(item["metrics"])
            for timing in ("wall_seconds", "cpu_seconds", "peak_rss_bytes"):
                row[timing] = item.get(timing)
            network_rows[identity].append(row)
        averaged = {}
        for identity, rows in network_rows.items():
            keys = {key for row in rows for key in row}
            averaged[identity] = {key: float(np.mean([r[key] for r in rows if r.get(key) is not None]))
                                 if any(r.get(key) is not None for r in rows) else None for key in keys}
        network_cache[group] = averaged
        keys = sorted({key for row in averaged.values() for key in row})
        measures = {key: _mean_interval([row.get(key) for row in averaged.values()], rng, bootstrap) for key in keys}
        for key in [k for k in keys if k == "exact" or k.startswith("exact_")]:
            vals = [row[key] for row in averaged.values() if row.get(key) is not None]
            if vals and all(v in (0, 1) for v in vals):
                measures[key]["ci95"] = wilson_interval(sum(vals), len(vals))
                measures[key]["ci_method"] = "wilson_network_bernoulli"
        orders = {key.split("_")[-1] for key in keys if key.startswith("true_count_")}
        for order in sorted(orders):
            rows = [row for row in averaged.values() if row.get(f"true_count_{order}") is not None]
            errors = np.asarray([(row.get(f"fp_{order}") or 0) + (row.get(f"fn_{order}") or 0) for row in rows])
            counts = np.asarray([row[f"true_count_{order}"] for row in rows])
            estimate = _ratio(float(errors.sum()), float(counts.sum()))
            ci = [None, None]
            if len(rows) and bootstrap:
                indices = rng.integers(0, len(rows), size=(bootstrap, len(rows)))
                den = counts[indices].sum(axis=1)
                valid = den > 0
                if valid.any():
                    ci = np.quantile(errors[indices].sum(axis=1)[valid] / den[valid], [0.025, 0.975]).tolist()
            measures[f"normalized_risk_{order}"] = {"mean": estimate, "ci95": ci,
                "sum_errors": float(errors.sum()), "sum_true": float(counts.sum()),
                "n_networks": len(rows), "estimator": "ratio_of_sums"}
        summary.append({**dict(zip(group_by, group)), "n_runs": len(items), "n_usable_runs": usable_runs,
                        "n_networks": len(averaged), "run_success_rate": _ratio(usable_runs, len(items)),
                        "status_counts": dict(statuses), "metrics": measures})
    paired = []
    for left, right in combinations(sorted(network_cache), 2):
        # Different information regimes are diagnostics, not fairness rankings.
        if "information_regime" in group_by:
            ix = group_by.index("information_regime")
            if left[ix] != right[ix]:
                continue
        common = sorted(network_cache[left].keys() & network_cache[right].keys())
        keys = ["f1_3", "ap_3", "recall_3", "false_clique_fpr_3", "brier_3"]
        measures = {}
        for key in keys:
            differences = [network_cache[left][i].get(key) - network_cache[right][i].get(key)
                           for i in common if network_cache[left][i].get(key) is not None
                           and network_cache[right][i].get(key) is not None]
            measures[key] = _mean_interval(differences, rng, bootstrap)
            spread = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
            measures[key]["paired_standardized_effect"] = float(np.mean(differences) / spread) if spread else None
        paired.append({"left": dict(zip(group_by, left)), "right": dict(zip(group_by, right)),
                       "n_common_networks": len(common), "metrics_left_minus_right": measures,
                       "analysis": "exploratory_paired_comparable_subset"})
    return {"groups": summary, "paired_differences": paired, "bootstrap_resamples": bootstrap,
            "bootstrap_seed": seed, "statistical_unit": "independent_network",
            "method_seed_handling": "within_network_average",
            "warning": "Call per comparable condition or include condition in group_by; no candidate-level bootstrap."}
