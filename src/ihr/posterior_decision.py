"""Bayes expected set-F1 decisions from joint posterior information.

The total positive count couples independent posterior components in the loss.
Always supply the target universe together, never optimize each component and
then concatenate its decisions.  Marginals alone are deliberately not an API.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class ExpectedF1Decision:
    selected: frozenset
    selected_indices: tuple[int, ...]
    expected_f1: float
    k: int
    k_scan: tuple[dict, ...]
    diagnostics: dict = field(default_factory=dict)


def _joint_distribution(candidates, joint_states, probabilities, samples):
    candidates = tuple(candidates)
    try:
        if len(set(candidates)) != len(candidates):
            raise ValueError("Candidate labels must be unique")
    except TypeError as exc:
        raise ValueError("Candidate labels must be hashable") from exc
    if samples is not None:
        if joint_states is not None or probabilities is not None:
            raise ValueError("Supply samples or joint_states/probabilities, not both")
        states = np.asarray(samples)
        source = "empirical_joint_samples"
    else:
        if joint_states is None or probabilities is None:
            raise ValueError("Joint states and probabilities are required; marginals are insufficient")
        states = np.asarray(joint_states)
        source = "supplied_joint_distribution"
    if states.ndim != 2 or states.shape[1] != len(candidates) or states.shape[0] == 0:
        raise ValueError("States must have shape (positive_number_of_states, number_of_candidates)")
    if not np.isin(states, (0, 1)).all():
        raise ValueError("Joint states must contain only binary indicators")
    states = states.astype(np.int8)
    if samples is not None:
        weights = np.full(states.shape[0], 1 / states.shape[0])
    else:
        weights = np.asarray(probabilities, dtype=float)
        if weights.shape != (states.shape[0],) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Probabilities must be a nonnegative finite vector aligned with states")
        total = float(weights.sum())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-10):
            raise ValueError("Joint probabilities must sum to one")
        weights = weights / total
    return candidates, states, weights, source


def expected_f1_decision(candidates, *, joint_states=None, probabilities=None,
                         samples=None, empty_empty=1.0, tie_tolerance=0.0):
    """Scan every k and select its optimal set using protocol F2.

    For fixed k, utility ties select the earlier input candidate. Overall ties
    select the smaller k (including zero). ``tie_tolerance`` is an explicit
    numerical tolerance, default zero. The default empty/empty utility is one.
    Sample input optimizes its empirical joint distribution, not a guarantee of
    improved realized F1 or of exact posterior integration.
    """
    if empty_empty not in (0, 1):
        raise ValueError("empty_empty must be zero or one")
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("tie_tolerance must be finite and nonnegative")
    candidates, states, weights, source = _joint_distribution(
        candidates, joint_states, probabilities, samples
    )
    count = len(candidates)
    totals = states.sum(axis=1)
    joint_count = np.zeros((count, count + 1))
    for total in np.unique(totals):
        mask = totals == total
        joint_count[:, total] = weights[mask] @ states[mask]
    best_score = float(weights[totals == 0].sum()) * empty_empty
    best_indices = ()
    scan = [{"k": 0, "expected_f1": best_score, "selected_indices": ()}]
    positive_counts = np.arange(count + 1)
    for k in range(1, count + 1):
        contributions = joint_count @ (1.0 / (k + positive_counts))
        # Stable sort makes input candidate order the fixed-k tie rule.
        selected = tuple(sorted(np.argsort(-contributions, kind="stable")[:k].tolist()))
        utility = float(2 * contributions[list(selected)].sum())
        scan.append({"k": k, "expected_f1": utility, "selected_indices": selected})
        if utility > best_score + tie_tolerance:
            best_score, best_indices = utility, selected
    return ExpectedF1Decision(
        frozenset(candidates[i] for i in best_indices), best_indices,
        best_score, len(best_indices), tuple(scan),
        {"objective": "expected_candidate_set_F1", "empty_empty": empty_empty,
         "joint_information": source, "scanned_k": count + 1,
         "complete_k_scan": True, "optimal_for_supplied_distribution": True,
         "tie_break": "smaller_k_then_input_candidate_order", "tie_tolerance": tie_tolerance,
         "componentwise_optimization": False},
    )


def expected_f1_value(selected, candidates, *, joint_states=None, probabilities=None,
                      samples=None, empty_empty=1.0):
    """Evaluate the same set-F1 utility for a specified candidate subset."""
    if empty_empty not in (0, 1):
        raise ValueError("empty_empty must be zero or one")
    candidates, states, weights, _ = _joint_distribution(candidates, joint_states, probabilities, samples)
    selected = set(selected)
    if not selected <= set(candidates):
        raise ValueError("Selected set contains labels outside the target candidate universe")
    indices = [i for i, edge in enumerate(candidates) if edge in selected]
    totals = states.sum(axis=1)
    if not indices:
        return float(weights[totals == 0].sum()) * empty_empty
    utilities = 2 * states[:, indices].sum(axis=1) / (len(indices) + totals)
    return float(weights @ utilities)
