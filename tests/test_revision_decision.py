"""Expected-F1 complete k scan against independently enumerated sets."""
from itertools import combinations, product

import numpy as np
import pytest

from ihr.posterior_decision import expected_f1_decision, expected_f1_value


def brute_value(subset, states, weights, empty_empty=1):
    utility = 0.0
    subset = set(subset)
    for state, weight in zip(states, weights):
        truth = {i for i, bit in enumerate(state) if bit}
        score = empty_empty if not subset and not truth else 2 * len(subset & truth) / (len(subset) + len(truth))
        utility += weight * score
    return utility


@pytest.mark.parametrize("count", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("empty_empty", [0, 1])
def test_complete_scan_matches_every_prediction_subset(count, empty_empty):
    states = np.asarray(list(product((0, 1), repeat=count))).reshape((-1, count)) if count else np.empty((1, 0))
    rng = np.random.default_rng(2100 + count)
    weights = rng.dirichlet(np.ones(len(states)))
    candidates = tuple(range(count))
    result = expected_f1_decision(candidates, joint_states=states, probabilities=weights, empty_empty=empty_empty)
    values = {}
    for k in range(count + 1):
        for subset in combinations(candidates, k):
            values[subset] = brute_value(subset, states, weights, empty_empty)
        assert result.k_scan[k]["expected_f1"] == pytest.approx(max(v for s, v in values.items() if len(s) == k))
    assert result.expected_f1 == pytest.approx(max(values.values()))
    assert values[result.selected_indices] == pytest.approx(max(values.values()))
    assert expected_f1_value(result.selected, candidates, joint_states=states, probabilities=weights,
                             empty_empty=empty_empty) == pytest.approx(result.expected_f1)
    assert result.diagnostics["complete_k_scan"]


def test_sample_approximation_uses_joint_totals():
    samples = np.array([[0, 0], [0, 0], [1, 0], [1, 1], [1, 1]])
    result = expected_f1_decision(("a", "b"), samples=samples)
    weights = np.full(5, .2)
    assert result.expected_f1 == pytest.approx(max(brute_value(s, samples, weights) for k in range(3) for s in combinations(range(2), k)))
    assert result.diagnostics["joint_information"] == "empirical_joint_samples"


def test_identical_marginals_can_require_different_decisions():
    states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    first, second = np.array([.2, .4, .4, 0]), np.array([.6, 0, 0, .4])
    assert first @ states == pytest.approx(second @ states)
    a = expected_f1_decision((0, 1), joint_states=states, probabilities=first)
    b = expected_f1_decision((0, 1), joint_states=states, probabilities=second)
    assert a.selected == frozenset((0, 1)) and b.selected == frozenset()


def test_independent_components_cannot_be_optimized_separately():
    states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    result = expected_f1_decision((0, 1), joint_states=states, probabilities=[.36, .24, .24, .16])
    single = expected_f1_decision((0,), joint_states=[[0], [1]], probabilities=[.6, .4])
    assert not single.selected
    assert result.selected == frozenset((0, 1))


def test_empty_set_convention_and_predeclared_ties():
    result = expected_f1_decision(("a",), joint_states=[[0], [1]], probabilities=[.5, .5])
    assert not result.selected  # equal utility selects smaller k
    second = expected_f1_decision(("a", "b"), joint_states=[[1, 0], [0, 1]], probabilities=[.5, .5])
    assert second.k_scan[1]["selected_indices"] == (0,)
    empty = expected_f1_decision((), samples=np.empty((5, 0)))
    assert empty.expected_f1 == 1 and empty.k == 0


@pytest.mark.parametrize("kwargs", [
    {"joint_states": [[0], [1]], "probabilities": [.2, .2]},
    {"joint_states": [[0], [1]], "probabilities": [-1, 2]},
    {"joint_states": [[0], [2]], "probabilities": [.5, .5]},
    {"samples": [[0]], "probabilities": [1]},
    {"samples": []},
    {"joint_states": [.2], "probabilities": [1]},
])
def test_invalid_or_marginal_only_information_is_rejected(kwargs):
    with pytest.raises(ValueError):
        expected_f1_decision((0,), **kwargs)
