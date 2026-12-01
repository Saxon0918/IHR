# E0 automated coverage and remaining statistical checks

This is a coverage map, not a declaration that finite tests prove theorems.
Actual test outcomes and test counts must be taken from the most recent
`reports/e0/pytest.log`, `junit.xml`, and `run_manifest.json`. The table names
tests present in the current source; it does not substitute for executing them.

| Protocol item | Concrete tests | Coverage and qualification |
|---|---|---|
| E0-01: n=3, 16 states, triangle has 9 preimages | `tests/test_theory.py::test_n3_preimages_and_probability_normalization` | Enumerates all 16 states; checks 9 preimages and total probability 1. |
| E0-02: nested/overlap/weighted ambiguity | `tests/test_core.py::test_projection_equivalence_and_hidden_not_necessarily_nested` | Compares a triple with its three dyads including pair counts; verifies nested-hidden and jointly covered nonnested-hidden examples. |
| E0-03: fixed-Z binary preimages and unchanged priors | `tests/test_theory.py::test_fixed_higher_binary_preimages_and_unchanged_hidden_prior` | Three fixed higher-edge patterns; enumerates 64 dyad states, checks `2**M` preimages and heterogeneous hidden dyad priors. |
| E0-04: exact expectation and Oracle formulas | `tests/test_theory.py::test_appendix_uniform_exact_values`, `test_appendix_heterogeneous_exact_values`, `test_heterogeneous_certain_candidates_and_pure_dyad_trace` | n=4, 1024-state distribution, appendix numerical risks/ceilings, hidden/false expectations, heterogeneous cases and pure-dyad trace formula. |
| E0-05: complete joint versus marginalized posterior | `tests/test_inference.py::test_e0_05_all_graphs_full_joint_marginalization` | Independent brute force over all n=4 states and all positive-probability graphs for both parameter sets; checks evidence, higher/dyad marginals, and joint MAP probability. |
| E0-06: local add/remove and exact conditionals | `tests/test_inference.py::test_e0_06_local_deltas_and_conditionals` | All 16 higher-edge states of complete n=4 graph; compares local increments with full recomputation and exact odds. Gibbs behavior is additionally checked in E0-11. |
| E0-07: conditional component decomposition | `tests/test_core.py::test_complete_candidates_components_and_explicit_truncation`, `tests/test_inference.py::test_e0_07_pair_components_sharing_only_one_node` | Checks pair-based components, sharing one node without merging, exact normalizer, marginals, and both high-order/joint MAP objective maxima against complete enumeration. |
| E0-08: actual Bayes risks versus Oracle bounds | `tests/test_theory.py::test_oracle_bounds_and_boundary_probabilities`, both appendix tests | Multiple uniform probability sets including boundaries; checks actual minimum dyad/triple risks and joint exact success against the correct bounds. |
| E0-09: L=4 nesting and failure of triple-only independence | `tests/test_theory.py::test_t8_l4_nested_probability_and_bound`, `tests/test_inference.py::test_e0_13_n4_noisy_full_joint_and_l4_nested_inference` | n=4 L=4 finite distribution (2048 possible hypergraph states), nested probability/risk checks, and explicit `4*p4` versus incorrect `4*p4**3` false-triangle counterexample. |
| E0-10: exact versus MILP; MAP objectives distinguished | `tests/test_inference.py::test_e0_10_milp_matches_exact_map`, `test_map_targets_differ_and_marginal_decisions_can_violate_projection` | Checks both joint and marginalized-higher MILP objectives, an example where their selected triples differ, and infeasible marginal-threshold decisions. |
| E0-11: Gibbs versus exact finite posterior | `tests/test_inference.py::test_e0_11_gibbs_marginals_and_state_distribution`, `test_constant_chain_diagnostics_are_explicitly_undefined` | Four seeded chains; checks higher and coverage marginals and finite-state total variation within Monte Carlo tolerances; R-hat/ESS and constant-series behavior are explicit. This is not a universal finite-time mixing guarantee. |
| E0-12: degenerate/invalid/truncated input | `tests/test_core.py::test_validation_canonicalization_and_isolates`, `test_uniform_and_heterogeneous_boundary_probabilities`, `test_complete_candidates_components_and_explicit_truncation`; `tests/test_inference.py::test_degenerate_parameters_impossible_evidence_and_boundaries`, `test_truncation_evidence_is_not_mislabeled_complete_evidence`, `test_extreme_background_impossible_cliques_and_exact_boundary_support`; evaluation empty/invalid tests | Covers empty/full graph, isolates, duplicate sets, illegal nodes/edges, p=0/1, impossible evidence, exact support, explicit budgets, candidate truncation, and NA conventions. No destructive OOM allocation is used as a test. |
| E0-13: noisy finite-state marginalization | `tests/test_inference.py::test_e0_13_noisy_marginalization_and_nonclique_candidates`, `test_e0_13_n4_noisy_full_joint_and_l4_nested_inference` | n=3 and n=4 full joint enumeration; positive posterior on nonclique candidates; evidence and dyad/higher marginals match. Large-noisy-graph support is explicitly unavailable rather than falsely validated. |
| E0-14: Triangles+Residual properties and expectation | `tests/test_core.py::test_baseline_definitions_and_t5_deterministic_properties`, `tests/test_theory.py::test_t5_expected_bound_by_complete_distribution` | All n=4 1024 states satisfy FN3=0, FP2=0, and projection equality; exact weighted distribution checks T5 dyad risk bound and triple error expectation. |

## Additional contracts already tested

- `tests/test_background.py`: all-pair logistic gradients and parameter gauges,
  full-universe pi update, exact-EM evidence monotonicity, finite empty graph,
  fixed estimated partition, and final parameters matched to final posterior.
- `tests/test_evaluation.py`: strict set metrics, hidden/nested/false-clique
  strata, sparse full versus feasible probability universes, weighted and tied
  AP agreement with scikit-learn, exact 0/1 NLL errors, score-order availability,
  equal-mass calibration, selective prediction, network ratio-of-sums,
  failure retention, Wilson intervals, and provisional figure exports.
- `tests/test_integration_contract.py`: graph-only signature and separate Oracle
  entry, same-graph indistinguishability, truth-file leakage resistance,
  event preprocessing without simplicial closure or group truncation,
  timestamp/window rules, malformed record counts, and graph/truth schema
  roundtrips preserving isolated nodes.
- `tests/test_runner.py`: 17 orchestration tests cover shared input graphs,
  input/source hashes, stale gates, resume, failure/timeout retention, noise
  information isolation, real-input consistency, and quality reporting.

## Protocol section 7.2: separately executed statistical formula grid

The dedicated grid was actually executed by `experiments.e0_monte_carlo` after
the automated tests: n={20,50,100}, six (p2,p3) groups at each n, 500 independent
networks per group, 9000 networks total. Hidden count, false-triangle count and
conditional Oracle dyad risk produce 54 metric rows. Actual means, standard
errors, 95% CIs and diagnostic statuses are in
`reports/e0/monte_carlo_formulas.csv`. Maximum absolute standardized error was
3.8549139849; none exceeded the predeclared 6-SE investigation threshold.
The E0 execution manifest records 120 tests passed and 41.74 seconds total.

`test_bernoulli_generation_not_fixed_count` already performs 3000 n=7 generator
draws to check the binomial edge-count means/variances. That narrowly scoped
generator test does not replace section 7.2's hidden-edge, false-triangle, and
Oracle-risk validation. E1 smoke records also do not automatically certify
that the separately specified E0 statistical grid has been run.

## Limits of the evidence

Tests establish finite-instance implementation consistency under their stated
fixtures. They do not establish originality, verify all cited papers, close
unknown recovery regions, prove asymptotic concentration, or guarantee MCMC
mixing. A complete research report must distinguish those claims from the
test coverage recorded here.
