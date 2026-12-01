# Evaluation and figure contracts

This document describes implemented interfaces. It does not report scientific
performance or claim validation of the research hypotheses.

## Evaluation API

```python
evaluate(predicted, truth, graph, scores=None, max_order=3, universe="full",
         *, candidate_universe=None, default_score=0.0, epsilon=1e-12,
         score_orders=None, method_candidates=None)
structural_stats(truth, graph, max_order=3)
aggregate(records, seed=0, bootstrap=2000,
          *, group_by=("method", "information_regime", "decision"))
```

Edges are canonical node tuples. Inputs can be sets or objects with `.edges`;
`graph` must expose `.n` and `.edges`. Nodes outside `[0,n)`, repeated nodes,
sizes outside `2..max_order`, and invalid probabilities raise errors. The
evaluation module receives truth; reconstruction must never receive it.

`scores` maps tuples to probabilities. **Score availability is per order.**
If `score_orders=None`, only orders represented in dictionary keys are scored.
An absent order has null AP, Brier, NLL, calibration, and risk–coverage rather
than fictitious zero probabilities. For a full posterior, explicitly pass
`score_orders=range(2,L+1)`; for higher-only local scores, pass
`score_orders=range(3,L+1)`. In particular, `scores={}` means no score availability
unless `score_orders` explicitly declares the orders whose unlisted scores are
known to equal `default_score`.

For declared orders, every unlisted candidate receives the declared default.
All real positive edges are included even if unscored. The full-universe size
is `comb(n,k)` and implicit negative scores are counted without allocating the
combinatorial universe. The feasible universe is **all cliques of the original
observed graph**, including nonmaximal cliques. An explicit
`candidate_universe` must be the same predeclared universe for all compared
methods, especially with noise. It is not a method-specific filtered universe.

Set metrics always compare complete predicted and true sets. Changing the
probability universe cannot remove set-level false negatives.

`method_candidates` separately declares the method's actually enumerated
support, including candidates whose probability is zero and therefore omitted
from a sparse score dictionary. When provided, `candidate_recall` uses this
support and records `candidate_recall_source="method_candidates"` plus
`method_candidate_count`. The independent comparison universe remains shared
across methods. `scored_positive_coverage` records positive edges explicitly
stored in the score dictionary; it is a storage diagnostic, not candidate
recall. In particular, zero Monte Carlo inclusion probability does not mean
that a candidate was never enumerated. Missing true candidates still count as
set-level false negatives and default-zero probability errors.

### Returned fields

- `per_order["2"]`, `per_order["3"]`, ... contain `tp`, `fp`, `fn`,
  `true_count`, `predicted_count`, `precision`, `recall`, `f1`, `jaccard`,
  `symmetric_difference`, `normalized_risk`, `exact`, and `both_empty`.
- Each order also records `universe`, `universe_size`, `scores_available`,
  `default_unscored_probability`, and `candidate_recall` with numerator and
  denominator, `candidate_recall_source`, and `scored_positive_coverage`.
  Explicit method support takes precedence. Without `method_candidates`,
  historical behavior is preserved and labelled `scored_keys_legacy` when
  scoring keys define the recall, or `shared_universe_legacy` otherwise.
- Probability fields include `ap`, `ap_kind`, `brier`, `nll`, positive/negative
  class losses, `prevalence`, `nll_epsilon`, `zero_one_reverse_errors`, and
  `nll_is_theoretically_infinite`. NLL is clipped for numerical reporting;
  an error with exact reverse probability 0/1 remains explicitly flagged.
- `strata` records hidden/nested/nonhidden recall and false-clique FPR as
  `{numerator, denominator, value}`. Order 3 further separates pure-dyad,
  higher-induced, single-higher-containment, joint-higher-cover, and remaining
  mixed false triangles.
- `calibration` and `risk_coverage` live inside each scored order. Calibration
  uses ten equal-mass bins (fewer if fewer candidates), preserving bin counts.
  Equal-probability ties are proportionally split across bins; fractional
  positive mass is explicitly a tie-allocation convention. ECE depends on
  these bins and is not a unique calibration measure.
- Risk–coverage retains entire equal-confidence groups, uses `p>=0.5` as the
  positive decision, and also reports positive precision versus retained true
  recall. At most 101 actual retention boundaries are returned, with no
  interpolation of extra observations.
- `global` contains overall set metrics, `projection_violation` against the
  observed graph, `projection_violation_true_graph` against the projection of
  truth, `macro_f1`, `macro_orders`, and `higher_micro_f1`.
- Top-level provenance includes `score_universe`, `candidate_universe_source`,
  `score_orders`, and `score_availability_source`.

Zero denominators are null, including empty-set F1/Jaccard and AP without any
positive labels. An exact empty-set decision still has `exact=1`. Continuous
scores use noninterpolated tie-grouped AP. Explicit 0/1 scores are labelled
`binary_score_ap`. `scores=None` never invents probability metrics for a set
baseline. Weighted probability metrics are available through
`probability_metrics(labels,scores,weights=...)`; inverse-probability weighted
sample AP remains labelled `weighted_sample_ap`, not exact full AP.

`structural_stats` additionally returns graph density/isolates/degree CV,
per-order hidden/nested/false-candidate fractions, private-pair fractions
(including true dyads), and higher-edge pair overlap. Complete structural
clique diagnostics have a one-million-candidate guard; exceeding it raises an
explicit error rather than silently changing the evaluation universe. The two
most recent graph/truth contexts are cached, so multiple methods on one graph
reuse clique and structural diagnostics without retaining an unbounded grid.

## Aggregation

Each record needs `instance_id`, `method`, `status`, and `metrics` (the above
result), plus information regime and decision labels. Optional `dataset_id`
disambiguates identities. All algorithm seeds of one method/decision/network
are averaged before independent-network bootstrap. Call `aggregate` separately
per comparable experimental condition, or include its identifier in `group_by`.

The result contains:

- `groups`: per-method/regime/decision run counts, status counts, usable-run
  rate, independent network count, and `metrics` mapping field names (such as
  `f1_3`) to mean, median, 95% CI, and contributing network count.
- `normalized_risk_2`, `normalized_risk_3`, ... use
  `sum(FP+FN)/sum(true_count)` across network summaries and bootstrap that
  ratio. This differs from averaging individual normalized risks.
- Exact-rate CIs use Wilson intervals when each network summary is a binary
  success. When multiple algorithm seeds give fractional network success,
  network bootstrap is retained instead of applying a binomial Wilson model.
- `paired_differences`: exploratory pairwise comparisons on common networks,
  expressed as left-minus-right with paired bootstrap CIs and a standardized
  paired effect. Different information regimes are not automatically compared.

Failed, timeout, unavailable, skipped, OOM-risk, and truncated records remain
in status/success-rate denominators but are excluded from valid-score means.
Other diagnostic statuses (e.g. nonconvergence) remain visible in status counts;
the caller must not imply convergence merely because metrics were available.
No candidate-level bootstrap is used. The minimum independent sample unit is
the true generated network, not an algorithm seed, clique, or node pair.

## Figure API and flat CSVs

```python
plot_phase_regions(output_dir, lower=-0.8, upper=0.8, points=81)
plot_empirical_phase_maps(records, output_dir, bootstrap=2000, seed=0,
                          grid_delta2=None, grid_delta3=None)
plot_theory_vs_observed(records, output_stem, x="n", observed="hidden2",
                        theory="theory_hidden2", group_by=("delta2","delta3"))
plot_e3(records, output_stem, x="sigma_u", metric="f1_3", method="method")
plot_calibration(per_order_result["calibration"], output_stem)
plot_risk_coverage(per_order_result["risk_coverage"], output_stem)
plot_experiment_csv(csv_path, output_dir, experiment="e1")
```

`records` accepts a CSV path, DataFrame, or run-record list. Run-record metrics
are flattened into keys such as `f1_3`, `ap_3`, `brier_3` and `recall_3`.
For CSVs, provide these already flattened column names.

E1 convenience plotting requires `n`, optionally `delta2`, `delta3`, and paired
column families `observed_hidden2` / `theory_hidden2`, `observed_false3` /
`theory_false3`, `observed_oracle_risk2` / `theory_oracle_risk2`, and
`observed_oracle_risk3_coord` / `theory_oracle_risk3_coord`. The `observed_`
prefix may be omitted; the theory column may alternatively be named
`hidden2_theory`, etc. Observed oracle risk must mean an actually evaluated
oracle decision's error count, not another formula labelled as data. Include
`instance_id` so repeated algorithm seeds are averaged within each network.

E3 convenience plotting requires `method`, one of `sigma_u`, `heterogeneity`,
or `gamma`, and one or more of `f1_3`, `ap_3`, `brier_3`, `recall_3`. Filter one
comparable condition before plotting. `plot_e3` rejects mixed values of known
nonplotted condition columns (`n`, `d3`, average rho, generator, scenario).
Label methods to distinguish Oracle and estimated inputs.

Every figure produces PNG, PDF, the actual plotted source CSV, caption, and a
manifest with file hashes, dimensions, library version, parameters, and the
missing-value policy. Outputs are provisional research figures; no journal
compliance is claimed. Existing outputs require explicit `overwrite=True`.
Missing/undefined observations remain gaps. Analytic exact and near-exact
phase diagrams are separate and labelled as research-design theory diagrams,
not empirical recovery results. No unverified literature threshold is drawn.

`plot_empirical_phase_maps` creates separate **finite-n empirical** maps for
each n/method/decision/information-regime (and c2/c3, when present). The three
panels show joint exact rate and normalized risks for orders 2 and 3. It needs
flat `n`, `method`, `decision`, `instance_id`, `delta2`, `delta3`, `status`,
`exact`, and the per-order `fp_2`, `fn_2`, `true_count_2`, `fp_3`, `fn_3`,
`true_count_3` columns. Missing count columns yield NA risk panels; an all-failed
run remains an NA map rather than a zero-success estimate. Independent-network
aggregation averages algorithm seeds first, uses ratio-of-sums for each risk,
and retains recorded/usable run and network counts plus confidence intervals
in its source CSV. Whole cells represent actual parameter-grid observations;
no smoothing or interpolation is used. Failed, uncomputed, and undefined cells
are hatched grey. Risk color limits are consistent across methods in one call.

The E1 convenience function automatically reads a sibling `metrics.csv`, and
reads the planned delta grid from sibling `config.json` when available. This
keeps even entirely uncomputed planned coordinates visible as grey cells.
Standalone callers can pass `grid_delta2` and `grid_delta3` explicitly.
Method execution-rate tables must accompany these score maps because scores
computed on a successful subset are not a full success-rate summary.
