# Independent review of the frozen S2 source

Review date: 2026-12-03, Asia/Shanghai. This is a read-only source review by a separate agent. It does not approve S2d, rerun a fit, simulate a graph, or replace the mathematical harness and independent output audits.

Reviewed source SHA256: `06191bc53d66fcce2b90e73225bded773bae87d02393e0dd6ecaebdfd45f18f8`. All 191 paths in `source_freeze.json` were checked against their saved SHA256 values during this review; mismatches: zero. No frozen source, test, configuration, contract or protocol file was edited. Only this report was added.

The review covers `stage4_s2_population.py`, `stage4_s2_math.py`, `stage4_s2_geometry.py`, `stage4_s2_solver.py`, `stage4_s2_bank.py`, `stage4_s2_estimators.py`, the DEV controller and relevant test definitions. The supplied protocol, execution contract, archived corrected-A audit and B audit provide the evidence context. S2c was still running when this report was written, so it makes no final Gate C claim.

## Conclusion for the controller

No new algebraic error or target-truth input path was identified in the reviewed S2a–c implementation. Continuing the already frozen historical Oracle study is supported by this source review. Its outcomes must retain every KKT, quadrature, resource and missing-output state. A legal parameter vector is not a certified minimum.

S2d admission remains conditional on the complete C evidence and the controller's separate expert review. In particular, an apparent Oracle MAE improvement dominated by uncertified stationary points does not itself demonstrate that the intended nonlinear estimator has improved. The machine screen in `stage4_s2_oracle.py:512`–`527` is a statistical screen; it does not enforce a KKT-quality threshold. This is why the separate expert admission file is material.

Three DEV diagnostics remain explicitly unimplemented in the frozen runner, and one DEV resource-quality field defaults to false without being populated by the estimator. These do not change the running A–C study, but they prevent describing the current code as a complete execution of every S2d mechanism experiment. Details and independent resource accounting are below.

## Theory and numerical objective

| Reviewed operation | Source evidence | Assessment and limit |
| --- | --- | --- |
| Coordinates and selected moments | `stage4_s2_population.py:25`–`30`, `170`–`239` | The moment subsets, fixed scales and `(c,v,b)` columns match the protocol. For positive `v`, the old tau derivative is divided by `2 sqrt(v)`. The scalar mean convention uses the amended `min(512,2Q)` one-dimensional rule; A/C retain requested Q. |
| Exact variance-zero derivative | `stage4_s2_population.py:133`–`167`, `173`–`198` | The heat derivative includes shared-node products. In particular, A has `A[-mp(1-2p)+choose(m,2)p²]`; the C expression includes the marked/central shared-node cross terms. It does not set the variance direction to zero because the tau derivative is zero. Independent event-Laplacian and right-difference test definitions are present in `test_stage4_s2_population.py:49`–`117`. |
| Mean elimination and feasibility | `stage4_s2_geometry.py:110`–`173`, `176`–`289`, `292`–`327` | The bounds are restricted to exact moment matching. Mean/absence closure, impossible values, small-m redundancy and outside-box roots are explicit. The log expressions and the uniform inversion have the signs implied by the protocol. Necessary inequalities are not presented as sufficient. |
| Profile derivative | `stage4_s2_geometry.py:352`–`376` | The Schur derivative and determinant identity are consistent with eliminating the mean. A weak denominator requests fallback rather than division by a near-zero A-v response. The finite branch search explicitly rejects an all-roots/global certification claim. |
| True weighted mass peak | `stage4_s2_geometry.py:330`–`349` | The derivative of `b q^F` and peak `K/(F+1)` are correct for fixed background. The routine explicitly does not equate this mass response to total C or a joint mean/A profile. |
| Fixed-weight objective and gradient | `stage4_s2_solver.py:215`–`270`, `280`–`309` | Cholesky whitening has `rootW.T @ rootW = W`; TRF uses the full residual/Jacobian and gradient `-2 J_s.T W r`. The unrestricted fixed-W objective is not truncated using empirical mean bounds. |
| Local fixed-W linear map | `stage4_s2_math.py:41`–`124` | SVD is applied before normal equations for the map and rank decision. The fixed-J optimality identity and covariance spectral bound are correctly restricted to supplied common units, full rank/SPD and a supplied reference covariance. They do not control pilot-J error or finite-sample nonlinear MSE. |
| Joint constraint diagnostic | `stage4_s2_math.py:127`–`253` | Euclidean KKT mapping allows only positive diagonal steps. The small QP enumerates box faces and updates nuisance coordinates jointly; it does not clip only b. The only true global-certification flag applies to the supplied strictly convex linear QP. |
| Exact nonlinear accounting | `stage4_s2_math.py:256`–`291` | `delta = A epsilon - A R_T - A r_fit` and all three signed cross terms are retained. Weak rank and infinite coordinates produce undefined status. Squared pieces are not assumed independent. |
| Q128 re-evaluation | `stage4_s2_solver.py:395`–`553` | Near candidates are re-evaluated at a common order; material ranking reversal can trigger a bounded Q128 solve. Unresolved polish, KKT and audit states remain visible. The chosen parameter can be legal while status remains `kkt_not_satisfied`; such a row must not be relabelled converged. |

The corrected A mathematical audit and fixed test suite are evidence for the listed finite cases. Neither establishes exact integration at every future adaptive weight, global injectivity, complete branch enumeration or global nonlinear minimization. B's strong-region accessibility is correspondingly a finite-search conclusion.

## Graph-only information boundary

The reviewed main estimator signatures accept an observed `Graph`, a whitelisted public configuration, a typed immutable bank and an unused/reproducible public RNG interface. `stage4_s2_estimators.py:26`–`38`, `64`–`121` do not accept target H, U, N3, true parameters or a scenario object. Public configuration validation rejects unknown keys and recursively rejects truth/Oracle/scenario metadata (`stage4_s2_bank.py:53`–`132`). This validates the implemented boundary; no program can infer whether a caller secretly chose a public numerical setting using external truth.

Calibration parameters are typed public simulation coordinates. Per-target direct-calibration seeds depend on G hash, public parameters, public version/master and replicate, while bank seeds use a separate role (`stage4_s2_bank.py:143`–`210`). Simulated calibration truth is archived for integrity and counts; the lookup weight uses the simulated X covariance, not the target's H. Frozen bank lookup reads no target labels, uses nonnegative multilinear weights and does not clip queries to the nearest bank node (`399`–`427`). Missing/illegal corners request direct calibration. The single RAW/ridge/I rule is fixed (`474`–`498`), and neither a working covariance nor its inverse is called exact population covariance.

Shared bank state is immutable. Direct nodes cannot be inserted into that shared bank (`368`–`397`). Direct calibration has a per-G cap and a content-keyed saved success/failure outcome (`537`–`654`); it does not allocate calibration to whichever target happens to arrive first. Interrupted simulations cannot supply a partial sample covariance (`695`–`701`). An independent simulation seed does not remove the dependence between a same-G pilot/weight and target moment noise, and the estimator explicitly records that fact (`stage4_s2_estimators.py:171`–`172`).

The DEV worker constructs and verifies the generator record, then calls B0/B1/N1/N2 with graph/public inputs only (`stage4_s2_development.py:258`–`302`). Truth connects to error columns and limited Oracle diagnostics afterwards (`303`–`333`). The per-fit seed is based on G/public method/source rather than the true scene, H hash, N3 or generation seed (`72`–`75`, `275`–`280`). The same-G/different-H worker test exists (`test_stage4_s2_development.py:143`–`154`) and uses mocked lightweight fitting functions; it is an isolation-contract test, not a real-time bitwise invariance theorem for deadline-limited numerical solves.

The main DEV plan contains all prescribed 600 graph units. No event-count filter removes N3=0 positive-generating graphs. Failure rows remain among all planned risk denominators; missing losses receive public-range best/worst sensitivity (`stage4_s2_development.py:426`–`483`). The B3 output reuses N2's actual pilot rather than independently refitting a more expensive pilot (`289`–`291`). Original historical RE3 stays separately labelled because its closure and coordinates differ from the common finite-box methods.

## Resource qualifications and independent stage-wall accounting

The numerical `PopulationBudget` records exact float keys, calls, cache hits and requested orders. A fun/J pair shares a cache entry; method stages still account for their admitted calls (`stage4_s2_solver.py:35`–`134`). Exact-profile cheap A and mean-root work is counted separately and is also bounded by a profile deadline (`stage4_s2_geometry.py:390`–`405`, `429`–`524`); the full-population cap is not a count of scalar root-function evaluations.

Two distinctions must remain visible:

1. Public grid startup. `fit_common`, `fit_ext3` and `fit_ext5` invoke `public_start_grid` before creating their main solver budget (`stage4_s2_estimators.py:70`–`73`, `81`–`84`, `112`–`121`). A cold standalone call can therefore perform grid construction outside the numerical solver's 30s/300-call quota. The pipeline wall includes that elapsed startup for N1/N2; total_population_calls excludes the one-time public grid calls. The DEV controller prebuilds/archives these grids (`stage4_s2_development.py:605`–`607`), and each worker prewarms/verifies both grids and reports startup (`152`–`168`), so their construction is a separate startup cost in that planned study. Do not describe standalone cold and warmed calls as having identical end-to-end resource caps.

2. Missing stage-overrun aggregate flag. `stage4_s2_development.py:178` reads `pipeline_stage_wall_cap_exceeded` with default false, and Gate D inspects it (`407`–`408`), but `fit_ext5` never sets that field. It does record every stage's resources and the declared 0.4/0.5/0.1 fractions (`stage4_s2_estimators.py:118`–`172`). False from `.get(...,False)` is therefore absence of an aggregate observation, not evidence that neither stage overran. Solver deadline enforcement is cooperative around each population evaluation; a final expensive evaluation may finish past its stage deadline. All stage durations should be independently derived before a D promotion decision.

For a saved N2 fit `F`, with public time limit `T`, public full-population limit `C`, and no new fitting, use these independent checks:

```text
pilot_wall = F.pipeline_stages.pilot.resources.wall_seconds
pilot_limit = F.pipeline_stages.pilot.resources.time_limit       # expected 0.4*T
refit_wall = F.pipeline_stages.fixed_weight_refit.resources.wall_seconds
refit_limit = F.pipeline_stages.fixed_weight_refit.resources.time_limit  # expected 0.5*T
direct_original_wall = F.calibration.calibration_budget.wall_seconds    # if direct
direct_original_limit = F.calibration.calibration_budget.time_limit     # expected 0.1*T
direct_current_lookup_wall = F.calibration.calibration_current_lookup_wall_seconds
pipeline_wall = F.pipeline_wall_seconds
calls = sum(stage.resources.population_calls for each distinct executed stage)
```

Compare pilot/refit/direct original walls against their saved limits and expected fixed fractions. Also report `max(0, wall-limit)` per stage. A diagnostic convention may report both strict `>0` and a stated accounting slack such as `>0.1s`; that convention is not a retrospective change to the optimization quota. Missing/unexecuted stages remain undefined, not zero-duration successes. On a direct-cache hit, original simulated generation wall and current lookup wall answer different questions and must not be added together as if the simulation ran again. Persistent archive IO and bank lookup/weight preparation occur outside the direct simulation timer and remain part of pipeline elapsed wall. Report `pipeline_wall > T` and the existing `pipeline_wall_cap_exceeded` threshold separately. Check `calls == F.total_population_calls <= C` and each saved stage call cap. For N1, use its native-profile and any common-RE3 fallback distinct-stage resources. Do not double count the selected top-level fit copied from a pipeline stage.

This review did not modify the source or run a synthetic timing experiment to repair the missing flag. A C failure should terminate progression at C; it is not a reason to modify and rerun C until it passes. If D is admitted, the independent closed-D audit should derive these quality counts from saved resources rather than assuming the default aggregate flag is measured.

## Explicit unfinished DEV mechanisms

`stage4_s2_development.py:660`–`662` declares all three as `planned_not_run` because the first conditional runner does not implement them:

| Planned protocol mechanism | Frozen implementation status |
| --- | --- |
| D2 independent direct R64 actual-pilot contrast, 20 prescribed strong-positive graphs | Not implemented; the primary bank/direct fallback is not the same controlled contrast. |
| D6 one further weight refresh, 20 prescribed strong-positive graphs | Not implemented; the primary correctly remains one fixed-weight refit. |
| D7 R32/64/128 and bank-spacing sensitivity, 20 prescribed graphs | Not implemented; no post-result choice of R or spacing has occurred. |

The public bank runner also constructs all legal declared grid nodes before DEV (`542`–`568`) rather than lazily constructing only visited cells. This remains inside the declared maximum bank grid but has a different upfront cost. Report actual bank units and cost, without counting saved node/frozen copies as extra graphs. If completing the three missing mechanisms requires a source change, it needs a new source hash and prior plan; it cannot be silently attributed to this freeze. A report may instead clearly state that these requested mechanisms were not completed. No claim of complete S2d or automatic S2e admission follows from the existence of the current runner.

## Required interpretation at close

For C, report the two strong-positive MAE/MSE paired results with all 30 graphs per scene, complete quality fractions and the exact missing-output sensitivity. Include the original and common RE3 comparisons, uniform/weak scenes, boundary behavior, fixed-background controls and all signed accounting terms. Avoid selecting only successful/common-success subsets as the primary evidence. If a matched-subset linear/QP/nonlinear figure is used, label its denominator and preserve full-plan risk elsewhere.

For D, if admitted later, independently recompute native coverage, fallback and quality from saved stage outputs; disclose the missing aggregate resource flag and incomplete mechanisms. Failure to meet a technical or statistical gate remains a result. Historical S1-reused Oracle risk, new DEV risk and independent EVAL2 are separate evidence classes. Parameter b recovery does not establish hyperedge posterior or structural recovery. S2e and S3–S6 have not been authorized by this review.
