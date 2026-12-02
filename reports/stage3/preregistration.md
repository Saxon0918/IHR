# D0/D1 execution declaration, frozen before new experiments

Date 2026-12-02. Baseline main e02107ed9d5af8f72d40303b4b6388143abb66fe.
Protocol docs/stage3_protocol.md is the exact user file, including pilot claims;
none of those claims is treated as an acceptance value for new experiments.

First run D0 mathematical validation (independent small full-H/U distributions,
finite moments, cavity/conditional identities, conditional degree-null reference,
old CL decomposition/scores, quadrature and boundary checks). Five GEN-IID n30
settings each have 200 separately generated statistics-only validation graphs;
use actual standard errors and Bonferroni simultaneous 99% intervals. Such
finite-simulation intervals are diagnostics, not exact coverage guarantees.
Full regression and all critical deterministic identities are required for G0.

Historical D0: select exactly 60 old PE07-D development rows with D- scenarios,
20 each; verify graph AND latent truth hashes. Reproduce four-start protocol
pilot RE3/RE4 at Q32/64 with separate PILOT IDs; also evaluate the integrated
RE3/RE4. Fixed b=(0,.25,.5,1,1.5,2,3,4) legacy CL profiles have three independent
starts per point, lambda1, original finite parameter box, and 60s per point.
Truth rho is used only for separately marked oracle decompositions and scores.
Historical numbers are comparative descriptive evidence, never confirmation.

New smoke: 50 independent H, GEN-IID and GEN-CAL, n100/a5, each of (tau,b)=
(0,0),(0,1),(.5,1),(1.5,1),(1.5,0), five each. Methods share the same H within
each condition; different generator conditions are not the same-H pair.
Methods: RE3, RE4, raw ASYM, explicitly projected ASYM, PE05 original and cap4,
old PE07-D and PE00-D, and RE3-LEGACYDOMAIN. PE03-D MCEM additionally runs the
15 IID nonzero-tau smoke graphs. Every failure, warning and undefined value
stays in the planned denominator. No structural reconstruction performance.

After G0 and review of numerical smoke, the low-cost core can run in batches:
GEN-IID n100/300 five settings ×20 each (200H), GEN-CAL n100 three heterogeneous
settings ×20 (60H). Expensive MCEM is excluded at n300; it remains at n100.
GEN-ODDS n100/300/1000 three heterogeneous settings ×20 =180 separate H, only
statistics/F/trueZ, no parameter fitting or posterior inference. Total new D1
H=490 if all batches complete; MC validation1000 and historical60 are separate.

RE3/4 use coordinates c=alpha+log(n-1),tau,b; domain [-8,5]×[0,2.5]×[0,min(4,K)],
K=binom(n-1,2), scales7/70/5 and fourth scale1000. Four public initial values
(1.5,.1,.1),(.5,1,1),(-1,1.5,.1),(-2,2,2); add exact b0/tau0/uniform-null and
zero-background candidates; complete eight-b profile with two starts each.
Objective is best-found, not a global certificate or a likelihood confidence
interval. If a nuisance-only profile optimum wins, jointly polish it with b
unfrozen using the remaining original budget; keep the best feasible result.
Final joint convergence uses the full feasible projected gradient infinity
norm<=1e-6, one-sided tau² near tau0, and boundary tolerance1e-8. A successful
nuisance optimizer alone is not full convergence; preserve both statuses.
Near-optimal objective tolerance1e-6, b spread>.25 or scaled smallest
singular value<1e-6 marks weak identification. Jacobian rows use moment scales,
columns use fixed unit scales[1,1,1] in c/tau/b coordinates (tau0 uses tau²);
the condition number is coordinate-dependent, not an intrinsic identification
measure. Do not scale by the n-dependent LEGACYDOMAIN width. At tau0 inspect v=tau² on the
one-sided domain. Alpha=-infinity is exact zero background; tau is undefined.

Numerics: Q64 fit/Q128 audit; scaled fitted-moment error>1e-4 triggers a fixed
Q128 fit/Q256 audit with the remaining original 90s total budget. Preserve
the first result, parameter changes and all diagnostics; persistent warnings
remain warnings. PILOT retains Q32/64, the original four starts and numerical
two-point Jacobian/default1e-8 tolerances to match Appendix B; primary fits use
the independently validated analytic Jacobian. No truth
or structural scores select quadrature, weights, domain, start or result.
GEN-IID calibrates alpha with independent one-dimensional normal quadrature256,
before drawing iid U; GEN-CAL calls the historical generator unchanged.

Fairness: PE07-D and PE05-CAP4 share main b upper4. Original PE05 remains.
Historical MCEM retains its original positive pi floor and full probability
domain; RE3-LEGACYDOMAIN is a supplementary comparison using that same domain
[K*1e-8,K*(1-1e-8)] and an explicit separate ID. This supplementary floor is
not imposed on the main RE3/4 zero-capable estimators. PE00-D does not estimate b.
For shared fits, a_n is a population target in IID, while CAL's reference5 is
conditional by construction; report the distinction and conditional degrees.
Fitted degree-background averages do not estimate a Gaussian tau.

Seeds: master20261202031; D0 namespace30, smoke31, core IID100=32, IID300=320,
CAL=321, ODDS=322; streams0 for graph,100+method index for fit. Persist all
concrete seeds. New 320/321/322 are explicit subnamespaces of core32, avoiding
reuse between separately dispatched configs. No Python hash seeding.

G1 development screen: main unknown-strength comparisons use per-graph b MAE,
both weak/strong positives, plus null b MAE and model expected count separately.
Suggested noninferiority margin .05; graph-level paired bootstrap2000 fixed
seed and 95% intervals, descriptive multiplicity unadjusted. CI containing0
is not equivalence; require upper bound<.05 for noninferiority and a repeatable
≥10% relative MAE improvement in at least one positive. Null cannot be traded
for positives. Joint no-warning subsets are conditional sensitivity analyses.
No candidate-selection or confirmation claim from development. Failure stops
D2/D3; no automatic data-driven penalty/domain retuning.

Resource plan: 12 host logical/6 physical CPUs observed, 16GiB RAM, ~5.2GiB
available; process affinity unknown, no accelerator assumed. At most two study
processes, BLAS/OMP1 each. Fit-phase memory is process-tree RSS sampled every10ms,
including existing process residency, not an exact whole-run incremental peak;
before/after snapshots are separate. No OOM is inferred from a skipped budget.
No hidden resource stress test.

D2 confirmation, D3 background/structure/decisions, optional large gamma grids,
D4 large integration/MCMC and D5 real/count studies are not launched here.
Small D4 algebra references do not constitute a D4 performance study.
All prior E/R gates, source labels and results remain unchanged.

Scientific Agent Skills resource/critical-appraisal guidance is acknowledged
in the existing software references (literature_novelty.md); no fresh literature
originality audit is claimed in this development stage.
