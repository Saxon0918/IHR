# Mathematical contract and verification log

This log separates derivation, finite exhaustive validation, Monte Carlo checks
and research claims. Executable tests do not establish novelty or asymptotic theorems.

| Proposition | Conditions preserved in code | Verification |
|---|---|---|
| T1 | OR projection, simple unordered edges; equivalent structures | n=3 complete fiber size 9; weighted counterexample; same-G equal-prior test |
| T2 | D independent of higher Z given parameters | Full n=4 joint enumeration, hidden expectation, Oracle risk and correlated exact ceiling |
| T3 | Positive fixed c2,c3, -1<delta2,delta3<1 | Analytic region function; finite E1 trends; no sufficiency claim when sum<0 |
| T4 | Independent candidates, maximum size 3 | Full n=4 expectation; explicit L=4 failure counterexample |
| T5 | Every observed triangle plus residual dyads | Every n=4 state has FN3=0 and FP2=0; finite risk union bound |
| T6 | Conditional on fixed heterogeneous parameters | Both n=4 appendix distributions; do not replace products with average rho |
| T7 | Coordinate-specific Oracle knows all other higher variables | Joint enumeration risk comparison, 8 masks, local posterior odds |
| T8 | Independent priors, single larger-edge containment | n=4,L=4 exhaustive containment and risk; no general threshold extrapolation |

Posterior implementation marginalizes D exactly. F counts each covered pair once;
full log evidence restores absent-candidate and nonedge constants. Component
factorization is conditional on shared parameters. Fixed-parameter MAP, joint MAP,
and marginal Hamming decisions remain separate. Gibbs diagnostics cannot prove mixing.

Boundary implementation: exact calculations use full log probabilities to avoid
infinity subtraction. Hard-zero large components are rejected rather than given
an unjustified irreducible Gibbs chain. With truncated candidates, evidence is
not reported as the full model evidence.

Unknown-background model uses all dyads, ridge penalties, centered node effects,
a fixed observed-graph partition and identifiable block representation. The
MCEM stopping condition is an engineering criterion. Scores use plug-in
parameters, so complete Bayesian calibration is not guaranteed.

## 2026-12-02 — continuation verification

The frozen continuation source is commit
`8ae9879cf3163971f28db1fd40fd4a5c33e3db88`, source SHA256
`592d2c2113d19e59dc484bb7694dd4014aa274ac0c539a556bd388c392eb7615`.
Current E0 passes 153 tests and reruns the same 18-by-500 Monte Carlo
formula-check design used in phase 1. The 9,000 networks are reused checks,
not a new independent research sample. The prior E0 remains archived.

The optional compiled Gibbs kernel preserves the conditional probabilities,
random-number stream, trajectory and saved outputs in Python/Numba comparison
tests. This validates the accelerator against the implemented sampler; it does
not prove mixing or a performance advantage on research datasets. MCEM inner
draws and final inference are separate calls, and saved parameter digests
identify the parameters used for final probabilities. Fit convergence and
sampling quality remain separate diagnostic questions.

For noisy L=3 graphs beyond the small exact universe, wedge candidates define
an explicit restricted posterior. Missing true triples receive FN/default-zero
scores in full-universe evaluation. Its restricted normalizer is not the full
model evidence. Zero sampled frequency does not remove an enumerated candidate
from the support audit.

Continuation comparisons reuse the original E3 graphs, with hash-based pairing;
they cannot establish independent replication. The real event datasets do not
satisfy the synthetic independent-generator assumptions by declaration, so no
synthetic T2/T7 numerical bound is transferred to them. In-sample background
logloss against D is descriptive and is not an Oracle risk lower bound or a
held-out generalization error. Empirical findings and resource coverage belong
in reports/continuation_report.md and its linked saved-results audits.

## Revision mathematical references — 2026-12-02

New automated references cover moments, C1 eight patterns, direct/fast CL,
gradients, latent-state evidence/posteriors, matched exact EM, conditional odds,
TV/component bounds, attainable posterior maxima, and joint Expected-F1. R0
uses nine full-H parameter settings (four n3, four n4, one n5); the n5 check
enumerates 2^20 states and only four conditional observed graphs. Full EM
20/50 development/confirmation and the complete isolation matrix are not
claimed. Critical formula checks passed; R0 overall coverage remains partial.

Uniform interior unpenalized MOM-triangle and triad CL share a unique global
optimum, also for positive weighted edge/triad objectives. The proof, clipping
exceptions and boundary treatment are in reports/revision/
uniform_mom_cl_equivalence.md. This is not full-G likelihood sufficiency or a
novelty proof. At pi=0, LT=(n-2)LE, so zero-strength degree triad CL with the same
ridge reduces to the naive background objective; this does not prove universal
impossibility of estimating shared strength under degree heterogeneity.

No genuine perturbation-bound violation was found. Global and candidate-weighted
component bounds are often nearly vacuous. Main marginal Monte Carlo error and
warnings in sparse auxiliary joint samples remain distinct limitations. Exact
Expected-F1 implementation has small-set exhaustive checks; R4 experiments and
count-information R7 experiments have not been performed. Study source 2b5ce0fd
and later release source must be kept distinct in verification artifacts.

Release verification adds 10 prior-dispatch regression cases, for 294 passing
tests. Nondefault expected degrees now reach native initialization and Beta
shapes; explicitly conflicting public/native declarations are rejected.
Default-one frozen/release function fits agree on all four PE01/PE03 U/D
combinations. This is technical compatibility, not another research sample.

## Stage3 independent references and calibration proof — 2026-12-02

New source081d6349 passes377 tests incl all294 prior release tests. Six n3/n4
full U/D/Z settings,28 numerical checks and216 old-objective combinations pass.
1000 independent formula-validation graphs give20 moment means with recorded
SE/approximate Bonferroni-t intervals; all include their analytic values. This
simulation does not certify a general CLT or coverage theorem. Eq19--21 use
unobserved internal positions, preserve other Z and covered dyads, and integrate
the whole graph rather than incorrectly factor random-effect components.

Historical60 profiles have480 fixed-strength points with same original penalty;
all are best-found grid maximized at b0. Boundary SE+SD is negative in all
condition means, but local derivative/grid evidence is not a global theorem.
Profile nuisance optimizer success cannot certify full joint stationarity;
final moment fits check the feasible projected gradient and tau² boundary.

reports/stage3/sparse_calibration_lemma.md gives a cross-reviewed complete
restricted argument: IID/CAL calibrated odds roots converge to a; sample sums
with finite E W² bound conditional false-triangle expectation in probability;
conditional Markov yields F=OP1. Together T=Ntrue+F and binomial triple variance
give positive b triangle-rate OP(n^-1/2), null OP(n^-1). For CAL, no uniform
unconditional EF=O1 is inferred. The proof does not supply empirical f2 LLN/CLT,
finite-n global Gaussian moment identification or structural recovery guarantees.
