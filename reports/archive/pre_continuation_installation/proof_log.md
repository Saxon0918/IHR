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
