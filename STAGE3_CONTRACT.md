# Third-stage implementation and evidence contract

Baseline main e02107ed9d5af8f72d40303b4b6388143abb66fe. Exact user protocol:
docs/stage3_protocol.md. All E and R source, configs, tests and outputs stay intact.
User requests implementation/experiments, preserving the existing main preference.
Build in /private/tmp/ihr-stage3-work; guarded delivery to user checkout after checks.

Initial scope: D0-1..4, exact conditional-null/cavity mathematical references,
60 historical development graphs for profile/score and pilot reproduction, new
50-graph D1 smoke. Only after G0 and numerical smoke audit run the low-cost
predeclared D1 core (200 IID,60 CAL estimates;180 ODDS statistics). No D2/D3
confirmation, structural performance, large cavity/MCMC, real-data D5 or optional
large-weight gamma matrix is automatically authorized by this scope.

Ownership:
- method_reading: pooled_moments.py, random_effects_generator.py, their tests.
- theory_reading: cavity_inference.py, conditional_null.py, their tests and theory audit.
- evaluation: stage3_diagnostics.py, tests/test_stage3_diagnostics.py; final analysis script.
- root: stage3_types.py, stage3_experiments.py, validation driver, config, CLI,
  information-isolation tests, provenance, preregistration, packaging and delivery.
Do not modify other owners' files without coordination. No research before source freeze.

SharedEstimate is a frozen dataclass in stage3_types.py, with n, alpha, tau,
kappa3, expected_dyad_degree, method_id, information_regime, diagnostics.
None means undefined/infeasible; alpha=-inf/+inf may be used internally for exact
zero/one background but exported with an explicit endpoint marker. No fabricated rho.
Generators return (Graph,Hypergraph,rho,pi,metadata), same tuple convention as R.
Use np.random.Generator, all independent seed streams recorded. Truth enters only
evaluation/explicit oracle diagnostics. Separate correct IID, calibrated historical
CAL and fixed-odds ODDS regimes. Pure statistics MC validation is separate from fits.

Every estimate preserves actual starts, residuals, quadrature order/error,
profile, Jacobian scaled singular values, weak/boundary/timeout/failure status.
Zero b/tau and zero background are explicitly compared; no positive lower floor.
No bootstrap row is a new graph. No estimated b or expected count is called actual FP.
Run/result indexes live under stage3_runs and reports/stage3 only; archive all raw
files losslessly with checksums. Source/config/tests freeze before studies.
