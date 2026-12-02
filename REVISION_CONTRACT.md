# Revision development ownership and scope

Baseline is main bbf28e4f160963659771ebce36531c25ecca0f73. Preserve historical results and APIs.
Protocol is docs/revision_protocol.md (exact original bytes); corrections go in a separate audit.
Current authorized delivery: Phase A/B smoke, R0 validation, R1 controlled development diagnostics,
core R2 uniform and representative degree/Oracle-D development. No R3 confirmation or R4–R7
performance runs before the prescribed stage report. No new project branch; independent commits on main.

Shared ParameterEstimate is defined in src/ihr/revision_types.py:
n, method_id, rho (scalar or all-pair dict), pi (float or None), information_regime,
parameters and diagnostics. kappa3 property is derived from pi. All public methods consume
Graph/public configuration only; known_pi/oracle data are explicit separate arguments and regimes.

Ownership:
- method_reading: composite_likelihood.py and tests/test_revision_composite.py.
- theory_reading: moment_estimation.py, parameter_sensitivity.py, posterior_decision.py and their tests.
- evaluation: revision_validation.py, revision_em.py and tests/test_revision_validation.py/test_revision_em.py.
- root: revision_types.py, revision_experiments.py, revision inference adapter if needed, CLI,
  configs/revision, provenance, documentation, reporting, installation.

Required common diagnostics: status, converged, convergence_reason, wall_seconds,
objective_type/objective_scale, boundary flags, information regime, actual initialization values/seeds.
Use np.random.Generator; don't read truth in ordinary estimators. Fixed pi=0 is a true null;
retain historical positive-floor baselines with distinct IDs. No test-derived hyperparameters.

Agent edits stay within ownership. Do not modify old inference/background/evaluation/data/provenance
modules without coordinating with root. No study runs before the code/config source freeze.
