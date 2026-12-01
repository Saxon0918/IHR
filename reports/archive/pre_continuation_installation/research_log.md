# IHR research log

## 2026-12-02 — implementation and initial verification

Protocol: docs/research_protocol.md, original v1.0 dated 2026-12-01.
Project destination: user-created IHR repository. Development and verification
are staged before installation, preserving the existing Git and PyCharm state.

The code implements independent Bernoulli 2/3 generation, exact mathematical
validation, fixed-parameter posterior inference, regularized empirical Bayes,
graph-only/Oracle separation, strict set metrics, and versioned E0--E6 runners.
Formal large-grid studies, unknown-community joint posterior sampling and full
Bayesian parameter integration are not claimed as completed experiments.

Initial independent modules passed their own tests. Cross-module review found
and repaired: noise metadata containing true projected edges; missing score-order
availability; resume without input-content validation; failure records omitted
from decision-group denominators; stale gates; and Oracle gate method seeds
overwriting one another. All have targeted regression tests.

Actual verification, experiment scope and decisions are appended below after
execution. Test fixtures are not research datasets or performance results.

### Executed E0

- Source snapshot commit: `072dfaa3e73e11240369d701f1c73530f6779eb0`.
- Source SHA256: `a7ce9c84cdb5b00a1f7a47b495b2812c95bc73bdf37fe55b6884431a6b40b746`.
- 120 tests passed; one third-party fontTools deprecation warning.
- 18 probability groups, 500 independent networks each, 9000 networks total;
  54 hidden/false/Oracle-risk metric rows. Maximum absolute standardized
  difference 3.8549139849; no 6-SE investigation flag. These are finite MC checks.
- E0 total wall time 41.74 seconds, including 14.35 seconds of pytest.
- Both appendix parameter groups reproduced to the declared exact tolerances.
- Wheel packaging and a separate target-directory installation/import/CLI smoke
  succeeded. No system interpreter packages were changed for IHR itself.

### Executed non-independent stress smoke

The separately declared `reports/e2_mismatch_actual.yaml` fixes n=100,
m2=100,m3=30,strength=.5, four S1--S4 generators and 10 networks each.
Public uniform rho=.02 and prior expected degree=1 were fixed before execution;
they are not fitted using test labels or interpreted as true parameters of the
fixed-count generator. All failures and MCMC quality warnings remain in raw logs.
See `reports/e2_mismatch_report.md` for the actual findings, including weaker
performance of the uniform posterior in high-overlap cases.
