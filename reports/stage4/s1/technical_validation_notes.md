# Pre-freeze technical development notes

These checks are implementation fixtures, not new research graphs. Original supplied S1 protocol and old S0 evidence are preserved.

- The weighted triangle kernel now uses the original stable logmissing, avoiding loss of a positive rho at alpha=-40. Independent homogeneous formulas and the old stable C0 implementation agree in relative error tests. No statistic definition was changed.
- One initial regression assertion compared a theoretically zero tau derivative against a legacy quadrature residual around2e-67 using zero absolute tolerance. The assertion now checks alpha/b relatively and the new uniform tau derivative exactly zero; numerical tolerances for nonzero derivatives were not relaxed.
- Independent algebra identified three protocol refinements before simulation: corrected independent-stratum covariance remains PSD, b-specific tail laws cannot be reused unweighted, and the estimated covariance right derivative needs independent-mean outer-product noise correction. The full audit and independent latent-state tests cover them.
- Synthetic matrix/handwritten graph tests verify calibration-only fitting, whole-graph shared bootstrap, exact source hashes, compressed record tamper detection, predeclared prefixes, true-count API separation, conditional S1e and boundary reuse. Synthetic fixtures are not counted as independent study observations.

Any failure after source freeze is preserved under its immutable source/config run ID and results registry, separately from these development notes.
