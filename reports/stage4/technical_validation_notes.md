# Pre-freeze implementation checks

These are technical checks before source freeze, not research runs or independent experimental samples. Failures are retained here so that the final passing test count does not hide development corrections.

1. Seed replay exposed an internal edge-list ordering discrepancy between an L-step runtime chain and repeated one-step public calls. The runtime kernel now maintains canonical edge order. This preserves its uniform proposal law and makes replay exact; a regression test covers it.
2. A root reference test failed the identity between the fixed-candidate true event and the all-candidate true marked average. The reference had indexed the local event by the D state instead of the projected G state. It now evaluates the event on D OR projection(Z), independently of the tested moment formulas. Empty/complete and local marked identities guard this reference.
3. Endpoint tests exposed a harmless but avoidable 0 times infinity warning in the absence derivative at saturated background. Analytic endpoint handling was corrected and warning-as-error tests were used.

Original probability definitions and tolerances were not changed to address these failures. Any later research failure is stored in its immutable source/config run directory and included in the results registry.

Before freeze or historical moment computation, cross-review caught incorrect draft information-set indices. They were corrected to protocol section 13: ABS3=(mu,A10,t), EXT3=(mu,A10,C), EXT5=(mu,A10,A30,t,C). No study data had been produced under the erroneous draft sets.
