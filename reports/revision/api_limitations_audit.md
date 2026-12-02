# Public-strength configuration dispatch audit

Date: 2026-12-02. This report records an API issue found by read-only inspection
while preparing the separately authorized R1 MCEM overlay. The research source,
tests, configurations, completed study artifacts, and manifests were not
modified for this audit.

## Finding

In the frozen revision dispatcher, the historical PE01/PE02/PE03 branch of
`estimate_parameters` translates the advertised public setting using

```python
fit.setdefault("prior_degree", float(config.get("public_kappa3", 1)))
```

The native `background._public_prior` instead reads

```python
degrees = config.get("prior_expected_degree", 1.0)
```

It does not read `prior_degree`. Consequently a nondefault top-level
`public_kappa3` is silently ineffective unless an effective native setting is
also supplied in `legacy_fit`. The native default expected triple degree is
one.

For PE01 this can change the actual fixed triple prior relative to the public
configuration the caller intended. For PE03 it can change both the starting
prior and the Beta-prior shapes used to learn pi. PE02 supplies a separate
explicit known-pi argument; that explicit probability has its own path and is
not evidence that the unused public-strength key works.

This is a dispatch/configuration correctness issue. It is not evidence that
truth was passed to a graph-only estimator.

## Minimal deterministic check

The following invokes only the native prior-construction helper. It generates
no graph, fits no estimator, and runs no research experiment:

```python
from math import comb
from ihr.background import _public_prior

for config in (
    {"prior_degree": 2.0},
    {"prior_expected_degree": 2.0},
    {},
):
    probabilities, shapes = _public_prior(100, 3, config)
    print(probabilities[3] * comb(99, 2), shapes[3])
```

Observed effective expected triple degrees, up to floating-point rounding:

| Native configuration | Effective kappa3 | Beta shapes, scale=1 |
|---|---:|---:|
| `prior_degree: 2` | 1 | (1, 4850) |
| `prior_expected_degree: 2` | 2 | (2, 4849) |
| no public prior key | 1 | (1, 4850) |

At n=100 the corresponding probabilities are 1/4851 and 2/4851, respectively.

## Impact on the frozen study

The current revision research configurations use public kappa3=1. This equals
the native default, so the key mismatch does **not** change the parameters
actually requested for the already executed study. It is not a reason to
relabel or rewrite the completed numerical results.

The R1 overlay is explicitly a fixed-public-kappa3=1 PE01 comparison. Its
reports-only configuration should set the effective native
`legacy_fit.prior_expected_degree` explicitly and record/assert the actual
returned prior. In the existing positive R1 conditions, public kappa3=1 also
matches the generating strength. That prior-matched condition must remain
visible; it is not fully unknown-strength estimation.

This report establishes the configuration mismatch and the default-one impact
assessment. It does not claim that a nondefault end-to-end fit was run, or
that arbitrary public-strength configurations were validated.

## Required delivery treatment

The root has scheduled a separate **post-study compatibility patch**, after
the study/overlay and original research artifacts have been preserved. This
audit does not implement or claim completion of that patch.

The compatibility patch should map the public setting to the effective native
key, define how conflicting public/native settings are handled, and add
nondefault-strength coverage plus a default-one behavior comparison. An
explicit error on an inconsistent configuration is preferable to recording
one strength while silently executing another.

The original research bundle at commit `97ad2ad5e16256049821db1ac096683b4d1baf25`
and frozen source SHA-256
`2b5ce0fd814d224f228aba08241c729b7aff6dc9212546187bfb7bbdff05b0a1`
must remain identifiable. Any compatibility patch receives its own source
identity and validation record. The release report must distinguish released
code from the source that generated the original study, and must not imply
that the old research batch was executed under the later patched source.

No original manifest, source bundle, or negative result should be overwritten
to conceal that version distinction.
