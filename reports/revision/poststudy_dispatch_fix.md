# Post-study public-prior dispatch correction

Implemented after the research-evidence commit
`c3590f258057a54d6d78b50af6370a9410410822`, following explicit authorization.
This is an API correction, not another research experiment. Frozen study
evidence retains source SHA
`2b5ce0fd814d224f228aba08241c729b7aff6dc9212546187bfb7bbdff05b0a1`.

The revision dispatch previously forwarded `public_kappa3` as `prior_degree`,
which the historical fitter does not read. It now uses the native
`prior_expected_degree` field. The native background algorithm is unchanged.

The effective contract is:

- Only `public_kappa3` supplied: forward it as the native expected triple degree.
- Only `legacy_fit.prior_expected_degree` supplied: preserve it, including the
  native scalar, integer-keyed or string-keyed dictionary forms.
- Both supplied: their effective three-node expected degrees must agree;
  conflicting explicit declarations raise `ValueError` before fitting.
- Neither supplied: retain the historical default expected degree of 1.

Dictionary extraction follows the native order: integer key 3, then string
key "3", then its existing per-order default of 1. No alias is introduced for
the previously ineffective `prior_degree` spelling. PE01 keeps pi fixed;
PE03 uses the public degree for initialization and Beta-prior shapes while
continuing to learn pi. PE02's explicit Oracle `known_pi` remains a separate
input and may differ from the public prior mean.

The patch changes only `src/ihr/revision_experiments.py` and adds regression
coverage to `tests/test_revision_runner.py`. Ten added parameterized cases
cover real small-graph fits for PE01/PE03 × uniform/degree with nondefault
kappa3=2.5, matching explicit native settings, conflicting declarations,
native-only/default settings and the separate known-pi channel. Tests also
check actual initial pi, Beta shapes, fixed versus learned behavior and that
caller settings remain unchanged.

Targeted validation:

```text
PYTHONPATH=src /opt/anaconda3/bin/python -m pytest tests/test_revision_runner.py -q
23 passed in 3.68s
```

The patched working source SHA at this handoff is
`457ddcf143f611c0e5136c9a8478b96ac7b95941bf7c8b44939ae9ca8efe2586`.
Full regression is handed back to the parent agent. No Git commit, frozen
configuration edit, result rewrite or research rerun was performed here.
The completed studies used public degree 1 (the R1 overlay explicitly supplied
native degree 1), so this API correction does not retroactively change their
effective settings or justify relabeling their source version.
