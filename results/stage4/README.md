# Stage4 S0 lossless evidence

Two closed S0 runs, 1347 raw files (37,829,321 bytes), archived with per-file SHA256. Study source:
`9d0b06e1688d5ecedd82658e209693c6e81194aa4258d8d549033d64e669187c`.

From the repository root:

```bash
python results/restore_results.py --manifest results/stage4/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/stage4/archive_manifest.json
```

Restore before invoking Stage4 resume commands in a fresh clone. Registered missing raw runs are not silently recomputed or appended under duplicate identities. Existing different files are never overwritten by the restorer. The raw tree contains frozen source/config/environment, every marked-state validation, finite-pool kernels/ranks, copied original graph/truth/generator bytes, per-graph candidates and labels for evaluation, group covariance/Jacobian/rank/weights and complete paired whole-graph bootstrap indices.

Historical260 graphs are reused development diagnostics, not new confirmation. No S1–S6 performance sample was generated. Truth annotations appear only in explicit evaluation files and Oracle references; observed graph summaries have no truth input.

Pre-freeze technical outputs, including documented development corrections, are separately retained as `reports/stage4/technical_*.json.gz`; they are not counted as research samples. Stage1–3 archives and reports remain unchanged.
