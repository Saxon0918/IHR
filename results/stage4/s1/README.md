# S1 lossless research evidence

Five closed study phases, source `50226171b08d7f69e84725069aabb64b6c122ab86a0f893ff1a0d86027a17f6e` (IHR0.6.0). Release0.6.1 fixes registration/metadata and is validated separately. It does not rewrite the study source or data.

```bash
python results/restore_results.py --manifest results/stage4/s1/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/stage4/s1/archive_manifest.json
```

20,665 regular project-relative files, 154,591,877 raw bytes; per-file SHA256 and chunked tar.gz checksums. Compressed graph/latent originals, moments/N3/roles/seeds, frozen weights, all calibration/evaluation bootstrap, independent fixed-k libraries, b-specific complete tails, old RE3 fits and all warnings are retained. Existing different files are refused, never overwritten.

The19,300 generated units include5300 conditional-stratum graphs; they are not19,300 iid performance repetitions. Core EVAL graphs reused in boundary/Oracle diagnostics are counted once. No S2–S6 experiment was performed.

For an exact rerun use the original study commit and freeze; new source hashes get new run IDs. Restore registered originals before resuming cached runs. Study test evidence is in reports/stage4/s1/study_source_* and corresponding study logs; current release validation is in source_*.
