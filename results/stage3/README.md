# Stage3 raw results

Closed bounded D0/D1 runs; warnings/failures are retained. Run count and actual scope are in the manifest.

```bash
python results/restore_results.py --manifest results/stage3/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/stage3/archive_manifest.json
```

Prior E/R archives are separate and unchanged.
