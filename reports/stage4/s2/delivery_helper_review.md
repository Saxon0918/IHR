# Read-only review of S2 delivery helpers

Review date: 2026-12-03, Asia/Shanghai. No archive, restore, installation apply, fit, simulation or target write was executed in this review. The only new file is this report. The running C evidence must first be closed by its controller.

Reviewed file SHA256 values:

| File | SHA256 |
| --- | --- |
| `reports/stage4/s2/archive_s2.py` | `fed9261b2dca9277b8d56e4af6a62ab014cdfe8537769f3ffa8fed5b80307f5e` |
| `reports/stage4/s2/install_s2.py` | `e25726b22b19522c48d88669e09112dc062cb27e3e52fad35622ec66d8787274` |
| Existing `results/restore_results.py` dependency | `40a8829384e9f2410f711ec29a66c61ca72a61277a9eefe10436ca9f79f44b7e` |

Line references below identify these reviewed versions. Changes to a helper require a fresh review of the changed functions; they do not require relabelling the frozen generating numerical source.

## Resolution addendum after helper corrections

The findings below are preserved as the historical first review. They have now been corrected in the reviewed helper code; they are not remaining delivery blockers. Current `archive_s2.py` SHA256 is `5bb2e452e8afe10dc8a7371006e53d33945430176af519321c0b5111fa95deec`; current `install_s2.py` SHA256 is `5f87e0445c371875aa2a158e44c098c6378c965a8c691dc5847cb827510e0676`.

- The installer now requires one final analysis, current source/closed phase/registry bindings, all closed-run manifest/index inputs including old failed A, identical analysis/figure input inventories checked against current bytes, mandatory report and final-output hashes, and complete figure-ID visual review. Drafts, omitted output files and altered bytes are rejected.
- Independent synthetic testing exposed five further guard gaps during this correction: an analysis directory symlink escaping the source; an indexed image omitted from figure IDs and visual review; duplicate output-list paths silently collapsed to a dictionary; missing figure input inventory; and stale figure input hashes. The controller corrected these too. The current function checks source-root path ancestry before reading analysis outputs, rejects duplicate inventory rows, requires exactly the PNG/PDF files of declared reviewed figures, and verifies the two input inventories agree.
- Existing-archive preflight now reads and verifies each saved compressed part, independently measures its decompressed tar-stream bytes and enforces the exclusive 48MiB contract. It then uses member-by-member `--verify-only` verification, which restores zero files. The installer independently measures the gzip tar stream as well. `apply_installation` now checks both checkout branch names before local fetch and again before ff-only merge.

The archive/member/size/branch fault fixtures passed 19/19 checks, with 12 original synthetic raw files unchanged and zero restored files. The reproducible script is `verify_delivery_archive_guards.py`. Its only migration change from the executed temporary script is portable root discovery through `__file__.parents[3]`; this exact single-line equivalence is recorded in `delivery_archive_guard_script_portability.json`. No archive checks were rerun just because the unrelated final-analysis guard changed.

The independent analysis guard fixture script is `verify_delivery_analysis_guards.py`. Normal ABC plus old failed-A provenance passed; omissions, draft states, partial/missing visual IDs/count, missing delivery binding, inventory/hash tampering and path escapes were tested using independent temporary fixtures. Earlier failure evidence remains immutable:

- `delivery_analysis_guard_attempts/20261203T142057861608Z_ecbf623b8068.json`: 32/35 passed, three identified gaps.
- `delivery_analysis_guard_attempts/20261203T142139198430Z_ecbf623b8068.json`: 32/37 passed, the additional two figure-input gaps identified.
- `delivery_analysis_guard_attempts/20261203T142514606510Z_35345fc05999.json`: 37/37 passed after correction; SHA256 `049ab0e35072738c2f17af14a0fd5a15c1a78f3af61284d16f5023e002211234`.

The last attempt's recorded helper and fixture-script hashes match the current files. The tested `verify_analysis` function SHA256 is `35345fc05999f616bd5d8eab111685862ae572d3872fe67ef92e391798598132`. I read the final patch and confirmed it addresses the observed fixture failures. No further checks were added after this successful closeout. These are delivery-guard checks, not visual-quality review, scientific fitting or statistical validation; no real study archive, restore, target installation or target write occurred in this review.

## Findings to resolve before claiming a fully reviewed delivery

### P1 — Final analysis checks do not bind final scope or complete visual review

`install_s2.py:128`–`166` discovers `analysis/*/output_manifest.json`, verifies the files named by each manifest, and requires a separate visual record with `status=reviewed` and at least one reviewed figure. It does not require an analysis source SHA, final/non-draft status, or coverage of the actual closed B/C/DEV runs being delivered. The `output_manifest_sha256` in the visual record is optional (`158`), and entries in the delivery review's analysis-hash mapping are checked only if present (`161`–`163`). It does not require that the reviewed figure IDs equal all exported figure IDs.

Consequently, a correctly hashed but old A-only analysis with one reviewed plot can satisfy these checks even when B/C evidence is also being delivered. This is a completeness/provenance gap in the helper guard, not a claim that the current controller has selected such an analysis. A draft exported by `analyze_s2.py` currently produces `analysis_manifest.json` and `figure_manifest.json`, with explicit pending visual review; it does not itself produce the helper's `output_manifest.json`. The finalization step must create the concrete final manifest, and the helper should validate its declared scope instead of merely treating any file with that name as final.

Recommended required fields/checks:

- Require an explicit final analysis status and the same frozen numerical source SHA as the delivery.
- Require an exact list of selected closed run IDs and their index/manifest hashes, with all applicable closed non-A phases covered. Preserve failed A history explicitly. An unexecuted D/E phase can be marked unexecuted, but must not be replaced by a different phase's performance result.
- Require the final output-manifest hash both in the visual review and in the delivery-review mapping; require mapping coverage, not optional membership.
- Require every exported figure ID to appear in `reviewed_figure_ids` (or an equally explicit complete per-figure record), with no duplicates or unknown IDs. Do not use the number of PNG/PDF files as a substitute for the number of figures.
- Require all image/data/caption/alt outputs promised by the final figure manifest to be covered by the hashed output file inventory. The output inventory can explicitly exclude itself and the review record to avoid circular hashing.

The final report hash also remains optional in `preflight` (`285`–`289`). Make `review.report_sha256` required and equal to the concrete `development_report.md` hash, so reviewed delivery metadata always binds the actual delivered report.

### P2 — Apply rechecks HEAD and cleanliness, but not the main branch name

`preflight` requires both checkouts to be on `main` (`175`–`179`). Immediately before fetching/merging, `apply_installation` repeats the HEAD and cleanliness checks (`305`–`315`) but omits the branch-name check. A branch can be switched to another clean branch at the same commit between the checks; HEAD equality still holds and ff-only would then advance that branch rather than the promised main.

Recheck `git branch --show-current == main` for both source and target immediately before the local fetch and, conservatively, before merge. This is a narrow guard correction. It does not require creating a branch or touching target changes.

### P2 — Existing-archive preflight does not read archive parts; installer trusts recorded tar-stream size

Fresh `archive_s2.py` construction measures the actual decompressed tar stream and compressed part size (`181`–`187`), which is good. Its existing-archive `--preflight` branch (`134`–`154`) verifies the file-index hash and originals but skips the archive-byte verification subprocess when `preflight=True`. It can therefore report `preflight_passed` for an existing snapshot whose compressed part was subsequently removed or corrupted. The later non-preflight archive call and install helper do read the parts, so this gap does not silently bypass the final install verification.

Use a read-only archive verification in the existing preflight path as well; `restore_results.py --verify-only` is already a read-only dependency. Also check the strict compressed and actual decompressed tar-stream limits there. `install_s2.verify_archive` currently verifies compressed bytes and member contents but compares the saved `tar_stream_bytes` metadata to the limit (`101`–`103`) without independently measuring the stream length. A simple streaming gzip byte count can verify that recorded value and the actual `<48MiB` constraint. This protects the declared part-size contract without extracting or mutating target files.

## Positive checks and intended behavior

### Registered failed and partial attempts are retained

`archive_s2.py:56`–`79` accepts only closed a–d scope records with completed/failed/partial status, checks registry equality with each run manifest, checks the artifact-index hash, and requires equality between actual files and indexed files. `archive:123`–`131` iterates every registry entry in registry chronology without selecting only completed/current-source runs. Run manifests and indexes are included in each archive too. The archive manifest stores the complete closed-run registry and all original per-file hashes and sizes.

The installation preflight independently requires archive registry-hash/equality (`install_s2.py:252`–`256`) and exact original-file coverage, so a historical registered failed A cannot be omitted just because the current source passed A. A negative or partial C outcome is a legitimate deliverable. The helper intentionally does not demand a positive statistical gate before preserving or installing negative evidence.

`reject_unclosed` refuses any registered/unregistered run found through its `config.json` whose closed manifest is absent, or whose run ID is unregistered (`archive_s2.py:82`–`90`). Every normal current controller writes `config.json` before study work, so it detects the running C directory. A future hardening could inventory all manifest/run-directory evidence as well as configs, so an orphan closed directory missing its config is not invisible; that is not an omission observed in the current normal run layout.

### Archive paths, contents and part sizes

`safe` rejects absolute paths, parent traversal, empty paths, paths resolving outside the root and symlink ancestors (`archive_s2.py:40`–`53`, `install_s2.py:50`–`63`). Every indexed original and archived member uses these checks. Tar creation constructs regular-file `TarInfo` records explicitly, normalizes metadata and uses deterministic gzip timestamps. Files are hashed before and after being read (`archive_s2.py:173`–`180`). Compressed parts and the index use exclusive creation; a nonempty partial output directory is preserved and refused rather than overwritten (`162`–`171`, `193`–`196`).

Chunk calculation uses 47MiB nominal tar capacity, below the exclusive 48MiB final cap, and counts tar headers/padding. The actual tar stream and compressed size are then checked before manifest completion. A single oversized original raises rather than producing an illegal part (`101`–`115`). The registry is hashed again and unclosed work is checked again before the final manifest (`197`–`208`). A previously completed archive with a changed registry is refused, requiring an explicit preserved new snapshot rather than overwriting it (`134`–`137`).

`install_s2.verify_archive` reads every tar member, refuses nonregular/unknown/duplicate/wrong-part members, checks size and SHA256 and requires full index coverage (`84`–`124`). The existing restore utility also refuses an existing destination whose content differs before restoring any file (`results/restore_results.py:43`–`47`), verifies streamed member content before atomically replacing its newly created temporary output, and never uses broad `extractall` (`49`–`76`).

### Local main delivery and historical protection

The preflight requires an explicit reviewed 40-hex source commit, source and target main checkouts clean, exact target baseline, and baseline ancestry in the source (`install_s2.py:169`–`180`). The allowed historical tracked edits are only `.gitignore`, README, packaging version/metadata and CLI wiring; every other old tracked path must have unchanged bytes (`181`–`189`). New tracked-path conflicts are refused (`190`–`193`). Every S2 raw destination conflict is separately refused, including ignored raw paths (`257`–`265`). Every S1 raw file from its immutable index must already exist with its expected hash (`266`–`278`); the script does not re-restore S1.

The apply path uses only a local no-tags fetch followed by `merge --ff-only`; it verifies the fetched commit equals the reviewed source commit (`312`–`315`). It does not reset, stash, delete, commit, force-push or invoke a remote push. On target verification failure it preserves the changed target and records failure rather than performing an unreviewed rollback (`356`–`361`). The branch recheck finding above should still be fixed before apply.

### Full regression and installation evidence

Preflight verifies the frozen source/test/config hashes, passing zero-skip regression summary, JUnit counts and log hashes; it also computes the current source enumeration, so a new source/test/config omitted from the old saved map cannot borrow its test evidence (`194`–`227`). Exactly one same-source completed passing A is required, while older failed A remains archived (`234`–`251`).

After installation, the script restores only S2, runs the complete pytest suite under the same interpreter and verifies its tests/failures/errors/skips exactly equal the frozen counts, checks both CLI help routes, verifies raw run evidence and the numerical source hash, then rehashes all protected historical tracked and S1 raw files (`331`–`347`). The success manifest binds installation logs by SHA256 and records target HEAD; failure evidence records the exception and no-rollback status (`348`–`361`). These are useful checks and should be retained. Runtime success still needs actual execution by the controller after final artifacts and closed C exist; this review has not executed them or claimed them passed.

## Closeout requirement

Resolve the helper guard findings, finish and close C, finalize the report/analysis/complete visual review, then review one concrete source commit. Perform a read-only preflight before requesting/running the approved target installation command. The current running C directory and draft plots are not a completed deliverable. Any helper revision should retain these archived original-source identifiers and must not change the numerical source hash that generated A–C.
