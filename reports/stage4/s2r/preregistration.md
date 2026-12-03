# S2r preregistration

Baseline: `fd0092c729a4bcbf7139e2ba618902ae90bda382`, original numerical source `06191bc53d66fcce2b90e73225bded773bae87d02393e0dd6ecaebdfd45f18f8`. The supplied protocol is preserved in `docs/stage4_s2r_protocol.md`.

R0 is a read-only audit of 360 historical graphs / 2520 old outputs. Modern canonical array recomputation has denominator 2160; B0 has a legacy schema and is N/A for new quality fields. No historical file is overwritten.

R1 compares the predeclared 16 noiseless technical population targets in `s2r_r1_validation.yaml`, both R-TRF and R-HYBRID, RE3/EXT3/EXT5, with frozen Oracle EXT5 weights also at four main anchors. Technical targets are never supplied as estimator starting points. Core tests, the complete old regression suite, the original full mathematical harness, and finite four-anchor accessibility evidence are retained. These are numerical tests, not statistical replicates.

Primary path selection is lexicographic: most joint-quality passes, most canonical KKT passes, fewest illegal outputs, then smaller median canonical objective on the identical technical targets, then lower median calls, then R-TRF for exact equality. No generated-parameter loss is consulted. The path and all source/configuration hashes are frozen after R1 and before any R2 execution or risk inspection.

Canonical Q128, fixed W, scales `(7,70,5,1000,1,1,5,5,5)`, theta box `[-8,5]×[0,6.25]×[0,min(4,K)]`, parameter scales `(1,1,1)`, KKT tolerance `1e-6`, boundary tolerance `1e-8`, and original objective tie tolerance `1e-10` remain. Old unpolished candidates remain eligible under the original center tie rule. A tied KKT-passing alternative is recorded but cannot replace the public selection rule. No global optimality claim is made.

R2 consists of exactly 60 old strong-positive graphs and six new primary fits each (360), with old B0 copied as a historical comparator. The first five per n form a smoke prefix included in these totals. Extra O5/O4 mechanisms on the first five per n: alternate numerical path, old-point-only polishing under both fixed 8s/75 and remaining-original-budget scopes, and independent public multistart L-BFGS-B REF (120s/1000 calls, Q128). They are separate fits and never deployment outputs. No Q256 production optimization is authorized; optional Q256 diagnostics are explicitly not run for this resource-limited iteration.

R2 gates: O5 ≥57/60 and ≥27/30 each n; O4 ≥54/60 and ≥27/30 each n; B1/N1/B3 ≥57/60 each. Joint quality requires legal Q128, KKT, complete original quadrature audit, no severe integration conflict, and measured budget compliance. Report strict positive wall overruns and a separately labeled 0.1s reporting tolerance; the primary joint-quality gate uses strict compliance. Risk alarms and conditional paired whole-graph bootstrap (2000 draws; seed 20261204092) follow protocol §9/12. All legal KKT failures contribute to risk, and missing outputs retain the planned denominator with public-box loss bounds.

Before any R1/R2 execution, the conservative generality requirement is fixed at ≥27/30 per n also for B1/N1/B3. Any material same-objective Q-worsening alarm pauses automatic admission pending explanation; it cannot be hidden by KKT pass counts. The ten-graph smoke prefix is fully checkpointed before dispatching the other fifty graphs, with no risk-based expansion. Missing-output method differences retain per-graph best/worst box-loss endpoints. Old B0 is exported separately with legacy quality N/A and remains a paired risk comparator.

If R2 fails, R3–R5 are not run. If R2 supports continuation, R3/R4/R5 retain the protocol's exact matrices and gates and require immutable admission manifests. No DEV600, full bank, S2e or S3–S6 is run. Fresh R5 seeds remain unused until R1–R4 support admission. Historic repeats are never described as independent confirmation.

Source archives include failed test/development evidence. Changes before the formal R1 freeze are engineering development, and changes after any R2 execution require a new version with failed R2 preserved. The old Gate C remains unchanged.
