# F5_s2c_oracle_coverage_fallback

Scope: historical S1 EVAL reuse / Oracle mechanism.

Every method is evaluated on its own full planned set of graph units, with one row per graph/method. Methods share the same graph units and are paired, not independent replications. B3 in DEV reuses the actual N2 pilot without a new fit or new graph. Fallback is the runner's recorded transition, and legal_without_recorded_fallback is distinct from solver-quality success. All status counts and paused candidates remain in CSV.

The accompanying CSV retains missing values and warnings. No new fit, simulation or bootstrap is performed by this script.
