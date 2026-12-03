# F5_s2c_oracle_saved_fit_statuses

Scope: historical S1 EVAL reuse / Oracle mechanism.

Each cell reports the count and full planned denominator for exactly the saved fit_status; no status is discarded or relabelled as success. The common colour scale is a fraction from zero to one. Finite legal returns can still have kkt_not_satisfied or weakly_identified statuses, and those returns remain in the full-pipeline risks and distributions. Each method shares graph units with the other methods; these counts are not additional independent graphs.

The accompanying CSV retains missing values and warnings. No new fit, simulation or bootstrap is performed by this script.

B0 uses the unchanged historical status schema. Its zero count of the saved label kkt_not_satisfied does not mean that it passed the new independent KKT diagnostic; new-format B0 KKT and Q128 pass counts are unavailable and must be reported as N/A.
