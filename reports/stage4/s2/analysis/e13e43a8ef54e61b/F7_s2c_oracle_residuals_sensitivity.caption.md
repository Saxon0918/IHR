# F7_s2c_oracle_residuals_sensitivity

Scope: historical S1 EVAL reuse / Oracle mechanism.

Residuals are taken only from a saved candidate exactly matching the returned theta; no population moment or objective is re-evaluated. Each method uses its own declared moment order, which remains in the table. Objectives with different W are not compared. Near-optimal b spans cover saved evaluated candidates only. They are numerical sensitivity ranges, not confidence intervals, a continuous feasible hull or a global optimum certificate. Undefined residuals/spans and all fit statuses remain in CSV.

The accompanying CSV retains missing values and warnings. No new fit, simulation or bootstrap is performed by this script.
