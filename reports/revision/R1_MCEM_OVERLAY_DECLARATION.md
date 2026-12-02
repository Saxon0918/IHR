# Additional R1 MCEM overlay: declaration before execution

This necessary development diagnostic was proposed **after inspection of the
original R1 controlled-perturbation diagnostics**. It is not preregistered
confirmation. No existing result, frozen source, test, configuration or gate is
changed. The YAML and standalone runner in this directory are separately
hashed; the frozen source hash alone does not identify this additional script.

The source is the completed R1 run
`revision_runs/r1/b3ecb676cf20/2b5ce0fd814d`: the exact saved 40 H/G instances,
two scenarios with 20 independent networks each. Every input and reference
artifact is verified against the original run index and the declared manifest,
index and configuration SHA256. Graphs are loaded, never regenerated.

The two methods are historical PE01-U and PE01-D. Each uses the fixed public
expected triple degree kappa3=1. This happens to match the generating prior in
this particular batch. Results therefore describe a prior-matched positive
condition, not unknown-pi estimation. The runner supplies the effective native
`legacy_fit.prior_expected_degree=1` explicitly and checks both the returned pi
and diagnostics.pi_initial; the frozen dispatcher's `prior_degree` compatibility
issue is not silently patched. This effective setting equals the historical
default already used in this batch.

Fit settings reuse the bounded historical MCEM development settings: ridge 1,
20 outer iterations, 3 consecutive changes below .001, the no_high/greedy/prior
starts, a shared 60-second internal fit budget, and its own reserved final
inference. The fit watchdog is 90 seconds. Algorithm seeds use the original
master seed and stage/scenario/replicate, stream 100+j, in the new namespace 31.
No fit receives truth, true rho, true pi, or oracle dyads.

After each fit a **separate fresh posterior** uses that estimate's rho/pi, the
exact original R1 inference configuration and original reference inference
seed (namespace 12, stream 90). The watchdog remains the original 120 seconds.
The complete candidate universe and order must equal the saved reference.
Decisions use the frozen revision rule p > .5; the original R1 empty-set/NLL
conventions are retained. The fit's internal final inference is diagnostic
only, never substituted for this fresh matched-budget call.

The plan is 80 fits plus 80 fresh posterior calls on 40 networks. Failed fits
can prevent their dependent posterior call; actual counts are reported.
Fit convergence/quality and external posterior sampling quality are recorded
separately, and either warning marks the combined record. All failures remain.
The independent statistical unit is the network, with methods paired within
each network. Candidates, MCMC draws, methods and calls are not extra networks.

Evaluation alone loads truth/oracle parameters. Outputs include the full
parameter estimate, fit trajectories and diagnostics, fresh higher/dyad/cover
probabilities, parameter_metrics, strict-decision AP/F1/FP, feasible Brier/NLL,
and raw differences from saved reference marginals and reference metrics.
Empirical background error points may be overlaid on the existing same-graph
controlled-perturbation curves. This is descriptive: error shape, fitting,
heterogeneity misspecification and Monte Carlo variation can differ, so no
causal fraction of historical loss is identified by this overlay.

Production outputs are separate under
`revision_runs/r1_overlay/<config_hash>/<source_sha>/`. Individual phases and
method records are written atomically. A completed fit is reused if interrupted
before the external posterior; cached artifacts and identities must hash-match.
Completed failures are retained, not selectively retried. Changing the script
under the same config/source identity is rejected. A complete artifact index,
separate manifest and locked registration via the existing `_register` are
produced. Original R1 artifacts are read only.

The default command validates inputs and prints a plan without fitting:

```sh
PYTHONPATH=src /opt/anaconda3/bin/python reports/revision/run_r1_mcem_overlay.py
```

The `--technical-fixture` option exercises both real APIs on a deterministic
eight-node fixture with interleaved candidate components in a temporary directory, verifies complete and fit-phase
resume, and rejects a tampered artifact. It does not fit any production graph
or register a research result. The explicit `--run` option starts/resumes the
40-graph diagnostic **only after review**.
