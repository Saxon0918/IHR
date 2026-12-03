# S2 pre-freeze development notes

All tests/technical kernel calls before source freeze are implementation checks, not research outcomes. No S2 IID performance graphs or real covariance bank were generated.

- New selected population evaluation keeps exact float cache keys and c,v,b coordinates; v=0 heat derivatives have independent marked-event Laplacian and Gaussian/Rademacher finite-difference references. The one-dimensional normal convolution for mu may differ from the legacy two-dimensional GH rule at the same finite order; Q128 differences/gradients are explicitly audited.
- Independent pre-freeze review found and corrected a cold/warm direct-calibration scheduling issue: calibration generation now has a fixed independently enforced10% time allowance with immutable success/failure outcome caching. Refit always has fixed50% wall/60% call quota, and archive IO is reported in total pipeline wall. Cache hits never grant extra optimization quota. Resource interruptions are explicit; time-limited numerical execution is not claimed bitwise invariant under arbitrary machine load.
- All N1 stages are now included in total_population_calls, including failed native attempts before a common-RE3 fallback.
- The actual CLI configuration must belong to the frozen semantic config-hash set; an external unregistered YAML cannot borrow frozen regression evidence.
- Q128 material candidate-ranking reversal triggers reserved higher-order polishing even when absolute moment/gradient changes are small. Unresolved audit/polish/KKT states remain visible.
- Missing-output paired ratio intervals use lower(new)/upper(baseline) for the lower bound and upper(new)/lower(baseline) for the upper bound, with undefined resamples retained. All planned graphs remain denominators.
- DEV checkpoint JSON replay explicitly converts adaptive-error arrays before column operations. Calibration partial/failed records, completed/attempted/planned seeds and fixed bank origin are all audited.

Formal source-frozen S2a independently checks numerical/mathematical validity. It is not replaced by these technical notes or by the unit tests.

First full regression:744 pass+1 optional legacy-data skip in the clean clone; restored19 original processed-fixture files without changing source, then745 pass/zero skip. Both attempts retained. First formal S2a had247/249 comparisons pass: two high-v scalar-background Jacobian convergence failures. Their independent diagnosis and corrected-source validation are separate; no tolerance was loosened and no later research was run under the failed hash.
