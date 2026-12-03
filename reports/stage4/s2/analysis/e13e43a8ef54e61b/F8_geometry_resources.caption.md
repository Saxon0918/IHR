# F8_geometry_resources

Scope: deterministic geometry resources.

Each point is a saved deterministic point task, not an independent generated graph. Peak RSS is the worker's lifetime maximum and excludes children; it is not the incremental memory of one point. Initialization/controller/near-collision processing costs are separately recorded in geometry_summary.json and closed run metadata.

The accompanying CSV retains missing values and warnings. No new fit, simulation or bootstrap is performed by this script.
