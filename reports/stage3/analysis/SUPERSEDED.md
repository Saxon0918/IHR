# Earlier analysis checkpoints

The completed analysis is identified by `latest.json`. Earlier directories are
preserved losslessly as development and visualization review checkpoints:

- `e384f8fd93cca769`: D0 formula-validation analysis only.
- `30a58fa62d8c10ec`: D0 validation and historical 60-graph reproduction.
- `ecd02bfb4082ff90`: five completed runs, before the final IID-n300 and ODDS runs.
- `a575efb9585abc61`: all seven runs, but its ODDS figure set the y-axis limits
  before adding every series. Later high values were therefore cropped by the
  display bounds. Its ODDS raw CSV and all numerical tables were complete; this
  was a visualization error, without changes to research data, estimates,
  pairings, intervals, or decisions. A subsequent analysis fixes the axis limits
  after all series are added and visually checks the resulting figure.

Do not use the ODDS PNG/PDF in `a575efb9585abc61` for reporting. Use the analysis
referenced by `latest.json`. Old audit documents and their recorded file hashes
are unchanged, so the complete review history remains recoverable.
