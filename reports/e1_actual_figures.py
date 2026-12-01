from pathlib import Path
import sys,json
sys.path.insert(0,'src')
import pandas as pd
from ihr.plotting import plot_phase_regions,plot_theory_vs_observed,plot_empirical_phase_maps
root=Path.cwd(); run=next((root/'runs/e1').glob('*/*')); out=root/'reports/e1_figures'
frame=pd.read_csv(run/'theory.csv')
conditions=[(-.4,-.4),(0.,0.),(.2,.2),(.6,.6)]
selected=frame[[any(abs(a-x)<1e-9 and abs(b-y)<1e-9 for x,y in conditions) for a,b in zip(frame.delta2,frame.delta3)]]
plot_phase_regions(out/'analytic')
plot_theory_vs_observed(selected,out/'hidden2_theory_observed')
plot_theory_vs_observed(selected,out/'false3_theory_observed',observed='false3',theory='theory_false3')
metrics=pd.read_csv(run/'metrics.csv')
chosen=metrics[(metrics.method=='triangles_residual') & metrics.n.isin([50,100,300])]
plot_empirical_phase_maps(chosen,out/'empirical',grid_delta2=[-.4,0,.2,.4,.6],grid_delta3=[-.4,0,.2,.4,.6])
(out/'README.md').write_text('''# E1 actual figures\n\nAnalytic diagrams show proven sufficient/necessary regions and are labelled research design.\nTheory/observed panels use 4 declared representative grid points and all 3 actual sizes.\nEmpirical panels show all 25 grid conditions at each n for Triangles+Residual, using 10 independent networks per cell.\nNormalized risks are ratio-of-sums; exact success is a finite-sample frequency.\nEach figure includes its actual CSV, interval/count metadata, caption and SHA manifest.\nAll 75 conditions and all 5 method outputs remain in the raw run, not just these displayed panels.\n''')
print(out)
