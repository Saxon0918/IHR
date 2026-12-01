from pathlib import Path
import sys
sys.path.insert(0,'src')
import pandas as pd
import matplotlib.pyplot as plt
from ihr.plotting import _style,_export
from ihr.io import sha256_file
root=Path.cwd(); frame=pd.read_csv(root/'reports/e1_theory_summary.csv')
frame=frame[frame.method=='triangles_residual']
conditions=[(0.,0.),(.2,.2)]
selected=frame[[any(abs(a-x)<1e-9 and abs(b-y)<1e-9 for x,y in conditions) for a,b in zip(frame.delta2,frame.delta3)]]
with _style():
 fig,axes=plt.subplots(2,2,figsize=(10,7.2),layout='constrained')
 for j,(d2,d3) in enumerate(conditions):
  data=selected[(selected.delta2==d2)&(selected.delta3==d3)].sort_values('n')
  for i,k in enumerate([2,3]):
   ax=axes[j,i]
   ax.errorbar(data.n,data[f'R{k}_mean'],yerr=[data[f'R{k}_mean']-data[f'R{k}_bootstrap_low'],data[f'R{k}_bootstrap_high']-data[f'R{k}_mean']],fmt='o-',color='#0072B2',capsize=3,label='Triangles+Residual; network 95% bootstrap CI')
   ax.plot(data.n,data[f'theory_oracle_bound{k}'],'s--',color='#D55E00',label=f'T{k+0 if k==2 else 7} Oracle lower bound')
   ax.set(xlabel='Number of nodes n',ylabel=f'Expected size-{k} symmetric-difference errors',title=f'delta2={d2:g}, delta3={d3:g}',ylim=(0,None))
   ax.legend(fontsize=7)
 _export(fig,root/'reports/e1_figures/oracle_risk_bounds',selected,
 'Actual finite-n Triangles+Residual error means with 95% independent-network percentile bootstrap CI, 10 networks per condition and 2000 resamples. Dashed orange lines are analytic lower bounds on expected error, not equality predictions. Bound2 uses T2; bound3 uses T7. A finite sample mean may lie below an expectation bound. All conditions and untrimmed excess risks remain in e1_theory_summary.csv.',
 {'source':'reports/e1_theory_summary.csv','source_sha256':sha256_file(root/'reports/e1_theory_summary.csv'),'bootstrap':2000,'independent_networks_per_condition':10})
print('Created Oracle risk figure')
