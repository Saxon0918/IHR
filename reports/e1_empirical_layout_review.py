from pathlib import Path
import sys
sys.path.insert(0,'src')
import pandas as pd
import ihr.plotting as plotting
root=Path.cwd(); run=next((root/'runs/e1').glob('*/*'))
original=plotting._export

def reviewed(fig,output,data,caption,parameters,**kwargs):
    if 'empirical_phase__' in str(output):
        n=parameters['group']['n']
        fig.suptitle(f'Finite-n measured recovery: n={n}; Triangles+Residual; 10 networks per cell',fontsize=10)
        for ax in fig.axes:
            for label in ax.texts:
                try:
                    value=float(label.get_text())
                    if value>=100: label.set_text(f'{value:.0f}')
                except ValueError: pass
                label.set_fontsize(7)
        parameters['layout_review']='Short title and compact cell labels; data/estimators unchanged'
    return original(fig,output,data,caption,parameters,**kwargs)
plotting._export=reviewed
metrics=pd.read_csv(run/'metrics.csv')
metrics=metrics[metrics.method=='triangles_residual']
plotting.plot_empirical_phase_maps(metrics,root/'reports/e1_figures/empirical',grid_delta2=[-.4,0,.2,.4,.6],grid_delta3=[-.4,0,.2,.4,.6],overwrite=True)
print('Reviewed 3 empirical heatmap layouts')
