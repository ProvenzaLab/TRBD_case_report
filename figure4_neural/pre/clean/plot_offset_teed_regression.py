"""Plot daytime five-minute medians; Week 1 includes stimulation ON only."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import linregress

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_results/madrs_dose_exploratory'
d=pd.read_csv(OUT/'five_minute_data.csv')
# Week 1 bins in this dataset are entirely OFF (0 mA) or ON (3.5/4 mA),
# without mixed ON/OFF bins. Retain the Day -1 OFF baseline at other visits.
w=d[d.visit==2]
assert w.stim_amplitude_mA.isin([0.,3.5,4.]).all()
excluded=((d.visit==2)&(d.stim_amplitude_mA==0))
d=d.loc[~excluded].copy()
d.to_csv(OUT/'aperiodic_offset_vs_teed_week1_on_data.csv',index=False)
labels={_private_text('{{PRIVATE_VALUE_003}} Stim off'):'Day −1 (off)',_private_text('{{PRIVATE_VALUE_037}}'):'Day 0 (on)',_private_text('{{PRIVATE_VALUE_005}}'):'Week 1 (on only)',_private_text('{{PRIVATE_VALUE_007}}'):'Month 6',_private_text('{{PRIVATE_VALUE_008}}'):'Month 9',_private_text('{{PRIVATE_VALUE_009}}'):'Year 1'}
colors=['#525252','#7841a0','#377eb8','#28a38b','#c5a52b','#df632c']
fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharex=True,sharey=True,layout='constrained')
rows=[]
for ax,hem in zip(axes,['left','right']):
    g=d[d.hemisphere==hem]
    for (date,label),color in zip(labels.items(),colors):
        s=g[g.date==date]
        ax.scatter(s.teed_uW,s.aperiodic_offset,s=23,color=color,alpha=.6,label=label,edgecolors='none')
    fit=linregress(g.teed_uW,g.aperiodic_offset)
    x=np.linspace(g.teed_uW.min(),g.teed_uW.max(),200)
    ax.plot(x,fit.intercept+fit.slope*x,color='black',lw=2,label='Unadjusted OLS')
    ax.set_title(f'{hem.title()} hemisphere (n = {len(g)})')
    ax.text(.04,.96,f'β = {fit.slope*100:.3f} per 100 µW\nR² = {fit.rvalue**2:.3f}',transform=ax.transAxes,va='top',fontsize=10,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
    ax.set_xlabel('TEED proxy (µW)')
    ax.grid(alpha=.2)
    rows.append(dict(hemisphere=hem,n=len(g),intercept=fit.intercept,slope_per_100uW=fit.slope*100,r_squared=fit.rvalue**2))
axes[0].set_ylabel('Aperiodic offset')
handles,legendlabels=axes[0].get_legend_handles_labels()
fig.legend(handles,legendlabels,loc='outside lower center',ncol=4,frameon=False)
fig.suptitle('Aperiodic offset versus TEED — Week 1 stimulation ON only',fontsize=14)
for ext in ['png','pdf']:
    fig.savefig(OUT/f'aperiodic_offset_vs_teed_regression_week1_on.{ext}',dpi=180)
pd.DataFrame(rows).to_csv(OUT/'aperiodic_offset_vs_teed_week1_on_ols.csv',index=False)
print(f'Excluded {excluded.sum()} Week 1 OFF observations; retained {len(d)} observations.')
print(pd.DataFrame(rows).to_string(index=False))
