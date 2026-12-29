"""Horizontal coefficient bars with uncorrected model p-value annotations."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from plot_supplementary_lmm_effects import FEATURES, TERMS, COLORS

ROOT=Path(__file__).resolve().parent
FIG=ROOT/'analysis_results/figures'
SOURCE=ROOT/'analysis_results/madrs_visit_average_teed_lmm/all_features_with_time'
c=pd.read_csv(SOURCE/'coefficients.csv')
# Re-express TEED from per 100 uW to per 500 µW (500 uW).
mask=c.term.eq('teed_100uW')
c.loc[mask,['coefficient','se','ci_low','ci_high']]*=5
c.to_csv(SOURCE/'coefficients_teed_per_500uW.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,9,figsize=(25,7.8),sharex='col')
for row,hem in enumerate(['left','right']):
    for col,(feature,label) in enumerate(FEATURES):
        ax=axs[row,col]
        z=c[(c.hemisphere==hem)&(c.feature==feature)].set_index('term').loc[TERMS]
        beta=z.coefficient.to_numpy()
        err=np.vstack([beta-z.ci_low.to_numpy(),z.ci_high.to_numpy()-beta])
        ax.axvline(0,color='#555555',lw=.8,zorder=1)
        ax.barh(np.arange(3),beta,color=COLORS,height=.58,zorder=3)
        ax.errorbar(beta,np.arange(3),xerr=err,fmt='none',ecolor='#222222',elinewidth=1.15,capsize=3,zorder=4)
        ax.set_yticks(np.arange(3),['TEED','Time','MADRS'],fontsize=10)
        ax.set_ylim(2.65,-.65)
        ax.xaxis.grid(True,alpha=.18,zorder=0)
        ax.tick_params(axis='x',labelsize=9,labelbottom=True)
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        ax.locator_params(axis='x',nbins=3)
        if row==0: ax.set_title(label,fontsize=12,pad=10)
        if col==0: ax.set_ylabel(hem.title()+' hemisphere',fontsize=13,labelpad=12)
        # A reserved annotation column within every panel avoids overlapping CIs.
        for y,(_,r) in enumerate(z.iterrows()):
            p=r.p_value
            stars='***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'
            ax.text(.98,y,stars,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=11,fontweight='bold' if stars!='ns' else 'normal',bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=.6),zorder=5)
for col in range(9):
    a=c[c.feature==FEATURES[col][0]]
    lo=min(0,a[a.term.isin(TERMS)].ci_low.min())
    hi=max(0,a[a.term.isin(TERMS)].ci_high.max())
    span=hi-lo
    axs[0,col].set_xlim(lo-.08*span,hi+.30*span)
fig.suptitle('Supplementary figure | Clinical severity, stimulation dose and time associations',fontsize=17,y=.975)
fig.text(.5,.915,'Separate models: neural feature ~ MADRS + TEED + time since DBS + (1 | NBU stay)',ha='center',fontsize=12)
fig.text(.5,.12,'Fixed-effect coefficient (β), with 95% Wald confidence interval',ha='center',fontsize=12)
fig.legend([Patch(facecolor=x) for x in COLORS],['TEED: per 500 µW higher','Time: per 100 days since activation','MADRS: per 10 points higher'],loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False,fontsize=12)
fig.text(.5,.028,'Uncorrected model p-values: * p < 0.05; ** p < 0.01; *** p < 0.001; ns p ≥ 0.05. Exploratory: 5 stays; 423 daytime five-minute observations / hemisphere.',ha='center',fontsize=11)
fig.subplots_adjust(left=.055,right=.99,top=.83,bottom=.20,wspace=.70,hspace=.43)
stem=FIG/'supplementary_lmm_teed_time_madrs_horizontal_significance_teed500uW'
for ext in ['pdf','png','svg']:
    fig.savefig(stem.with_suffix('.'+ext),dpi=220,bbox_inches='tight')
caption=(FIG/'supplementary_lmm_teed_time_madrs_caption.txt').read_text()
caption=caption.replace('Bars show unstandardized coefficients','Horizontal bars show unstandardized coefficients')
caption=caption.replace('100 µW higher TEED','500 µW higher TEED')
caption+=' Significance annotations use uncorrected model p-values: * p < 0.05, ** p < 0.01, *** p < 0.001; ns p >= 0.05. No multiplicity adjustment is applied across the 54 displayed fixed effects.\n'
stem.with_name(stem.name+'_caption.txt').write_text(caption)
print(stem)
