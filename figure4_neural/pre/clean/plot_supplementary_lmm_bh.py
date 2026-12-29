"""BH adjustment over 36 plotted fixed-effect tests per hemisphere."""
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from plot_supplementary_lmm_effects import FEATURES
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_results/madrs_visit_average_teed_lmm/all_features_with_time_impedance_zscore'
FIG=ROOT/'analysis_results/figures'
c=pd.read_csv(OUT/'coefficients.csv')
c['q_bh_within_hemisphere']=np.nan
for hemisphere in ['left','right']:
    mask=c.hemisphere.eq(hemisphere)&c.term.ne('Intercept')
    assert mask.sum()==36 and c.loc[mask,'p_value'].notna().all()
    c.loc[mask,'q_bh_within_hemisphere']=multipletests(c.loc[mask,'p_value'],method='fdr_bh')[1]
    assert (c.loc[mask,'q_bh_within_hemisphere']>=c.loc[mask,'p_value']-1e-12).all()
c.to_csv(OUT/'coefficients_bh_within_hemisphere.csv',index=False)
print(c[c.q_bh_within_hemisphere<.05][['hemisphere','feature','term','p_value','q_bh_within_hemisphere']].to_string(index=False))
terms=['teed_1mW','time_100days','madrs_10','impedance_kohm']
colors=['#3B78A4','#D18A36','#8B5A9F','#389471']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,9,figsize=(26,8.6),sharex='col')
for row,hemi in enumerate(['left','right']):
    for col,(feature,label) in enumerate(FEATURES):
        ax=axs[row,col]
        z=c[(c.hemisphere==hemi)&(c.feature==feature)].set_index('term').loc[terms]
        beta=z.coefficient.to_numpy()
        err=np.vstack([beta-z.ci_low.to_numpy(),z.ci_high.to_numpy()-beta])
        ax.axvline(0,color='#555555',lw=.8,zorder=1)
        ax.barh(np.arange(4),beta,color=colors,height=.58,zorder=3)
        ax.errorbar(beta,np.arange(4),xerr=err,fmt='none',ecolor='#222222',elinewidth=1.15,capsize=3,zorder=4)
        ax.set_yticks(np.arange(4),['TEED','Time','MADRS','Impedance'],fontsize=9)
        ax.set_ylim(3.65,-.65)
        ax.xaxis.grid(True,alpha=.18,zorder=0)
        ax.tick_params(axis='x',labelsize=9,labelbottom=True)
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        ax.locator_params(axis='x',nbins=3)
        if row==0: ax.set_title(label,fontsize=12,pad=10)
        if col==0: ax.set_ylabel(hemi.title()+' hemisphere',fontsize=13,labelpad=12)
        for y,(_,r) in enumerate(z.iterrows()):
            p=r.q_bh_within_hemisphere
            stars='***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'
            ax.text(.98,y,stars,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=11,fontweight='bold' if stars!='ns' else 'normal',bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=.6),zorder=5)
for col,(feature,_) in enumerate(FEATURES):
    a=c[(c.feature==feature)&c.term.isin(terms)]
    lo=min(0,a.ci_low.min());hi=max(0,a.ci_high.max());span=hi-lo
    axs[0,col].set_xlim(lo-.08*span,hi+.30*span)
fig.suptitle('Supplementary figure | Standardized associations with neural features',fontsize=17,y=.975)
fig.text(.5,.915,'All outcomes and predictors z-scored within hemisphere; separate models with NBU-stay random intercepts',ha='center',fontsize=12)
fig.text(.5,.125,'Standardized coefficient (β): outcome SD per predictor SD, with unadjusted 95% Wald confidence interval',ha='center',fontsize=12)
fig.legend([Patch(facecolor=x) for x in colors],['TEED (z-score)','Time (z-score)','MADRS (z-score)','Impedance (z-score)'],loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False,fontsize=12)
fig.text(.5,.035,'BH-FDR within hemisphere (36 tests): q * < 0.05; ** < 0.01; *** < 0.001; ns ≥ 0.05. Latest prior bipolar impedance per hemisphere; 423 daytime observations / hemisphere, 5 stays.',ha='center',fontsize=11)
fig.subplots_adjust(left=.06,right=.99,top=.83,bottom=.20,wspace=.92,hspace=.43)
stem=FIG/'supplementary_lmm_teed_time_madrs_impedance_zscore_bh_within_hemisphere'
for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),dpi=220,bbox_inches='tight')

caption=(FIG/'supplementary_lmm_teed_time_madrs_impedance_zscore_caption.txt').read_text()
caption += '\nBH-corrected version: Benjamini-Hochberg adjustment is applied separately to 36 fixed-effect tests in each hemisphere (4 predictors x 9 outcomes), excluding intercepts. Stars now denote adjusted p-values q < .05, .01, .001. Bars and 95% Wald confidence intervals are unchanged and the intervals are not multiplicity-adjusted.\n'
(FIG/'supplementary_lmm_teed_time_madrs_impedance_zscore_bh_within_hemisphere_caption.txt').write_text(caption)
