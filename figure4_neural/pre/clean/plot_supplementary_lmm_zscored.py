"""Horizontal LMM coefficients without CIs; uncorrected significance stars."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from fit_supplementary_lmm_zscored import FEATURES, TERMS, COLORS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_results/figures'
c=pd.read_csv(ROOT/'analysis_results/madrs_visit_average_teed_lmm/all_features_with_time_zscored/coefficients.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,len(FEATURES),figsize=(24,7.2),sharex='col')
label_audit=[]
for row,hem in enumerate(['left','right']):
    for col,(feature,label) in enumerate(FEATURES):
        ax=axs[row,col]
        z=c[(c.hemisphere==hem)&(c.feature==feature)].set_index('term').loc[TERMS]
        beta=z.coefficient.to_numpy()
        ax.axvline(0,color='#555555',lw=.8,zorder=1)
        ax.barh(np.arange(3),beta,color=COLORS,height=.58,zorder=3)
        ax.set_yticks(np.arange(3),['TEED','Time','MADRS'] if col==0 else ['', '', ''])
        ax.tick_params(axis='y',length=0)
        ax.invert_yaxis()
        # Match horizontal ranges across hemispheres for each feature.
        allbeta=c[(c.feature==feature)&c.term.isin(TERMS)].coefficient.to_numpy()
        lo=min(0.,allbeta.min());hi=max(0.,allbeta.max());span=max(hi-lo,1e-6)
        ax.set_xlim(lo-.15*span,hi+.55*span)
        for j,(term,record) in enumerate(z.iterrows()):
            p=record.p_value
            stars='***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'n.s.'
            # Fixed annotation column: never overlaps negative bars or y labels.
            ax.text(.98,j,stars,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=11,fontweight='bold')
            label_audit.append(dict(hemisphere=hem,feature=feature,term=term,p_value=p,label=stars))
        ax.xaxis.grid(True,alpha=.18,zorder=0)
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        ax.tick_params(axis='x',labelbottom=True,labelsize=9)
        ax.locator_params(axis='x',nbins=3)
        if row==0:ax.set_title(label,fontsize=12,pad=10)
        else:ax.set_xlabel('β')
        if col==0:ax.set_ylabel(hem.title()+' hemisphere',fontsize=12,labelpad=12)
fig.suptitle('Supplementary figure | Clinical severity, stimulation dose and time associations',fontsize=17,y=.975)
fig.text(.5,.912,'Separate models: neural feature ~ z(MADRS) + z(TEED) + z(time since DBS) + (1 | NBU stay)',ha='center',fontsize=12)
fig.legend([Patch(facecolor=x) for x in COLORS],['TEED: per 1 SD higher','Time: per 1 SD higher','MADRS: per 1 SD higher'],loc='lower center',bbox_to_anchor=(.5,.065),ncol=3,frameon=False,fontsize=12)
fig.text(.5,.032,'Predictor-standardized β coefficients; * p < .05, ** p < .01, *** p < .001 (uncorrected). n.s.: p ≥ .05.',ha='center',fontsize=11)
fig.text(.5,.005,'Daytime five-minute medians; Week 1 ON only; 423 observations per hemisphere, 5 stays. Predictors z-scored within hemisphere; outcomes in original units. Correlated predictors limit interpretation.',ha='center',fontsize=10)
fig.subplots_adjust(left=.055,right=.985,top=.83,bottom=.22,wspace=.8,hspace=.5)
audit=pd.DataFrame(label_audit)
assert len(audit)==54
assert audit.loc[(audit.hemisphere=='right') & (audit.feature=='aperiodic_offset') & (audit.term=='madrs_z'),'label'].item()=='***'
audit.to_csv(OUT/'supplementary_lmm_zscored_significance_labels.csv',index=False)
stem=OUT/'supplementary_lmm_teed_time_madrs_zscored'
for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),dpi=220,bbox_inches='tight')
caption="""Supplementary figure. Horizontal fixed-effect coefficients from separate left (top row) and right (bottom row) hemisphere models for nine neural features. Model: outcome ~ z(MADRS) + z(TEED) + z(time since DBS activation) + (1 | NBU stay), fitted using REML. Each predictor was centered and divided by its sample standard deviation (ddof=1) across the 423 five-minute observations in each hemisphere before fitting. Outcomes remain in original units; coefficients represent outcome change per one-SD increase in a predictor, holding other predictors constant. The observation-based scaling weights stays in proportion to their number of retained bins. The random intercept is not z-scored. Daytime data only; Week 1 stimulation ON only; Day -1 TEED zero. TEED is calculated from duration-weighted average daytime settings and latest preceding bipolar impedance. No separate impedance covariate. Bars omit confidence intervals. Stars use uncorrected two-sided Wald p-values: * p < .05, ** p < .01, *** p < .001; n.s. p >= .05. Horizontal scales are matched across hemispheres within feature. Scaling does not resolve strong MADRS-dose-time collinearity or five-stay limitations, and coefficients should not be ranked as causal importance. Residual autocorrelation is not modeled. Some random-effect estimates are near zero. Standardization is a change of units; fitted predictions and fixed-effect significance should agree with the unscaled models up to numerical precision.
"""
stem.with_name(stem.name+'_caption.txt').write_text(caption)
print(stem)
