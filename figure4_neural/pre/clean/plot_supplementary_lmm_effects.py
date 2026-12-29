"""Fit hemisphere-specific LMMs and plot all nine neural features.

Raw fixed-effect coefficients with 95% Wald CIs. TEED is scaled per 100 uW,
time per 100 days, MADRS per 10 points higher. Visit is a random intercept.
"""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'analysis_results/madrs_visit_average_teed_lmm'
OUT=SOURCE/'all_features_with_time'
FIG=ROOT/'analysis_results/figures'
FEATURES=[('aperiodic_offset','Aperiodic\noffset'),('aperiodic_exponent','Aperiodic\nexponent'),('delta_band_power_sum','Delta\npower'),('theta_band_power_sum','Theta\npower'),('alpha_band_power_sum','Alpha\npower'),('low_beta_band_power_sum','Low-beta\npower'),('high_beta_band_power_sum','High-beta\npower'),('low_gamma_band_power_sum','Low-gamma\npower'),('high_gamma_band_power_sum','High-gamma\npower')]
TERMS=['teed_100uW','time_100days','madrs_10']
COLORS=['#3B78A4','#D18A36','#8B5A9F']


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(SOURCE/'model_data.csv')
    assert len(d)==846 and d.groupby('hemisphere').size().eq(423).all()
    assert not ((d.visit==2)&(d.stim_amplitude_mA==0)).any()
    assert (d.loc[d.segment=='day -1','teed_uW']==0).all()
    rows=[];diagnostics=[];summaries=[]
    for hemisphere,g in d.groupby('hemisphere'):
        for feature,_ in FEATURES:
            model=smf.mixedlm(f'{feature} ~ madrs_10 + teed_100uW + time_100days',g,groups=g.visit)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit=model.fit(reml=True,method='powell',maxiter=2000,disp=False)
                check=model.fit(reml=True,method='lbfgs',start_params=fit.params,maxiter=2000,disp=False)
                if not (check.converged and np.isfinite(check.llf) and abs(check.llf-fit.llf)<1e-4):
                    # Gradient refinement can fail at zero random variance.
                    check=model.fit(reml=True,method='nm',maxiter=4000,disp=False)
            if not (fit.converged and check.converged and abs(check.llf-fit.llf)<1e-4):
                raise RuntimeError(f'Optimizer discrepancy: {hemisphere} {feature}')
            ci=fit.conf_int()
            for term,beta in fit.fe_params.items():
                rows.append(dict(hemisphere=hemisphere,feature=feature,term=term,coefficient=beta,se=fit.bse[term],ci_low=ci.loc[term,0],ci_high=ci.loc[term,1],p_value=fit.pvalues[term]))
            diagnostics.append(dict(hemisphere=hemisphere,feature=feature,n=len(g),stays=g.visit.nunique(),converged=fit.converged,visit_variance=fit.cov_re.iloc[0,0],residual_variance=fit.scale,optimizer_ll_difference=check.llf-fit.llf,max_optimizer_beta_difference=max(abs(check.fe_params-fit.fe_params)),warnings='; '.join(str(w.message) for w in caught)))
            summaries.append(f'{hemisphere}: {feature}\n{fit.summary()}')
    c=pd.DataFrame(rows)
    c.to_csv(OUT/'coefficients.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    (OUT/'model_summaries.txt').write_text('\n\n'.join(summaries))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,len(FEATURES),figsize=(23,7.6),sharey='col')
    for row,hemisphere in enumerate(['left','right']):
        for col,(feature,label) in enumerate(FEATURES):
            ax=axs[row,col]
            z=c[(c.hemisphere==hemisphere)&(c.feature==feature)].set_index('term').loc[TERMS]
            beta=z.coefficient.to_numpy()
            err=np.vstack([beta-z.ci_low.to_numpy(),z.ci_high.to_numpy()-beta])
            ax.axhline(0,color='#555555',lw=.8,zorder=1)
            ax.bar(np.arange(3),beta,color=COLORS,width=.64,zorder=3)
            ax.errorbar(np.arange(3),beta,yerr=err,fmt='none',ecolor='#222222',elinewidth=1.15,capsize=3,zorder=4)
            ax.set_xticks(np.arange(3),['TEED','Time','MADRS'],rotation=55,ha='right')
            ax.tick_params(axis='y',labelleft=True,labelsize=9)
            ax.yaxis.grid(True,alpha=.18,zorder=0)
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
            if row==0:
                ax.set_title(label,fontsize=12,pad=10)
            if col==0:
                ax.set_ylabel(f'{hemisphere.title()} hemisphere\nFixed-effect coefficient (β)',fontsize=12)
    fig.suptitle('Supplementary figure | Clinical severity, stimulation dose and time associations',fontsize=17,y=.975)
    fig.text(.5,.914,'Separate models per feature and hemisphere: neural feature ~ MADRS + TEED + time since DBS + (1 | NBU stay)',ha='center',fontsize=12)
    fig.legend([Patch(facecolor=x) for x in COLORS],['TEED: per 100 µW higher','Time: per 100 days since activation','MADRS: per 10 points higher'],loc='lower center',bbox_to_anchor=(.5,.048),ncol=3,frameon=False,fontsize=12)
    fig.text(.5,.018,'Bars: raw coefficients; whiskers: 95% Wald confidence intervals. Daytime five-minute medians; Week 1 ON only; 423 observations / hemisphere, 5 stays.',ha='center',fontsize=11)
    fig.subplots_adjust(left=.05,right=.99,top=.83,bottom=.19,wspace=.65,hspace=.47)
    stem=FIG/'supplementary_lmm_teed_time_madrs'
    for ext in ['pdf','png','svg']:
        fig.savefig(stem.with_suffix('.'+ext),dpi=220,bbox_inches='tight')
    caption=_private_text('''Supplementary figure. Associations of daytime neural features with clinical severity, stimulation dose, and time since DBS activation. Columns show nine neural features; the top row shows left and the bottom row right hemisphere. Each panel is a separate restricted maximum likelihood linear mixed-effects model with MADRS, TEED, and elapsed time as fixed effects and NBU stay as a random intercept. Bars show unstandardized coefficients per 10-point higher MADRS, 100 µW higher TEED, or 100 additional days; whiskers show uncorrected 95% Wald confidence intervals. Outcomes are medians of available ten-second feature estimates in five-minute bins, including partial bins. Each hemisphere contributes 423 observations across five NBU stays. Week 1 includes stimulation ON only; Day -1 has TEED zero and shares the first stay intercept with Day 0. TEED was calculated from duration-weighted average daytime stimulation parameters, using the latest preceding mean bipolar 0-2a/b/c impedance at segment start; it is a stimulation-power proxy. Activation was {{PRIVATE_VALUE_027}} at {{PRIVATE_VALUE_038}} America/Chicago. Panels use feature-specific y-axis scales, matched between hemispheres. Scaling differs between predictors, so bar heights do not indicate relative predictor importance. Visit random-effect variances are provided in diagnostics.csv rather than plotted as fixed-effect bars. These single-patient exploratory models have only five stays, correlated predictors, and no residual autoregressive structure; some variance estimates are near the boundary. Confidence intervals should not be interpreted as definitive evidence for independent or causal effects. All models converged and were checked with a second optimizer.
''')
    (FIG/'supplementary_lmm_teed_time_madrs_caption.txt').write_text(caption)
    print(pd.DataFrame(diagnostics)[['hemisphere','feature','converged','visit_variance','warnings']].to_string(index=False))
    print('Saved',stem)


if __name__=='__main__':
    main()
