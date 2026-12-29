"""All-feature hemisphere LMMs adding latest-prior bipolar impedance."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from plot_supplementary_lmm_effects import FEATURES

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'analysis_results/madrs_visit_average_teed_lmm'
OUT=SOURCE/'all_features_with_time_impedance_zscore'
FIG=ROOT/'analysis_results/figures'
IMP=Path('/scratch/timonmerk/get_data_NBU/perceptparser/clean/impedance_control_analysis/impedance_values_bipolar_TRBD001.csv')
OUT.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(SOURCE/'model_data.csv')
d['timestamp']=pd.to_datetime(d.timestamp,utc=True,format='ISO8601')
i=pd.read_csv(IMP).drop_duplicates()
i['impedance_timestamp']=pd.to_datetime(i.SessionDate,utc=True)
i['hemisphere']=i.Hemisphere.str.lower()
i=i.groupby(['hemisphere','impedance_timestamp'],as_index=False).ResultValue.mean().rename(columns={'ResultValue':'previous_impedance_ohm'})
parts=[]
for hemi,g in d.groupby('hemisphere'):
    z=i[i.hemisphere==hemi].sort_values('impedance_timestamp')
    g=pd.merge_asof(g.sort_values('timestamp'),z[['impedance_timestamp','previous_impedance_ohm']],left_on='timestamp',right_on='impedance_timestamp',direction='backward')
    parts.append(g)
d=pd.concat(parts,ignore_index=True)
assert len(d)==846 and d.previous_impedance_ohm.notna().all()
assert (d.impedance_timestamp<=d.timestamp).all()
d['impedance_age_days']=(d.timestamp-d.impedance_timestamp).dt.total_seconds()/86400
d['impedance_kohm']=d.previous_impedance_ohm/1000
d['teed_1mW']=d.teed_uW/1000
# Standardize over the included five-minute observations within hemisphere.
# Population SD (ddof=0), including every neural feature, offset and exponent.
scaling=[]
cols=['madrs_10','teed_1mW','time_100days','impedance_kohm']+[f for f,_ in FEATURES]
for hemi,index in d.groupby('hemisphere').groups.items():
    for col in cols:
        values=d.loc[index,col]
        mean=values.mean(); sd=values.std(ddof=0)
        if not np.isfinite(sd) or sd<=0: raise ValueError(f'Invalid SD: {hemi} {col}')
        scaling.append(dict(hemisphere=hemi,variable=col,mean=mean,sd=sd,ddof=0,n=len(values)))
        d.loc[index,col]=(values-mean)/sd
pd.DataFrame(scaling).to_csv(OUT/'zscore_parameters.csv',index=False)
for hemi,g in d.groupby('hemisphere'):
    np.testing.assert_allclose(g[cols].mean(),0,atol=1e-12)
    np.testing.assert_allclose(g[cols].std(ddof=0),1,atol=1e-12)
d.to_csv(OUT/'model_data.csv',index=False)
rows=[];diagnostics=[];summaries=[]
for hemi,g in d.groupby('hemisphere'):
    for feature,_ in FEATURES:
        model=smf.mixedlm(f'{feature} ~ madrs_10 + teed_1mW + time_100days + impedance_kohm',g,groups=g.visit)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit=model.fit(reml=True,method='powell',maxiter=4000,disp=False)
            check=model.fit(reml=True,method='lbfgs',start_params=fit.params,maxiter=4000,disp=False)
            if not (check.converged and np.isfinite(check.llf) and abs(check.llf-fit.llf)<1e-4):
                check=model.fit(reml=True,method='nm',maxiter=8000,disp=False)
        if not (fit.converged and check.converged and abs(check.llf-fit.llf)<1e-4):
            raise RuntimeError(f'Optimizer discrepancy {hemi} {feature}: {fit.llf} {check.llf}')
        ci=fit.conf_int()
        for term,beta in fit.fe_params.items():
            rows.append(dict(hemisphere=hemi,feature=feature,term=term,coefficient=beta,se=fit.bse[term],ci_low=ci.loc[term,0],ci_high=ci.loc[term,1],p_value=fit.pvalues[term]))
        diagnostics.append(dict(hemisphere=hemi,feature=feature,n=len(g),stays=g.visit.nunique(),converged=fit.converged,visit_variance=fit.cov_re.iloc[0,0],residual_variance=fit.scale,optimizer_ll_difference=check.llf-fit.llf,warnings='; '.join(str(w.message) for w in caught)))
        summaries.append(f'{hemi}: {feature}\n{fit.summary()}')
c=pd.DataFrame(rows)
c.to_csv(OUT/'coefficients.csv',index=False)
pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
(OUT/'model_summaries.txt').write_text('\n\n'.join(summaries))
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
            p=r.p_value
            stars='***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'
            ax.text(.98,y,stars,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=11,fontweight='bold' if stars!='ns' else 'normal',bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=.6),zorder=5)
for col,(feature,_) in enumerate(FEATURES):
    a=c[(c.feature==feature)&c.term.isin(terms)]
    lo=min(0,a.ci_low.min());hi=max(0,a.ci_high.max());span=hi-lo
    axs[0,col].set_xlim(lo-.08*span,hi+.30*span)
fig.suptitle('Supplementary figure | Standardized associations with neural features',fontsize=17,y=.975)
fig.text(.5,.915,'All outcomes and predictors z-scored within hemisphere; separate models with NBU-stay random intercepts',ha='center',fontsize=12)
fig.text(.5,.125,'Standardized coefficient (β): outcome SD per predictor SD, with 95% Wald confidence interval',ha='center',fontsize=12)
fig.legend([Patch(facecolor=x) for x in colors],['TEED (z-score)','Time (z-score)','MADRS (z-score)','Impedance (z-score)'],loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False,fontsize=12)
fig.text(.5,.035,'Uncorrected p-values: * < 0.05; ** < 0.01; *** < 0.001; ns ≥ 0.05. Latest prior bipolar impedance per hemisphere; 423 daytime observations / hemisphere, 5 stays.',ha='center',fontsize=11)
fig.subplots_adjust(left=.06,right=.99,top=.83,bottom=.20,wspace=.92,hspace=.43)
stem=FIG/'supplementary_lmm_teed_time_madrs_impedance_zscore'
for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),dpi=220,bbox_inches='tight')
print(c[(c.hemisphere=='right')&(c.feature=='aperiodic_offset')].to_string(index=False))
print('Converged models:',len(diagnostics),'Maximum impedance age:',d.impedance_age_days.max())
