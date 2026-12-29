"""Daytime neural medians ~ MADRS + visit-average TEED + hemisphere.

TEED is computed from duration-weighted average settings by
stim-parameters/summarize_visit_teed.py. No separate impedance covariate.
Week 1 OFF bins are excluded. First OFF and ON segments share stay 1.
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
from exploratory_madrs_dose_lmm import summarize

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_results/madrs_visit_average_teed_lmm'
OUT.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(ROOT/'analysis_results/madrs_dose_exploratory/five_minute_data.csv')
s=pd.read_csv(ROOT/'stim-parameters/average_daytime_settings_teed.csv')
mapping={_private_text('{{PRIVATE_VALUE_003}} Stim off'):'day -1',_private_text('{{PRIVATE_VALUE_037}}'):'day 0',_private_text('{{PRIVATE_VALUE_005}}'):'week 1',_private_text('{{PRIVATE_VALUE_007}}'):'month 6',_private_text('{{PRIVATE_VALUE_008}}'):'month 9',_private_text('{{PRIVATE_VALUE_009}}'):'year 1'}
d=d.loc[~((d.visit==2)&(d.stim_amplitude_mA==0))].copy()
d['segment']=d.date.map(mapping)
assert d.segment.notna().all()
d=d.rename(columns={'teed_uW':'previous_window_teed_uW'})
s=s.rename(columns={'visit':'segment'})
d=d.merge(s[['segment','hemisphere','teed_uW']],on=['segment','hemisphere'],validate='many_to_one')
assert len(d)==846 and d.teed_uW.notna().all()
assert (d.loc[d.segment=='day -1','teed_uW']==0).all()
d['teed_100uW']=d.teed_uW/100
d['madrs_10']=d.madrs/10
d.to_csv(OUT/'model_data.csv',index=False)
rows=[];diags=[];summaries=[]
for feature in ['aperiodic_offset','low_beta_band_power_sum']:
    model=smf.mixedlm(f'{feature} ~ madrs_10 + teed_100uW + C(hemisphere)',d,groups=d.visit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit=model.fit(reml=True,method='powell',maxiter=2000,disp=False)
        check=model.fit(reml=True,method='lbfgs',start_params=fit.params,maxiter=2000,disp=False)
    assert fit.converged and check.converged and abs(check.llf-fit.llf)<1e-4
    ci=fit.conf_int()
    for term,beta in fit.fe_params.items():
        rows.append(dict(feature=feature,term=term,coefficient=beta,se=fit.bse[term],ci_low=ci.loc[term,0],ci_high=ci.loc[term,1],p_value=fit.pvalues[term]))
    diags.append(dict(feature=feature,n=len(d),stays=d.visit.nunique(),converged=fit.converged,visit_variance=fit.cov_re.iloc[0,0],residual_variance=fit.scale,optimizer_ll_difference=check.llf-fit.llf,max_optimizer_beta_difference=max(abs(check.fe_params-fit.fe_params)),warnings='; '.join(str(w.message) for w in caught)))
    summaries.append(str(fit.summary()))
coeff=pd.DataFrame(rows);coeff.to_csv(OUT/'coefficients.csv',index=False)
pd.DataFrame(diags).to_csv(OUT/'diagnostics.csv',index=False)
(OUT/'model_summaries.txt').write_text('\n\n'.join(summaries))
h,v=summarize(d)
v.to_csv(OUT/'visit_summary.csv')
r=v.madrs.corr(v.teed_uW)
print(coeff.to_string(index=False));print(pd.DataFrame(diags).to_string(index=False));print('Visit-level MADRS/TEED correlation:',r,'VIF:',1/(1-r*r))
print(v.to_string())
