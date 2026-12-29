"""Separate hemisphere LMMs including time, MADRS and visit-average TEED."""
from pathlib import Path
import warnings
import pandas as pd
import statsmodels.formula.api as smf

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'analysis_results/madrs_visit_average_teed_lmm'
OUT=SOURCE/'by_hemisphere_with_time'
OUT.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(SOURCE/'model_data.csv')
rows=[];diagnostics=[];summaries=[]
for hemisphere,g in d.groupby('hemisphere'):
    for feature in ['aperiodic_offset','low_beta_band_power_sum']:
        model=smf.mixedlm(f'{feature} ~ madrs_10 + teed_100uW + time_100days',g,groups=g.visit)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit=model.fit(reml=True,method='powell',maxiter=2000,disp=False)
            check=model.fit(reml=True,method='lbfgs',start_params=fit.params,maxiter=2000,disp=False)
        assert fit.converged and check.converged and abs(check.llf-fit.llf)<1e-4
        ci=fit.conf_int()
        for term,beta in fit.fe_params.items():
            rows.append(dict(hemisphere=hemisphere,feature=feature,term=term,coefficient=beta,se=fit.bse[term],ci_low=ci.loc[term,0],ci_high=ci.loc[term,1],p_value=fit.pvalues[term]))
        diagnostics.append(dict(hemisphere=hemisphere,feature=feature,n=len(g),stays=g.visit.nunique(),converged=fit.converged,visit_variance=fit.cov_re.iloc[0,0],residual_variance=fit.scale,optimizer_ll_difference=check.llf-fit.llf,max_optimizer_beta_difference=max(abs(check.fe_params-fit.fe_params)),warnings='; '.join(str(w.message) for w in caught)))
        summaries.append(f'{hemisphere}: {feature}\n{fit.summary()}')
pd.DataFrame(rows).to_csv(OUT/'coefficients.csv',index=False)
pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
(OUT/'model_summaries.txt').write_text('\n\n'.join(summaries))
print(pd.DataFrame(rows).to_string(index=False))
print(pd.DataFrame(diagnostics).to_string(index=False))
