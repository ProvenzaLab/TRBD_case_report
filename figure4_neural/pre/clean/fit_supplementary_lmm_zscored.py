"""Fit hemisphere-specific LMMs and plot all nine neural features.

Raw fixed-effect coefficients with 95% Wald CIs. TEED is scaled per 100 uW,
time per 100 days, MADRS per 10 points higher. Visit is a random intercept.
"""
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
OUT=SOURCE/'all_features_with_time_zscored'
FIG=ROOT/'analysis_results/figures'
FEATURES=[('aperiodic_offset','Aperiodic\noffset'),('aperiodic_exponent','Aperiodic\nexponent'),('delta_band_power_sum','Delta\npower'),('theta_band_power_sum','Theta\npower'),('alpha_band_power_sum','Alpha\npower'),('low_beta_band_power_sum','Low-beta\npower'),('high_beta_band_power_sum','High-beta\npower'),('low_gamma_band_power_sum','Low-gamma\npower'),('high_gamma_band_power_sum','High-gamma\npower')]
TERMS=['teed_z','time_z','madrs_z']
COLORS=['#3B78A4','#D18A36','#8B5A9F']


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(SOURCE/'model_data.csv')
    assert len(d)==846 and d.groupby('hemisphere').size().eq(423).all()
    assert not ((d.visit==2)&(d.stim_amplitude_mA==0)).any()
    assert (d.loc[d.segment=='day -1','teed_uW']==0).all()
    rows=[];diagnostics=[];summaries=[];scaling=[];data_parts=[]
    for hemisphere,g in d.groupby('hemisphere'):
        g=g.copy()
        for raw,z in [('teed_uW','teed_z'),('days_since_activation','time_z'),('madrs','madrs_z')]:
            mean=g[raw].mean();sd=g[raw].std(ddof=1)
            g[z]=(g[raw]-mean)/sd
            assert abs(g[z].mean())<1e-12 and abs(g[z].std(ddof=1)-1)<1e-12
            scaling.append(dict(hemisphere=hemisphere,predictor=raw,z_column=z,mean=mean,sd=sd,ddof=1,n=len(g)))
        data_parts.append(g)
        for feature,_ in FEATURES:
            model=smf.mixedlm(f'{feature} ~ madrs_z + teed_z + time_z',g,groups=g.visit)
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
    pd.DataFrame(scaling).to_csv(OUT/'predictor_scaling.csv',index=False)
    pd.concat(data_parts).to_csv(OUT/'model_data_zscored.csv',index=False)
    c=pd.DataFrame(rows)
    c.to_csv(OUT/'coefficients.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    (OUT/'model_summaries.txt').write_text('\n\n'.join(summaries))
    print('Saved standardized fits to', OUT)


if __name__=='__main__':
    main()
