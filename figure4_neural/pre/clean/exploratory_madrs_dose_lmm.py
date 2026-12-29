"""Single-patient exploratory MADRS-versus-dose analysis, daytime only.

No causal or superiority claim is inferred from significance differences.
MADRS varies across only five stays. Dose is modeled both raw and separated
into within-stay and between-stay terms. Uncertainty is model based, without
AR residuals; visit-level correlations/OLS and leave-one-stay-out sensitivity
are supplied to expose limited independent clinical information.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from TEED_impedance_time_LMM_check import build_model_data

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'analysis_results/madrs_dose_exploratory'
FEATURES = ['aperiodic_offset', 'low_beta_band_power_sum']
DOSES = {'teed_uW': 100., 'stim_amplitude_mA': 1.}


def summarize(d):
    # Each hemisphere contributes equally to each stay summary, independent
    # of small differences in available window counts. Feature = median
    # within hemisphere, then mean across hemispheres. Dose = mean windows.
    h = d.groupby(['visit', 'hemisphere']).agg(
        madrs=('madrs', 'first'), teed_uW=('teed_uW', 'mean'),
        stim_amplitude_mA=('stim_amplitude_mA', 'mean'),
        aperiodic_offset=('aperiodic_offset', 'median'),
        low_beta_band_power_sum=('low_beta_band_power_sum', 'median'),
        n=('window', 'size'))
    return h, h.drop(columns='n').groupby('visit').mean()


def fit_lmm(data, feature, formula):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = smf.mixedlm(f'{feature} ~ {formula}', data, groups=data.visit).fit(
            reml=True, method='powell', maxiter=2000, disp=False)
    return fit, '; '.join(str(w.message) for w in caught)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, _ = build_model_data()
    # Missing postactivation label in stay 1: same assessment as its off
    # recording (MADRS=29), not a new independent clinical observation.
    assert (d.groupby('visit').madrs.nunique() == 1).all()
    d['madrs'] = d.groupby('visit').madrs.transform(lambda x: x.ffill().bfill())
    assert d.madrs.notna().all()
    d['madrs_10'] = d.madrs/10
    d['paired_window'] = d.visit.astype(str) + '_' + d.window.astype(str)
    d.to_csv(OUT/'five_minute_data.csv', index=False)
    h, v = summarize(d)
    h.to_csv(OUT/'visit_hemisphere_summary.csv')
    v.to_csv(OUT/'visit_summary.csv')
    correlations = []
    pairs = [('madrs', dose) for dose in DOSES] + [(feature, x) for feature in FEATURES for x in ['madrs', *DOSES]]
    for subset, frame in [('all', v), ('postactivation_windows', summarize(d[d.days_since_activation >= 0])[1])]:
        for x, y in pairs:
            r, p = pearsonr(frame[x], frame[y]); rho, sp = spearmanr(frame[x], frame[y])
            correlations.append(dict(subset=subset, x=x, y=y, n=len(frame), pearson_r=r, pearson_p=p, spearman_rho=rho, spearman_p=sp,
                                     predictor_vif=1/(1-r*r) if x=='madrs' and y in DOSES else np.nan))
    pd.DataFrame(correlations).to_csv(OUT/'visit_correlations.csv', index=False)
    coefficients, diagnostics, ols, loo = [], [], [], []
    summaries = []
    for dose, scale in DOSES.items():
        data = d.copy()
        data['dose'] = data[dose]/scale
        data['dose_between'] = data.groupby('visit').dose.transform('mean')
        data['dose_within'] = data.dose-data.dose_between
        for feature in FEATURES:
            for model, formula in {
                'madrs_only': 'madrs_10 + C(hemisphere)',
                'dose_only': 'dose + C(hemisphere)',
                'combined': 'madrs_10 + dose + C(hemisphere)',
                'within_between': 'madrs_10 + dose_between + dose_within + C(hemisphere)',
            }.items():
                fit, notes = fit_lmm(data, feature, formula)
                ci = fit.conf_int()
                for term, beta in fit.fe_params.items():
                    coefficients.append(dict(feature=feature, dose=dose, model=model, term=term,
                        coefficient=beta, se=fit.bse[term], ci_low=ci.loc[term,0], ci_high=ci.loc[term,1], p_value=fit.pvalues[term]))
                diagnostics.append(dict(feature=feature, dose=dose, model=model, n=len(data), stays=data.visit.nunique(),
                    converged=fit.converged, visit_variance=fit.cov_re.iloc[0,0], residual_variance=fit.scale, warnings=notes))
                summaries.append(f'{feature}, {dose}, {model}\n{fit.summary()}')
            # Five independent stay summaries: OLS has only 2 residual df.
            vv=v.assign(madrs_10=v.madrs/10, dose=v[dose]/scale)
            fit=smf.ols(f'{feature} ~ madrs_10 + dose',vv).fit()
            for term,beta in fit.params.items():
                ci=fit.conf_int()
                ols.append(dict(feature=feature,dose=dose,term=term,coefficient=beta,ci_low=ci.loc[term,0],ci_high=ci.loc[term,1],p_value=fit.pvalues[term],residual_df=fit.df_resid))
            for omitted in data.visit.unique():
                fit, notes = fit_lmm(data[data.visit != omitted],feature,'madrs_10 + dose + C(hemisphere)')
                loo.append(dict(feature=feature,dose=dose,omitted_visit=omitted,madrs_beta=fit.fe_params['madrs_10'],dose_beta=fit.fe_params['dose'],converged=fit.converged,warnings=notes))
    pd.DataFrame(coefficients).to_csv(OUT/'lmm_coefficients.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'lmm_diagnostics.csv',index=False)
    pd.DataFrame(ols).to_csv(OUT/'visit_level_ols.csv',index=False)
    pd.DataFrame(loo).to_csv(OUT/'leave_one_stay_out.csv',index=False)
    (OUT/'model_summaries.txt').write_text('\n\n'.join(summaries))
    fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for row,feature in enumerate(FEATURES):
        for col,x in enumerate(['madrs',*DOSES]):
            ax=axs[row,col]
            for visit,g in v.groupby(level=0):
                ax.scatter(g[x],g[feature],s=50)
                ax.annotate(str(visit),(g[x].iloc[0],g[feature].iloc[0]),xytext=(4,4),textcoords='offset points')
            ax.set_xlabel({'madrs':'MADRS','teed_uW':'Mean TEED proxy (µW)','stim_amplitude_mA':'Mean amplitude (mA)'}[x])
            ax.set_ylabel(feature.replace('_',' '))
            ax.grid(alpha=.2)
    fig.suptitle('Five NBU stays: daytime neural features, MADRS and dose\nNumbers identify stays; hemispheres contribute equally')
    fig.savefig(OUT/'visit_associations.png',dpi=180)
    co=pd.DataFrame(coefficients)
    print('VISIT SUMMARY\n',v.to_string())
    print('CORRELATIONS\n',pd.DataFrame(correlations).to_string(index=False))
    print('COMBINED MODELS\n',co[(co.model=='combined') & co.term.isin(['madrs_10','dose'])].to_string(index=False))
    print('SEPARATED MODELS\n',co[(co.model=='within_between') & co.term.isin(['madrs_10','dose_between','dose_within'])].to_string(index=False))
    print('LEAVE ONE STAY OUT\n',pd.DataFrame(loo).to_string(index=False))
    print('CONVERGENCE\n',pd.DataFrame(diagnostics).to_string(index=False))


if __name__=='__main__':
    main()
