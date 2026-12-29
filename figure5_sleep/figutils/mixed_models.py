"""Mixed models of a spindle feature against one night-level predictor at a time (Supplementary Fig. 3).

    value ~ predictor (+ contact, where the LFP of a hemisphere was recorded on several),  random intercept per night

Every spindle is one value, but a predictor has one value per night, so its slope is tested on a t distribution with
nights - 2 degrees of freedom. Standardized beta: slope x SD of the predictor across nights / SD of the feature.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

PREDICTORS = {'months': 'Months since DBS activation',
              'n2_ratio': 'N2 ratio (pct)',
              'n3_ratio': 'N3 ratio (pct)',
              'rem_ratio': 'REM ratio (pct)',
              'sleep_efficiency': 'Sleep efficiency (pct)',
              'dbs_amplitude_ma': 'DBS amplitude (mA)',
              'madrs': 'MADRS'}
FIT_METHODS = ['powell', 'nm', 'bfgs']      # REML optimizers tried in turn until one converges


def fit_model(df, predictor):
    """One model of df['value'] (columns visit, channel, value and the predictor), as a row of statistics."""
    formula = f'value ~ {predictor}' + (' + C(channel)' if df['channel'].nunique() > 1 else '')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # an optimizer that did not converge; the last one's result is reported
        result = smf.mixedlm(formula, df, groups=df['visit']).fit(reml=True, method=FIT_METHODS)
    nights = df.groupby('visit')[predictor].first()
    dof = len(nights) - 2
    beta, se = result.params[predictor], result.bse[predictor]
    margin = stats.t.ppf(0.975, dof) * se
    scale = nights.std() / df['value'].std()
    return dict(predictor=predictor, slope=beta, se=se, df=dof, p=2 * stats.t.sf(abs(beta / se), dof),
                std_beta=beta * scale, std_ci_low=(beta - margin) * scale, std_ci_high=(beta + margin) * scale,
                n_values=len(df), n_nights=len(nights), converged=bool(result.converged))


def fit_all(events, nights, feature):
    """Every predictor, for each EEG channel and each LFP hemisphere."""
    df = events.rename(columns={feature: 'value'})[['visit', 'signal', 'side', 'channel', 'value']]
    df = df.dropna(subset=['value']).merge(nights, on='visit')
    return pd.DataFrame([dict(signal=signal, side=side, **fit_model(g, p))
                         for (signal, side), g in df.groupby(['signal', 'side']) for p in PREDICTORS])
