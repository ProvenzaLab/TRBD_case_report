"""Daytime five-minute feature LMMs using bipolar-impedance TEED proxy.

Run from any directory. No sleep-state covariate. Visit is the NBU stay,
so preactivation and first stimulation share visit 1. TEED is mean power,
in microwatts, using latest prior mean 0-2a/b/c impedance. This is a proxy
for stimulation energy, not a reconstruction of the multi-contact circuit.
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
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis_results' / 'teed_time_lmm'
IMP = Path('/scratch/timonmerk/get_data_NBU/perceptparser/clean/impedance_control_analysis/impedance_values_bipolar_TRBD001.csv')
ACTIVATION = pd.Timestamp(_private_text('{{PRIVATE_VALUE_034}}')).tz_convert('UTC')
VISITS = {1: 'day -1/day 0', 2: 'week 1', 3: 'month 6', 4: 'month 9', 5: 'year 1'}


def build_model_data():
    f = pd.read_csv(ROOT / 'analysis_results/daytime_specparam_10s_features.csv')
    f['timestamp'] = pd.to_datetime(f.datetime, utc=True)
    features = [c for c in f if c.startswith('aperiodic_') or c.endswith('_band_power_sum')]
    settings = pd.read_csv(ROOT / 'stim-parameters/stim_setting_durations_all_visits.csv')
    # Collapse repeated day/night fragments of the same stimulation setting.
    settings = settings.drop_duplicates(['visit', 'hemisphere', 'setting_start'])
    settings['start'] = pd.to_datetime(settings.setting_start, utc=True)
    settings['end'] = pd.to_datetime(settings.setting_end, utc=True, format='ISO8601')
    imp = pd.read_csv(IMP).drop_duplicates()
    imp['imp_time'] = pd.to_datetime(imp.SessionDate, utc=True)
    imp['hemisphere'] = imp.Hemisphere.str.lower()
    imp = imp.groupby(['hemisphere', 'imp_time'], as_index=False).ResultValue.mean()
    parts = []
    for (visit, hemi), g in f.groupby(['visit', 'hemisphere']):
        s = settings[(settings.visit == VISITS[visit]) & (settings.hemisphere == hemi)].sort_values('start')
        # Feature timestamps are floored 10-s spectral window starts: match the
        # 10-s bin containing each programming transition to the new setting.
        s = s.assign(setting_bin=s.start.dt.floor('10s'))
        g = pd.merge_asof(g.sort_values('timestamp'), s[['setting_bin', 'end', 'stim_status', 'stim_amplitude_mA', 'pulse_width_us', 'frequency_Hz']], left_on='timestamp', right_on='setting_bin', direction='backward')
        if g.stim_status.isna().any() or (g.timestamp >= g.end).any():
            raise ValueError('Missing stimulation coverage')
        z = imp[imp.hemisphere == hemi].sort_values('imp_time')
        g = pd.merge_asof(g.sort_values('timestamp'), z[['imp_time', 'ResultValue']], left_on='timestamp', right_on='imp_time', direction='backward')
        if g.ResultValue.isna().any():
            raise ValueError('Missing prior impedance')
        g['impedance_ohm'] = g.ResultValue
        # I[mA]^2 * R[ohm] * PW[us] * frequency[Hz] / 1e6 = microwatts.
        g['teed_uW'] = g.stim_amplitude_mA**2 * g.impedance_ohm * g.pulse_width_us * g.frequency_Hz / 1e6
        g.loc[g.stim_status.str.lower() == 'off', 'teed_uW'] = 0
        g['impedance_age_days'] = (g.timestamp-g.imp_time).dt.total_seconds()/86400
        parts.append(g)
    f = pd.concat(parts, ignore_index=True)
    f['window'] = f.timestamp.dt.floor('5min')
    keys = ['visit', 'date', 'hemisphere', 'window']
    agg = {c: 'median' for c in features}
    agg.update(teed_uW='mean', stim_amplitude_mA='mean', madrs='median', impedance_ohm='mean', impedance_age_days='max', timestamp='mean')
    b = f.groupby(keys).agg(agg).reset_index()
    b['n_10s'] = f.groupby(keys).size().to_numpy()
    b['days_since_activation'] = (b.timestamp-ACTIVATION).dt.total_seconds()/86400
    b['time_100days'] = b.days_since_activation/100
    b['teed_100uW'] = b.teed_uW/100
    return b, features


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b, features = build_model_data()
    b.to_csv(OUT/'five_minute_model_data.csv', index=False)
    records, diagnostics = [], []
    summaries = []
    for feature in features:
        d = b.dropna(subset=[feature, 'time_100days', 'teed_100uW'])
        # Powell avoids the singular zero-variance solution sometimes returned
        # by L-BFGS for this small number of groups. Optimize REML directly.
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            fit = smf.mixedlm(f'{feature} ~ time_100days + teed_100uW + C(hemisphere)', d, groups=d.visit).fit(reml=True, method='powell', maxiter=2000, disp=False)
        ci = fit.conf_int()
        for term, value in fit.fe_params.items():
            records.append(dict(feature=feature, term=term, coefficient=value, se=fit.bse[term], ci_low=ci.loc[term, 0], ci_high=ci.loc[term, 1], p_value=fit.pvalues[term]))
        diagnostics.append(dict(feature=feature, n=len(d), visits=d.visit.nunique(), converged=fit.converged, random_intercept_variance=fit.cov_re.iloc[0,0], residual_variance=fit.scale, loglik=fit.llf, warnings='; '.join(str(w.message) for w in ws)))
        summaries.append(str(fit.summary()))
    results = pd.DataFrame(records)
    for term in results.term.unique():
        mask = results.term == term
        results.loc[mask, 'q_bh_across_features'] = multipletests(results.loc[mask, 'p_value'], method='fdr_bh')[1]
    results.to_csv(OUT/'coefficients.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv', index=False)
    (OUT/'model_summaries.txt').write_text('\n\n'.join(summaries))
    print(results.pivot(index='feature', columns='term', values='coefficient').to_string())
    print(pd.DataFrame(diagnostics).to_string(index=False))
    print(b.groupby(['visit','hemisphere']).agg(n=('window','size'),teed_min=('teed_uW','min'),teed_max=('teed_uW','max'),imp_age_max=('impedance_age_days','max')).to_string())


if __name__ == '__main__':
    main()
