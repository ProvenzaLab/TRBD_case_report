"""Compare right sensing configurations during the pipeline's Day -1 baseline."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text
import argparse
from itertools import combinations
import json
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import permutation_test
from statsmodels.stats.multitest import multipletests

from config import SOURCE_SPECTRA, FIGURES, OURA, SLEEP_ONSET
from fit_daytime_spectral_features import (
    _local_index, _load_sleep_onset_intervals, _oura_sleep_stages,
    _stage_exclusion_intervals, _overlap_mask, _fit_psd_chunk,
    FIT_RANGE, STIM_SPLIT_TIMESTAMP, STIM_OFF_LABEL,
)
from plot_daytime_psd_and_features import _median_5min_features

CONFIGS = {'0–2': 'ZERO_TWO', '0–3': 'ZERO_THREE', '1–3': 'ONE_THREE'}
FEATURES = ['aperiodic_offset', 'low_beta_band_power_sum']
PREFIX = 'right_neural_features_by_contact_configuration_day_minus_1'
SEED = int(_private_text('{{PRIVATE_VALUE_051}}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true')
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    cache = FIGURES / f'{PREFIX}_10s.csv'
    audit_path = FIGURES / f'{PREFIX}_coverage.json'
    if cache.exists() and not args.refit:
        raw = pd.read_csv(cache)
    else:
        oura = pd.read_pickle(OURA)
        sleep = _load_sleep_onset_intervals(SLEEP_ONSET)
        rows, audit = [], []
        for label, name in CONFIGS.items():
            source = SOURCE_SPECTRA / _private_text('{{PRIVATE_VALUE_003}}_{{PRIVATE_VALUE_037}}/LFP/clean') / f'spectra_highres_spectra_{name}_RIGHT.pkl'
            with source.open('rb') as handle:
                spectrum = pickle.load(handle)['df_spec'].copy()
            spectrum.index = _local_index(spectrum.index)
            spectrum = spectrum.sort_index().loc[lambda d: d.index <= STIM_SPLIT_TIMESTAMP]
            spectrum.columns = pd.to_numeric(spectrum.columns)
            spectrum = spectrum.loc[:, (spectrum.columns >= 0) & (spectrum.columns <= 100)]
            spectrum = spectrum.resample('10s').mean()
            stages = _oura_sleep_stages(oura, spectrum.index.min(), spectrum.index.max())
            spectrum = spectrum.loc[~_overlap_mask(spectrum.index, sleep + _stage_exclusion_intervals(stages))]
            frequencies = spectrum.columns.to_numpy(dtype=float)
            mask = (frequencies >= FIT_RANGE[0]) & (frequencies <= FIT_RANGE[1])
            assert np.allclose(np.diff(frequencies[mask]), .1)
            result = _fit_psd_chunk(spectrum, frequencies[mask], mask, 'RIGHT', 1, STIM_OFF_LABEL, np.nan)
            frame = pd.DataFrame(result['window_features'])
            frame['configuration'] = label
            rows.append(frame)
            audit.append(dict(configuration=label, source=str(source), attempted=result['n_attempted'],
                              successful=result['n_successful'], invalid=result['n_skipped_invalid'],
                              failed=result['n_failed'], first=frame.datetime.min(), last=frame.datetime.max()))
            print(audit[-1], flush=True)
        raw = pd.concat(rows, ignore_index=True)
        raw.to_csv(cache, index=False)
        audit_path.write_text(json.dumps(audit, indent=2) + '\n')
    frames = []
    for label in CONFIGS:
        selected = raw.loc[raw.configuration.eq(label), ['datetime', 'date', 'hemisphere', 'visit'] + FEATURES]
        med = _median_5min_features(selected)
        med['configuration'] = label
        frames.append(med)
    med = pd.concat(frames, ignore_index=True)
    # A common time support makes all boxes and tests use the same recordings.
    wide = med.pivot(index='datetime', columns='configuration', values=FEATURES).dropna()
    med = med[med.datetime.isin(wide.index)].copy()
    if len(wide) < 2:
        raise ValueError('Fewer than two common five-minute bins')
    med.to_csv(FIGURES / f'{PREFIX}_5min.csv', index=False)
    rng = np.random.default_rng(SEED)
    tests = []
    for feature in FEATURES:
        for a, b in combinations(CONFIGS, 2):
            x, y = wide[feature][a].to_numpy(), wide[feature][b].to_numpy()
            result = permutation_test((y-x,), lambda d, axis: np.mean(d, axis=axis),
                                      permutation_type='samples', alternative='two-sided',
                                      n_resamples=9999, batch=128, rng=rng)
            tests.append(dict(feature=feature, configuration_a=a, configuration_b=b,
                              n_pairs=len(x), mean_a=x.mean(), mean_b=y.mean(),
                              mean_difference_b_minus_a=(y-x).mean(), p_value=result.pvalue))
    stats = pd.DataFrame(tests)
    stats['q_bh'] = stats.groupby('feature').p_value.transform(lambda p: multipletests(p, method='fdr_bh')[1])
    stats.to_csv(FIGURES / f'{PREFIX}_permutation_stats.csv', index=False)
    med.groupby('configuration')[FEATURES].agg(['count','mean','median','std']).to_csv(FIGURES / f'{PREFIX}_summary.csv')
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                         'font.size':7, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.5})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.6))
    colors = plt.get_cmap('viridis')([.15, .5, .85])
    for ax, feature, title, ylabel in zip(axes, FEATURES,
            ['Right aperiodic offset', 'Right low-beta power'],
            ['Aperiodic offset', 'Aperiodic-adjusted power sum (13–20 Hz)']):
        arrays = [wide[feature][c].to_numpy() for c in CONFIGS]
        boxes = ax.boxplot(arrays, positions=np.arange(3), widths=.5, patch_artist=True,
                           showfliers=False, showmeans=True,
                           medianprops={'color':'gray','linewidth':.7},
                           meanprops={'marker':'^','markerfacecolor':'green','markeredgecolor':'none','markersize':4})
        for box, color in zip(boxes['boxes'], colors):
            box.set_facecolor(color)
        ax.set_xticks(range(3), [f'{c}\nn={len(wide)}' for c in CONFIGS])
        ax.set_xlabel('Right sensing contacts')
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', fontsize=8, weight='bold')
        lo, hi = ax.get_ylim()
        span = hi-lo
        for lane, row in enumerate(stats[stats.feature.eq(feature)].itertuples()):
            i, j = list(CONFIGS).index(row.configuration_a), list(CONFIGS).index(row.configuration_b)
            h = hi + span*(.07+.16*lane)
            ax.plot([i,i,j,j], [h,h+.025*span,h+.025*span,h], color='.25', lw=.5)
            ax.text((i+j)/2, h+.035*span, f'p={row.p_value:.3g}; q={row.q_bh:.3g}', ha='center', va='bottom', fontsize=6)
        ax.set_ylim(lo, hi+.65*span)
    fig.suptitle('Day −1 · right neural features by contact configuration', fontsize=9)
    fig.text(.5, .025, 'Daytime · matched 5-minute medians · paired permutation tests (9,999 resamples)\n'
             'BH correction separately per feature · boxes: median/IQR; triangles: mean', ha='center', fontsize=6)
    fig.tight_layout(rect=[0,.11,1,.94], w_pad=2)
    for ext in ['pdf','png']:
        fig.savefig(FIGURES / f'{PREFIX}.{ext}', dpi=300)
    plt.close(fig)
    (FIGURES / f'{PREFIX}_methods.txt').write_text(
        _private_text(f'Right hemisphere; configurations 0–2, 0–3, 1–3. Baseline follows the existing pipeline: {STIM_OFF_LABEL}, timestamps through {STIM_SPLIT_TIMESTAMP.isoformat()} inclusive; this label is a baseline condition, not strictly the {{{{PRIVATE_VALUE_052}}}} calendar day. Reuses cached channel Welch PSDs and existing daytime Specparam fitting and sleep exclusions. Fixed aperiodic model, 1–100 Hz, no peaks. Low beta is the linear PSD minus fitted linear aperiodic PSD summed over 13–20 Hz inclusive, in original linear power units (not dB). Ten-second fits aggregated to five-minute medians without a minimum successful fit count. Only bins with both features available for all three configurations are retained. Pairwise two-sided paired sign-flip permutation tests of the mean within-bin difference; 9,999 resamples or exact enumeration when possible; seed {{{{PRIVATE_VALUE_051}}}}. BH correction over the three comparisons separately per feature. Raw p and adjusted q shown. Temporal dependence across bins is not modeled; exploratory inference.\n'))
    print(stats.to_string(index=False))
    print(f'Common five-minute bins: {len(wide)}')


if __name__ == '__main__':
    main()
