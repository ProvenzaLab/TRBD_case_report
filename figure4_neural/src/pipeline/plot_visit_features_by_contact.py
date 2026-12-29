"""Right visit-versus-baseline feature comparisons separately by sensing contacts."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text
import argparse
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import SOURCE_SPECTRA, FIGURES, OURA, SLEEP_ONSET
from fit_daytime_spectral_features import (
    _local_index, _load_sleep_onset_intervals, _oura_sleep_stages,
    _stage_exclusion_intervals, _overlap_mask, _fit_psd_chunk,
    FIT_RANGE, STIM_SPLIT_TIMESTAMP, STIM_OFF_LABEL, STIM_ON_LABEL,
)
from plot_daytime_psd_and_features import _median_5min_features, _permutation_p, _bh_adjust
from analyze_baseline_contact_configurations import CONFIGS, FEATURES
from plot_recording_contact_availability import VISITS

PREFIX = 'right_neural_features_by_visit_per_contact_5min'
LABELS = ['Day −1','Day 0','Week 1','Month 6','Month 9','Year 1']
COLORS = ['#440154','#414487','#2A788E','#22A884','#7AD151','#FDE725']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true')
    args = parser.parse_args()
    cache = FIGURES / f'{PREFIX}_10s.csv'
    if cache.exists() and not args.refit:
        raw = pd.read_csv(cache)
    else:
        oura = pd.read_pickle(OURA)
        sleep = _load_sleep_onset_intervals(SLEEP_ONSET)
        rows, audit = [], []
        for visit, (folder, _) in enumerate(VISITS, start=1):
            for label, name in CONFIGS.items():
                source = SOURCE_SPECTRA / folder / 'LFP/clean' / f'spectra_highres_spectra_{name}_RIGHT.pkl'
                if not source.exists():
                    continue
                with source.open('rb') as handle:
                    spectrum = pickle.load(handle)['df_spec'].copy()
                spectrum.index = _local_index(spectrum.index)
                spectrum = spectrum.sort_index()
                spectrum.columns = pd.to_numeric(spectrum.columns)
                spectrum = spectrum.loc[:, (spectrum.columns >= 0) & (spectrum.columns <= 100)]
                segments = [(folder[:10], spectrum, visit)]
                if visit == 1:
                    segments = [(STIM_OFF_LABEL,spectrum.loc[spectrum.index <= STIM_SPLIT_TIMESTAMP],0),
                                (STIM_ON_LABEL,spectrum.loc[spectrum.index > STIM_SPLIT_TIMESTAMP],1)]
                for day, segment, order in segments:
                    if segment.empty:
                        continue
                    segment = segment.resample('10s').mean()
                    stages = _oura_sleep_stages(oura, segment.index.min(), segment.index.max())
                    excluded = sleep + _stage_exclusion_intervals(stages)
                    if visit == 2:
                        excluded += [(pd.Timestamp(_private_text('{{PRIVATE_VALUE_032}}'),tz='America/Chicago'),
                                      pd.Timestamp(_private_text('{{PRIVATE_VALUE_033}}'),tz='America/Chicago'))]
                    segment = segment.loc[~_overlap_mask(segment.index,excluded)]
                    frequencies = segment.columns.to_numpy(dtype=float)
                    mask = (frequencies >= FIT_RANGE[0]) & (frequencies <= FIT_RANGE[1])
                    result = _fit_psd_chunk(segment, frequencies[mask], mask, 'RIGHT',visit,day,np.nan)
                    if result['window_features']:
                        frame = pd.DataFrame(result['window_features'])
                        frame['configuration'] = label
                        frame['visit_order'] = order
                        rows.append(frame)
                    audit.append(dict(configuration=label,date=day,source=str(source),attempted=result['n_attempted'],
                                      successful=result['n_successful'],invalid=result['n_skipped_invalid'],failed=result['n_failed']))
                    print(f'{label} {day}: {result["n_successful"]} fits',flush=True)
        raw = pd.concat(rows,ignore_index=True)
        raw.to_csv(cache,index=False)
        pd.DataFrame(audit).to_csv(FIGURES/f'{PREFIX}_fit_coverage.csv',index=False)
    frames = []
    for (config,order), group in raw.groupby(['configuration','visit_order']):
        med = _median_5min_features(group[['datetime','date','hemisphere','visit']+FEATURES])
        med['configuration'] = config
        med['visit_order'] = order
        med['visit_label'] = LABELS[int(order)]
        frames.append(med)
    med = pd.concat(frames,ignore_index=True)
    med.to_csv(FIGURES/f'{PREFIX}_data.csv',index=False)
    tests = []
    for config in CONFIGS:
        group = med[med.configuration.eq(config)]
        for feature in FEATURES:
            baseline = group.loc[group.visit_order.eq(0),feature].dropna().to_numpy()
            for order,g in group.groupby('visit_order'):
                values = g[feature].dropna().to_numpy()
                tests.append(dict(configuration=config,feature=feature,visit_order=order,visit=LABELS[int(order)],
                                  n=len(values),mean=values.mean(),std=values.std(),reference='Day −1',
                                  reference_n=len(baseline),mean_difference_vs_baseline=values.mean()-baseline.mean(),
                                  p_value=np.nan if order==0 else _permutation_p(baseline,values)))
    stats = pd.DataFrame(tests)
    # One correction family across every displayed visit-versus-baseline test.
    stats['q_bh'] = _bh_adjust(stats.p_value.to_numpy())
    stats.to_csv(FIGURES/f'{PREFIX}_stats.csv',index=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                         'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.5,'pdf.fonttype':42})
    fig,axes = plt.subplots(2,3,figsize=(9,5))
    for col,config in enumerate(CONFIGS):
        group = med[med.configuration.eq(config)]
        for row,feature in enumerate(FEATURES):
            ax = axes[row,col]
            orders = sorted(group.visit_order.unique())
            arrays = [group.loc[group.visit_order.eq(o),feature].dropna().to_numpy() for o in orders]
            boxes = ax.boxplot(arrays,positions=orders,widths=.55,patch_artist=True,showfliers=False,
                               showmeans=True,medianprops={'color':'gray','linewidth':.6},
                               boxprops={'linewidth':.5},whiskerprops={'linewidth':.5},capprops={'linewidth':.5},
                               meanprops={'marker':'^','markerfacecolor':'green','markeredgecolor':'none','markersize':3})
            for box,order in zip(boxes['boxes'],orders):
                box.set_facecolor(COLORS[int(order)]); box.set_alpha(.5)
            ax.set_xticks(range(6),LABELS,rotation=45,ha='right',fontsize=6)
            ax.set_xlim(-.6,5.6)
            for order in range(6):
                n = int(group.visit_order.eq(order).sum())
                ax.text(order,-.32,f'n={n}' if n else 'N/A',transform=ax.get_xaxis_transform(),ha='center',fontsize=5.5,color='.4')
            if row==0:
                ax.set_title(f'Right contacts {config}',loc='left',fontsize=8,weight='bold')
            if col==0:
                ax.set_ylabel('Right aperiodic offset' if row==0 else 'Right low-beta power sum\n(13–20 Hz; linear units)')
            lo,hi = ax.get_ylim(); span = max(hi-lo, .8 if row==0 else 15)
            comparisons = stats[stats.configuration.eq(config)&stats.feature.eq(feature)&stats.visit_order.ne(0)]
            for lane,result in enumerate(comparisons.itertuples()):
                h = hi+span*(.06+.15*lane)
                ax.plot([0,0,result.visit_order,result.visit_order],[h,h+.025*span,h+.025*span,h],color='.2',lw=.45)
                ax.text(result.visit_order/2,h+.035*span,f'q={result.q_bh:.3g}',ha='center',fontsize=5.5)
            ax.set_ylim(lo,hi+span*(.15+.15*len(comparisons)))
    for row_axes in axes:
        limits = (min(ax.get_ylim()[0] for ax in row_axes), max(ax.get_ylim()[1] for ax in row_axes))
        for ax in row_axes:
            ax.set_ylim(*limits)
    fig.suptitle('Right neural features by NBU visit and recording configuration',fontsize=10)
    fig.text(.5,.015,'Daytime · 5-minute medians · two-sided permutation tests vs Day −1 (10,000 resamples)\n'
             'BH correction across all displayed tests · triangles: means · N/A: no recording · temporal dependence not modeled',ha='center',fontsize=6)
    fig.tight_layout(rect=[0,.10,1,.95],h_pad=3,w_pad=1)
    for extension in ['pdf','png']:
        fig.savefig(FIGURES/f'{PREFIX}.{extension}',dpi=300)
    plt.close(fig)
    (FIGURES/f'{PREFIX}_methods.txt').write_text(
        _private_text(f'Each column is a right-hemisphere sensing configuration; rows are offset and low-beta power. Uses original channel PSDs and the existing fitting pipeline (fixed aperiodic fit, 1–100 Hz, no peaks), 10-second resampling, Oura and sleep-onset exclusions, {{{{PRIVATE_VALUE_053}}}} {{{{PRIVATE_VALUE_054}}}}–{{{{PRIVATE_VALUE_055}}}} exclusion, and five-minute median aggregation without minimum fit count. Day −1/Day 0 follow the original baseline/ON split at {STIM_SPLIT_TIMESTAMP.isoformat()}, not calendar days. All available daytime bins used separately for each configuration and visit. Missing configurations remain absent rather than substituting other contacts. Low-beta power sums linear PSD minus fitted linear aperiodic PSD over 13–20 Hz inclusive. Each available subsequent visit compared to Day −1 for the same configuration, using the original _permutation_p: independent two-sided label permutations, mean difference, 10,000 resamples, seed 42. BH correction across all valid tests in the displayed figure. No across-configuration tests. Five-minute bins are treated as independent; serial dependence and programming/time confounding are not modeled, so results are exploratory.\n'))
    print(stats.to_string(index=False))


if __name__=='__main__':
    main()
