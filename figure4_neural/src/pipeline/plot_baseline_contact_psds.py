"""Mean daytime baseline PSDs by sensing contacts for both hemispheres."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text
import pickle
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import SOURCE_SPECTRA, FIGURES, OURA, SLEEP_ONSET
from fit_daytime_spectral_features import (
    _local_index, _load_sleep_onset_intervals, _oura_sleep_stages,
    _stage_exclusion_intervals, _overlap_mask, STIM_SPLIT_TIMESTAMP,
)
from analyze_baseline_contact_configurations import CONFIGS

PREFIX = 'mean_psd_by_contact_configuration_day_minus_1'


def main():
    oura = pd.read_pickle(OURA)
    sleep = _load_sleep_onset_intervals(SLEEP_ONSET)
    spectra, coverage = {}, []
    for side in ['LEFT', 'RIGHT']:
        for label, contacts in CONFIGS.items():
            path = SOURCE_SPECTRA / _private_text('{{PRIVATE_VALUE_003}}_{{PRIVATE_VALUE_037}}/LFP/clean') / f'spectra_highres_spectra_{contacts}_{side}.pkl'
            with path.open('rb') as handle:
                frame = pickle.load(handle)['df_spec'].copy()
            frame.index = _local_index(frame.index)
            frame = frame.sort_index().loc[lambda d: d.index <= STIM_SPLIT_TIMESTAMP]
            frame.columns = pd.to_numeric(frame.columns)
            frame = frame.loc[:, (frame.columns >= 1) & (frame.columns <= 100)].resample('10s').mean()
            stages = _oura_sleep_stages(oura, frame.index.min(), frame.index.max())
            frame = frame.loc[~_overlap_mask(frame.index, sleep + _stage_exclusion_intervals(stages))]
            frame = frame.loc[np.isfinite(frame).all(axis=1) & frame.gt(0).all(axis=1)]
            spectra[side, label] = frame.groupby(frame.index.floor('5min')).mean()
            coverage.append(dict(hemisphere=side.lower(), configuration=label, source=str(path),
                                 valid_10s=len(frame), available_5min=len(spectra[side, label])))
    common = None
    for frame in spectra.values():
        common = frame.index if common is None else common.intersection(frame.index)
    if len(common) == 0:
        raise ValueError('No common daytime five-minute bins across all six channels')
    rows = []
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                         'font.size':8, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.6})
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharex=True, sharey=True)
    colors = plt.get_cmap('viridis')([.15, .5, .85])
    for ax, side in zip(axes, ['LEFT', 'RIGHT']):
        for (label, _), color in zip(CONFIGS.items(), colors):
            selected = spectra[side, label].loc[common]
            mean = selected.mean(axis=0)
            ax.semilogy(mean.index, mean.values, color=color, lw=1.1, label=label)
            rows.extend(dict(hemisphere=side.lower(), configuration=label, frequency_hz=float(f),
                             mean_psd=float(v), n_5min=len(common)) for f, v in mean.items())
        ax.set_title(f'{side.title()} hemisphere', loc='left', fontsize=9, weight='bold')
        ax.set_xlabel('Frequency (Hz)')
        ax.set_xlim(1, 100)
        ax.legend(title='Sensing contacts', frameon=False, fontsize=7, title_fontsize=7)
    axes[0].set_ylabel('Mean PSD (original signal units²/Hz)')
    fig.suptitle('Day −1 · mean daytime PSD by contact configuration', fontsize=10)
    fig.text(.5, .025, f'{len(common)} matched five-minute bins across all six channels · mean linear PSD within bins, then across bins',
             ha='center', fontsize=6.5)
    fig.tight_layout(rect=[0,.08,1,.94])
    for extension in ['pdf', 'png']:
        fig.savefig(FIGURES / f'{PREFIX}.{extension}', dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(FIGURES / f'{PREFIX}.csv', index=False)
    (FIGURES / f'{PREFIX}_methods.txt').write_text(
        f'Day −1 baseline follows the existing pipeline, through {STIM_SPLIT_TIMESTAMP.isoformat()} inclusive. '
        'Same cached 10-second Welch spectra, 10-second resampling and Oura/sleep-onset exclusions as the feature pipeline. '
        'Retain finite, positive PSDs over 1–100 Hz. Average linear PSDs within each five-minute bin; '
        'restrict to bins present for all six hemisphere/configuration combinations, then average bins equally. '
        f'{len(common)} common bins. Plot arithmetic mean linear PSD on a logarithmic y-axis; no aperiodic subtraction. '
        'Original signal units retained because calibrated physical units are not established here.\n')
    (FIGURES / f'{PREFIX}_coverage.json').write_text(json.dumps(dict(common_5min=len(common), channels=coverage), indent=2)+'\n')
    print(f'Common five-minute bins: {len(common)}')
    print(FIGURES / f'{PREFIX}.pdf')


if __name__ == '__main__':
    main()
