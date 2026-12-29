"""Access to the night recordings, which are not shared. Only cache_signals.py and redetect_spindles.py need them.

A recording is a parquet file with the columns CT_times (time of each sample), stage (0 wake, 1-3 N1-N3, 4 REM,
-1 artifact) and one column per channel, sampled at FS, in <recordings>/**/sleep/**/<visit>/:
    cgx*_df_clean.parq              EEG channels, 30 s epochs of outlying power removed
    *lfp_merged_df_clean.parq       LFP channels, likewise
    the same names without _clean   before that removal
<recordings> is given in local_paths.json (see local_paths.example.json), in this package's folder or the one above it.
"""
import json
from functools import lru_cache
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import HERE, TIMEZONE, VISITS

PATTERNS = {'EEG': 'cgx*_df_clean.parq', 'LFP': '*lfp_merged_df_clean.parq'}
PATHS_FILE = 'local_paths.json'
SECOND = 10 ** 9                # ns


@lru_cache
def clean_files(signal):
    paths = next((p for p in (HERE / PATHS_FILE, HERE.parent / PATHS_FILE) if p.exists()), None)
    if paths is None:
        raise SystemExit(f'{HERE / PATHS_FILE} is missing: copy local_paths.example.json and enter the folder of the '
                         'recordings')
    root = Path(json.loads(paths.read_text())['recordings'])
    if not root.exists():
        raise SystemExit(f'The recordings folder {root} cannot be reached: is the drive connected?')
    print(f'Searching {root} for {signal} recordings')
    return [Path(fp) for fp in glob(f'{root}/**/sleep/**/{PATTERNS[signal]}', recursive=True)]


def find_recording(visit, signal, channels, clean=True):
    """The one file of a visit holding these channels; clean=False gives its version before epoch rejection."""
    folder = VISITS[visit]['recording']
    found = [fp for fp in clean_files(signal) if fp.parent.name == folder
             and {'CT_times', 'stage', *channels} <= set(pq.read_schema(fp).names)]
    if len(found) != 1:
        raise FileNotFoundError(f'Expected one {signal} recording of {visit} (folder {folder!r}) with {channels}, '
                                f'found {[str(fp) for fp in found]}')
    return found[0] if clean else found[0].with_name(found[0].name.replace('_clean.parq', '.parq'))


def load(path, channels):
    """Recording in time order, with CT_times replaced by time_ns: ns from the local midnight inside the night (the
    start of the day the recording ends on)."""
    df = pd.read_parquet(path, columns=['CT_times', 'stage', *channels]).sort_values(
        'CT_times', kind='stable', ignore_index=True)
    clock = pd.to_datetime(df.pop('CT_times'), utc=True).dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    midnight = clock.iloc[-1].normalize()
    df['time_ns'] = (clock.to_numpy('datetime64[ns]') - np.datetime64(midnight, 'ns')).astype('int64')
    for ch in channels:
        df[ch] = to_microvolts(df[ch])
    return df


def to_microvolts(x):
    """A channel in µV, its unit judged from its size: some files hold volts, the EEG files 1e6 units per µV."""
    v = x.dropna().to_numpy(float)
    if not len(v):
        return x
    factor = 1e6 if 0 < np.median(np.abs(v)) < 1e-2 else 1.0        # volts
    if np.median(np.abs(v * factor - np.median(v * factor))) > 1e4:
        factor /= 1e6
    return x * factor if factor != 1 else x


def channel_signal(df, ch):
    """One channel's samples with signal (columns time_ns, stage, x), numbered from 0 as in the spindle table."""
    return df[['time_ns', 'stage', ch]].dropna(subset=[ch]).rename(columns={ch: 'x'}).reset_index(drop=True)


def check_alignment(sig, events, name):
    """The recording must be the one the spindle table was made from: each spindle's center sample has its time."""
    index = events['center_idx'].to_numpy()
    if len(index) and (index.max() >= len(sig) or np.abs(
            sig['time_ns'].to_numpy()[index] / SECOND - events['center_s'].to_numpy()).max() > 0.002):
        raise ValueError(f'{name}: the recording does not match data/spindle_events.csv (spindle times differ)')


def interval_mask(time_ns, intervals):
    """Mask of the samples inside the [start_s, end_s) stretches of data/artifact_intervals.csv."""
    mask = np.zeros(len(time_ns), bool)
    for start, end in intervals[['start_s', 'end_s']].to_numpy():
        a, b = np.searchsorted(time_ns, [round(start * SECOND), round(end * SECOND)])
        mask[a:b] = True
    return mask
