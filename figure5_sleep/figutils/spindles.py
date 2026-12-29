"""The spindle tables in data/, and the values compared between visits."""
import numpy as np
import pandas as pd

from .config import DATA_DIR
from .stats import compare_with_baseline


def read(name):
    """A table of data/, with every float exactly as written (the seeded tests depend on the last digit)."""
    return pd.read_csv(DATA_DIR / name, float_precision='round_trip')


def load_events():
    """One row per spindle."""
    return read('spindle_events.csv')


def load_minutes():
    """One row per channel and clock minute with at least 0.5 min of detectable N2/N3."""
    return read('spindle_minutes.csv')


def load_summary():
    """Whole-night totals, one row per visit and channel."""
    return read('spindle_summary.csv')


def by_channel(table, column):
    """{(visit, channel): values} in the table's order."""
    return {key: g[column].dropna().to_numpy() for key, g in table.groupby(['visit', 'channel'], sort=False)}


def compare_frequency():
    """Spindle frequency of every visit against baseline: (statistics, difference distributions)."""
    return compare_with_baseline(by_channel(load_events(), 'frequency_hz'))


def compare_density():
    """Per-minute spindle density of every visit against baseline: (statistics, difference distributions)."""
    return compare_with_baseline(by_channel(load_minutes(), 'density_per_min'))


def whole_night_density(signal):
    """{(visit, side): spindles / detectable minutes}, a side's channels pooled."""
    s = load_summary()
    total = s[s['signal'] == signal].groupby(['visit', 'side'])[['n_spindles', 'detectable_min']].sum()
    return (total['n_spindles'] / total['detectable_min'].replace(0, np.nan)).to_dict()
