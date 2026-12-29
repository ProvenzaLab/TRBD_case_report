"""Signal analysis behind the cached data: spectrogram and band power of a night, stage PSDs, spindle detection.

Signals are the frames of recordings.channel_signal: time_ns, stage and x (µV), one row per sample.
"""
import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy import stats
from scipy.fft import next_fast_len

from .config import FS, SPINDLE_BAND
from .detect_spindles_cwt import detect_spindles
from .recordings import SECOND

# Night overview (Fig. 5b)
BANDS = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 12), 'sigma': (10, 16)}       # Hz
MAX_FREQ = 40               # Hz, of the spectrogram
DB_RANGE = (-30, 0)
AVERAGE_SEC = 30            # band power and hypnogram: one value per this many seconds
MIN_BAND_SEC = 10           # shortest continuous stretch band power is computed on

# PSDs (Fig. 5d, Supplementary Fig. 5)
PSD_STAGES = {0: 'Wake', 4: 'REM', 2: 'N2', 3: 'N3'}
PSD_WINDOW = 2 * FS

# Spindle detection
NREM = {2: 'N2', 3: 'N3'}
CUT = -99                   # stage given to samples removed by the manual review, so they are not searched
MIN_NREM_SEC = 2            # shortest stretch searched for spindles
MIN_DETECTABLE_MIN = 0.5    # detectable time a clock minute needs for a density


def split(breaks, n):
    """[start, stop) runs of n samples, split before each index of breaks."""
    edges = np.r_[0, breaks, n]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def continuous(sig, min_sec):
    """Stretches without a time gap of a second or more, at least min_sec long."""
    breaks = np.flatnonzero(np.diff(sig['time_ns'].to_numpy()) >= SECOND) + 1
    return [(a, b) for a, b in split(breaks, len(sig)) if b - a >= min_sec * FS]


# ── night overview ───────────────────────────────────────────────────────────

def spectrogram(sig):
    """Spectrogram (dB, clipped to DB_RANGE) of the median / MAD scaled signal in 1 s windows, one continuous stretch
    at a time. Returns (frequencies, [(start_s, end_s, dB array of frequency x time), ...])."""
    x = sig['x'].to_numpy(float)
    x = (x - np.median(x)) / np.median(np.abs(x - np.median(x)))
    limit = 20 * np.subtract(*np.percentile(x, [75, 25]))
    x = np.clip(x, -limit, limit)
    t = sig['time_ns'].to_numpy() / SECOND
    parts = []
    for a, b in split(np.flatnonzero(np.diff(sig['time_ns'].to_numpy()) > SECOND) + 1, len(sig)):
        if b - a < FS:
            continue
        f, _, power = sps.spectrogram(x[a:b], FS, nperseg=FS)
        with np.errstate(divide='ignore'):
            parts.append((t[a], t[b - 1], np.clip(10 * np.log10(power[f <= MAX_FREQ]), *DB_RANGE)))
    return f[f <= MAX_FREQ], parts


def per_bin(time_ns, values, how):
    """Series of values averaged ('mean') or first of ('first') every AVERAGE_SEC of clock time; index: bin start (s)."""
    bins = time_ns // (AVERAGE_SEC * SECOND)
    out = getattr(pd.Series(values).groupby(bins), how)().reindex(np.arange(bins[0], bins[-1] + 1))
    out.index = out.index * AVERAGE_SEC
    return out


def band_powers(sig):
    """Squared Hilbert envelope of the z-scored signal in each of BANDS, samples above its 99th percentile left out,
    averaged over AVERAGE_SEC."""
    x = stats.zscore(sig['x'].to_numpy(float))
    out = {}
    for name, band in BANDS.items():
        sos = sps.butter(4, band, btype='bandpass', fs=FS, output='sos')
        power = np.full(len(x), np.nan)
        for a, b in continuous(sig, MIN_BAND_SEC):
            filtered = sps.sosfiltfilt(sos, x[a:b])
            power[a:b] = np.abs(sps.hilbert(filtered, N=next_fast_len(b - a))[:b - a]) ** 2
        power[power > np.nanquantile(power, 0.99)] = np.nan
        out[name] = per_bin(sig['time_ns'].to_numpy(), power, 'mean')
    return pd.DataFrame(out)


# ── PSD ──────────────────────────────────────────────────────────────────────

def stage_psd(sig, stage):
    """Welch PSD (2 s Hann windows, half overlapping) of one stage, NaN samples left out. No window spans a gap, a cut
    or a stage change; stretches are averaged by their number of windows. Returns (frequencies, PSD, samples) or None."""
    x, stages = sig['x'].to_numpy(float), sig['stage'].to_numpy()
    valid = ~np.isnan(x) & (stages == stage)
    new = np.flatnonzero((np.diff(valid.astype(int)) != 0) | (np.diff(sig['time_ns'].to_numpy()) > 1.5 * SECOND / FS))
    psds, weights, n = [], [], 0
    for a, b in split(new + 1, len(sig)):
        if not valid[a] or b - a < PSD_WINDOW:
            continue
        f, psd = sps.welch(x[a:b], fs=FS, nperseg=PSD_WINDOW, noverlap=PSD_WINDOW // 2, window='hann')
        psds.append(psd)
        weights.append(1 + (b - a - PSD_WINDOW) // (PSD_WINDOW // 2))
        n += b - a
    return (f, np.average(psds, axis=0, weights=weights), n) if psds else None


# ── spindles ─────────────────────────────────────────────────────────────────

def nrem_spans(sig, stages):
    """N2/N3 runs of one stage in the detector's format. segment_index numbers the continuous stretches, so the
    detector never joins signal across a time gap."""
    spans = []
    for k, (a, b) in enumerate(continuous(sig, MIN_NREM_SEC)):
        nrem = np.isin(stages[a:b], list(NREM))
        for c, d in split(np.flatnonzero(np.diff(nrem.astype(int))) + 1, b - a):
            if not nrem[c] or d - c < MIN_NREM_SEC * FS:
                continue
            for e, f in split(np.flatnonzero(np.diff(stages[a + c:a + d])) + 1, d - c):
                spans.append(dict(start=a + c + e, stop=a + c + f, stage=NREM[int(stages[a + c + e])], segment_index=k))
    return spans


def find_spindles(sig, cut):
    """CWT spindles of a night's N2 and N3 with the cut samples left out (one threshold for both stages).

    Returns (events, minutes, summary) with the columns of the tables in data/, without the channel's names."""
    stages = np.where(cut, CUT, sig['stage'])
    t = sig['time_ns'].to_numpy()
    found, _, context, traces = detect_spindles(sig['x'].to_numpy(float), FS, epochs=nrem_spans(sig, stages),
                                                spindle_band=SPINDLE_BAND)
    detectable = np.zeros(len(sig), bool)       # where the detector could find a spindle: not at the edge of a stretch
    for b in context['bouts']:
        detectable[b['start']:b['stop']] = traces['allowed'][b['concat_start']:b['concat_stop']]

    e = pd.DataFrame(found, columns=['stage', 'start', 'stop', 'duration_ms', 'frequency', 'peak_amplitude', 'rms'])
    center = ((e['start'] + e['stop']) // 2).astype(int)
    events = pd.DataFrame({
        'stage': e['stage'], 'center_s': t[center] / SECOND, 'duration_s': e['duration_ms'] / 1000,
        'frequency_hz': e['frequency'], 'peak_amplitude_uv': e['peak_amplitude'], 'rms_uv': e['rms'],
        'start_idx': e['start'], 'end_idx': e['stop'], 'center_idx': center}).sort_values('center_idx', ignore_index=True)

    minute = 60 * SECOND
    first = t[0] // minute
    bins = t // minute - first
    n = bins[-1] + 1
    minutes = pd.DataFrame({'minute_s': (first + np.arange(n)) * 60. + 30,
                            'detectable_min': np.bincount(bins[detectable], minlength=n) / FS / 60,
                            'n_spindles': np.bincount(bins[events['center_idx']], minlength=n)})
    minutes = minutes[minutes['detectable_min'] >= MIN_DETECTABLE_MIN].reset_index(drop=True)
    minutes['density_per_min'] = minutes['n_spindles'] / minutes['detectable_min']

    nrem = sig['stage'].isin(NREM).to_numpy()
    total = detectable.sum() / FS / 60
    summary = dict(nrem_min=nrem.sum() / FS / 60, cut_min=(nrem & cut).sum() / FS / 60, detectable_min=total,
                   n_spindles=len(events), density_per_min=len(events) / total if total else np.nan)
    return events, minutes, summary
