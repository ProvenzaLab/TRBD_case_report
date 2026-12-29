"""Standalone, offline Harvard spindle detector (W. Coon's detect_spindles.m, CWT branch).

Copy just this file to use the detector. It requires only NumPy and SciPy.
The private numerical routines below are exported from the tested sleepm8 port;
no MATLAB, PyWavelets, sleepmod, models, network or device access is needed.
"""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import butter, filtfilt, find_peaks, sos2zpk, sosfiltfilt, welch

__all__ = ["detect_spindles"]


def detect_spindles(eeg_uv, fs, *, epochs=None, ch_names=None, matlab_compatible=False,
                    spindle_band=(10., 16.), **matlab_options):
    """Detect spindles independently on one or more native EEG channels.

    eeg_uv : array of microvolts, shape (samples,) or (samples, channels).
    fs : native sampling rate in Hz. The default 59–61 Hz notch needs fs > 122.
    epochs : for a full night, supply one stage string per complete 30-s epoch
        (use None for unscored), or native span dicts for gaps/partial recordings:
        {start, stop, stage, segment_index, epoch, stage_source}. start/stop are
        integer sample offsets, [start, stop). epoch (display ID), segment_index
        and stage_source default to i+1, 0 and "provided". Change segment_index
        at each restart. Only N2/N3 are eligible (N1 is excluded). If epochs=None, the entire
        input must be ONE physically continuous, already selected NREM interval;
        this function does not infer sleep stages. Supply unnotched data.

    Default returns (events, rejected_at_joins, context, traces). Each event's
    start/peak/stop are zero-based on the ORIGINAL clock; stop is exclusive.
    For seconds divide by fs. CH1/CH2/... follow the input column order unless
    ch_names is given. traces["power"] and traces["coeff_real"] instead index
    concatenated NREM samples; context["bouts"] maps them back. Power threshold
    per channel is 9 × median(smoothed real(CWT)**2 on valid NREM interiors).
    Accepts durations >=400 and <3000 ms. A record with no eligible interior
    (including an all-Wake record) raises ValueError: no threshold can be fit.

    matlab_compatible=True instead applies the historical MATLAB decision rules
    to the supplied samples as-is: no notch, stage selection, join mask or DC
    subtraction is added, and final duration must be >400 ms by default. Supply
    identically preprocessed data for comparisons. Returns (records, traces),
    per-channel dictionaries with MATLAB's one-based inclusive sample fields
    and complex CWT. Optional MATLAB keywords include ampl_factor, minmaxdurs
    (ms), manualthreshs, do_wavelet (post-detection descriptors only) and
    empty_policy ("raise" matches the original; "empty" returns an empty result).
    The optional frequency/drift descriptors do not have detector-level parity.

    spindle_band (Hz) is used only for the descriptive per-event features added
    to each default-mode event; it does not change which events are detected:
      peak_amplitude (signed band-passed µV at max |.|), mean_amplitude, ptp_amplitude,
      rms, frequency (Welch peak in band), n_oscillations, abs_sigma_power (log10 µV²),
      rel_sigma_power (band / 1-30 Hz), and the detector's own morphology:
      candidate_peak_power, symmetry, filt_/raw_ peak and trough indices and values,
      env_peak_idx and env_peak_raw_uv. All indices are zero-based on the original clock.
    """
    x = np.asarray(eeg_uv)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.size or np.iscomplexobj(x) or x.shape[0] < x.shape[1]:
        raise ValueError("Expected real EEG in samples × channels, in µV")
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected a positive finite sample rate")
    labels = [f"CH{i+1}" for i in range(x.shape[1])] if ch_names is None else (
        [ch_names] if isinstance(ch_names, str) else list(ch_names))
    if (len(labels) != x.shape[1] or not all(isinstance(s, str) and s for s in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Provide one distinct channel name per column")
    if matlab_compatible:
        if epochs is not None:
            raise ValueError("MATLAB reference mode takes the supplied samples as-is, not a hypnogram")
        matlab_options.setdefault("inclusive_min_duration", False)
        return _detect_spindles(x, labels, fs, **matlab_options)
    if matlab_options:
        raise TypeError(f"Options only for matlab_compatible=True: {', '.join(matlab_options)}")

    assumed = epochs is None
    if assumed:
        # The canonical mask uses stage codes internally. Never report an
        # invented N2 stage for an interval the caller identified only as NREM.
        spans = [dict(start=0, stop=len(x), stage="N2", stage_source="assumed_nrem")]
    else:
        if isinstance(epochs, (str, bytes)):
            raise ValueError("Pass a sequence of stages (e.g., ['N2']), not a single string")
        seq = list(epochs)
        if seq and all(isinstance(e, Mapping) for e in seq):
            spans = [dict(e) for e in seq]  # canonical mapping annotates its private copy
        elif seq and all(isinstance(s, str) or s is None for s in seq):
            n = round(30*fs)
            if n != 30*fs or n*len(seq) != len(x):
                raise ValueError("30-second stage list must cover the EEG exactly; otherwise use sample spans")
            spans = [dict(start=i*n, stop=(i+1)*n, stage=s) for i,s in enumerate(seq)]
        else:
            raise ValueError("Expected a nonempty sequence of stages or native epoch span dicts")
    for i,e in enumerate(spans, 1):
        if not {"start","stop","stage"} <= e.keys():
            raise ValueError("Each epoch span requires start, stop and stage")
        if (not all(isinstance(e[k], (int,np.integer)) for k in ("start","stop"))
                or not 0 <= e["start"] < e["stop"] <= len(x)):
            raise ValueError("Invalid [start, stop) native sample bounds")
        if e["stage"] is not None:
            if not isinstance(e["stage"], str):
                raise ValueError("Use stage strings, not a numeric hypnogram")
            stage = e["stage"].strip().upper()
            if stage not in {"N1","N2","N3","W","WAKE","R","REM","ART","ARTIFACT","UNKNOWN","UNSCORED"}:
                raise ValueError(f"Unrecognized stage: {stage!r}; use None for an unscored interval")
            e["stage"] = stage
        e.setdefault("epoch", i)
        e.setdefault("segment_index", 0)
        e.setdefault("stage_source", "provided")
    events, rejected, context, traces = _detect_nrem(x, spans, fs, spindle_band=spindle_band)
    if assumed:
        for event in events:
            event["stage"] = "NREM"
    if ch_names is not None:
        names = {f"CH{i+1}": name for i,name in enumerate(labels)}
        for row in [*events, *rejected, *context["channel_checks"]]:
            row["channel"] = names[row["channel"]]
    return events, rejected, context, traces


# BEGIN GENERATED NUMERICS — refresh with scripts/export_standalone_spindles.py


# From sleepmod/harvard_cwt.py


def _detector_scale(fs):
    """Result of ``scal2frq(13.5,'cmor13.5-0.5',1/fs)`` used as a scale."""
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be positive and finite")
    # centfrq for this mother is 0.5 cycles per unit time. The MATLAB
    # source uses the scale-to-pseudofrequency formula in reverse.
    return 0.5 / (13.5 * (1.0 / fs))


def _legacy_cmor(x, scale, bandwidth=13.5, center=0.5, *, conjugate=False):
    """One row of legacy ``cwt`` for a real-valued vector; no edge extension.

    The default is the legacy scale/name CWT actually returned by MATLAB
    R2026a Update 4 (also the archived R2015b convention). Set
    ``conjugate=True`` to match PyWavelets 1.6 or the first Octave shim's
    complex coefficients. The detector uses only the real part: for real
    EEG this choice does not affect power, thresholds or accepted events.
    """
    x = np.asarray(x)
    if x.ndim != 1 or x.size == 0 or np.iscomplexobj(x):
        raise ValueError("expected a nonempty 1D real input")
    if not all(np.isfinite(v) and v > 0 for v in (scale, bandwidth, center)):
        raise ValueError("scale, bandwidth and center must be positive and finite")
    x = x.astype(np.float64, copy=False)
    # intwave(...,10): a 2**10-point grid over [-8,8], endpoint included,
    # and a rectangle-rule integral (including the first point).
    t = np.linspace(-8., 8., num=1024)
    dx = t[1] - t[0]
    psi = (np.exp(-t*t / bandwidth) * np.exp(2j * np.pi * center * t)
           / np.sqrt(np.pi * bandwidth))
    primitive = np.cumsum(psi) * dx
    if conjugate:
        primitive = np.conjugate(primitive)

    # Sample the primitive at integer lags (floor, not nearest or interp),
    # reverse it, convolve linearly, differentiate and center-crop. MATLAB
    # uses 0:scale*16, i.e., do not round up the last nonintegral lag.
    lags = np.arange(int(np.floor(16.0 * scale)) + 1)
    index = (lags / (scale * dx)).astype(np.intp)
    kernel = primitive[index[index < primitive.size]][::-1]
    if kernel.size < 2:
        raise ValueError("scale too small for this wavelet grid")
    transformed = -np.sqrt(scale) * np.diff(np.convolve(x, kernel, mode="full"))
    left = (transformed.size - x.size) // 2
    return transformed[left:left+x.size]


def _wavelet_trace(x, fs, *, conjugate=False):
    """Return complex CWT and the detector's smoothed ``real(CWT)**2``.

    ``filtfilt`` with the normalized 100-ms boxcar smooths forward and
    backward; odd-reflection length is 3 * (taps - 1), not SciPy's default.
    Samples at the ends are retained (including any negative edge transient
    after filtering squared samples). This is an offline, noncausal trace.
    """
    coeff = _legacy_cmor(x, _detector_scale(fs), conjugate=conjugate)
    n_taps = int(np.floor(0.1 * fs + 0.5))  # MATLAB round for positive fs
    if n_taps < 1:
        raise ValueError("100-ms smoothing window has zero samples")
    squared = coeff.real ** 2
    if n_taps == 1:
        return coeff, squared
    taps = np.full(n_taps, 1.0 / n_taps)
    return coeff, filtfilt(taps, [1.], squared, padtype="odd", padlen=3*(n_taps-1))


# From sleepmod/harvard_characterization.py


def _bisquare_slope(x, y):
    """Intercept + slope IRLS, leverage adjustment, MAD scale, tuning constant 4.685."""
    if len(x)<3: raise ValueError("Insufficient observations for robustfit")
    if np.all(y==y[0]): return 0.
    X=np.column_stack((np.ones_like(x),x))
    q,_=np.linalg.qr(X); adj=np.sqrt(1-np.minimum(.9999,np.sum(q*q,axis=1)))
    b=np.linalg.lstsq(X,y,rcond=None)[0]
    floor=max(np.finfo(float).eps,1.e-6*np.std(y,ddof=1))
    for _ in range(50):
        residual=(y-X@b)/adj
        scale=np.median(np.sort(np.abs(residual))[1:])/.6745
        u=residual/(4.685*max(scale,floor))
        w=np.maximum(0.,1-u*u)  # sqrt of bisquare weights
        if np.count_nonzero(w)<2: break
        prev=b; b=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
        if np.all(abs(b-prev)<=np.sqrt(np.finfo(float).eps)*np.maximum(abs(b),abs(prev))): break
    return float(b[1])


def _characterize(filtered_real,start_onebased,end_onebased,peak_onebased,fs,bpparms,*,return_diagnostics=False):
    """Return optional legacy frequency and slope; optionally return numerical diagnostics.

    Ratios compare the strongest in-band ridge amplitude at the selected
    time to the maximum amplitude in the same *uncropped*, in-band IFFT.
    Their default denominator is never the raw input power. A peak ratio on
    the order of machine epsilon identifies a numerically fragile argmax.
    We expose the ratios rather than invent a cutoff or alter the M-file.
    """
    x=np.asarray(filtered_real).real.ravel()
    if fs/2!=int(fs/2):
        raise ValueError("Original doWavelet characterization uses fs/2 as a sample index")
    pad=int(fs/2)
    t=np.arange(-2*int(fs),2*int(fs)+1)/fs
    grid=np.arange(5.,20.001,.25)
    low,high=[int(np.argmin(abs(grid-v))) for v in bpparms[:2]]
    f=grid[low:high+1,None]
    if not f.size: raise ValueError("Empty optional characterization frequency range")
    width=7/(2*np.pi*f)
    wavelet=np.exp((2j*np.pi*f)*t)*np.exp(-t*t/(2*width**2))
    cache={};freq=[];slope=[];diagnostics=[]
    for a,z,p in zip(start_onebased,end_onebased,peak_onebased):
        a,z,p=int(a),int(z),int(p)
        if a-pad<1 and z+pad>len(x):
            raise ValueError("Uncovered double-edge case in the MATLAB characterization")
        excerpt=np.pad(x[max(a-pad-1,0):min(z+pad,len(x))],(max(1-(a-pad),0),max(z+pad-len(x),0)))
        n=len(excerpt)+len(t)-1
        nfft=1<<(n-1).bit_length()
        if nfft not in cache:
            ft=fft(wavelet,n=nfft,axis=1)
            # MATLAB max of complex values selects the element of maximum magnitude.
            cache[nfft]=ft/ft[np.arange(len(f)),np.argmax(np.abs(ft),axis=1)][:,None]
        full=ifft(cache[nfft]*fft(excerpt,n=nfft).conj(),axis=1)
        result=full[:,:n]
        begin=(len(t)-1)//2 - 1 + pad
        amplitude=np.abs(result[:,begin:begin+z-a+1])
        ridge=f.ravel()[amplitude.argmax(axis=0)]
        k=p-a  # original code uses this difference as a ONE-based index
        if not 1<=k<=len(ridge): raise ValueError("Optional MATLAB frequency index out of range")
        freq.append(ridge[k-1])
        lo=max(1,int(np.floor(k-(z-a)/3)));hi=min(z-a,int(np.ceil(k+(z-a)/3)))
        v=ridge[lo-1:hi]
        slope.append(_bisquare_slope(np.arange(1,len(v)+1)/fs,v))
        if return_diagnostics:
            gain=np.max(np.abs(full)); ridge_amplitude=np.max(amplitude,axis=0)
            diagnostics.append(dict(peak_to_full_amplitude=float(ridge_amplitude[k-1]/gain) if gain else np.nan,
                fit_median_to_full_amplitude=float(np.median(ridge_amplitude[lo-1:hi])/gain) if gain else np.nan))
    result=(np.array(freq),np.array(slope))
    return (*result,diagnostics) if return_diagnostics else result


# From sleepmod/harvard_spindles.py


class _NoThresholdRunError(ValueError):
    """The legacy MATLAB code indexes peak_idxs(end) on an empty vector."""


@dataclass
class _Candidate:
    # Zero-based indices internally; end is inclusive, often first BELOW threshold.
    start: int
    end: int
    peak: int
    left: int
    right: int
    duration_ms: float


def _valid_settings(fs, minmaxdurs):
    if not (np.isfinite(fs) and fs > 0 and float(2*fs).is_integer()):
        raise ValueError("Require positive fs with integer 2*fs for the source's edge search")
    lo, hi = minmaxdurs
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
        raise ValueError("Require two finite increasing positive durations in milliseconds")


def _threshold_runs(power, fs, threshold, minimum_ms):
    """Return (start, end, shifted_peak), zero-based and inclusive, after prefix check.

    The source DOES NOT demand monotonically increasing power. It enters
    with power > threshold, then tests whether any sample in the prefix is
    strictly < threshold. It skips this prefix check for the first candidate,
    and tests only the available suffix when the signal ends early.
    """
    p = np.asarray(power)
    over = p > threshold
    # MATLAB find(diff(over)<0)+1 identifies the first OFF sample,
    # whereas a run still above at EOF gets the last available sample.
    starts = np.flatnonzero(np.diff(np.r_[False, over].astype(np.int8)) == 1)
    ends = np.r_[np.flatnonzero(np.diff(over.astype(np.int8)) == -1)+1,
                 [len(p)-1] if over[-1] else []].astype(np.intp)
    keep = starts+1 >= 2*fs
    starts, ends = starts[keep], ends[keep]
    result = []
    span = minimum_ms*(fs/1000)
    for i, (a, b) in enumerate(zip(starts, ends)):
        a, b = int(a), int(b)
        last = a+int(np.floor(span)) if a+1+span < len(p) else len(p)
        if i and np.any(p[a:last] < threshold):
            continue
        # For a finite strict above-threshold run after the 2-s exclusion,
        # its maximum is always a local peak (or the appended EOF sentinel).
        # The MATLAB code finds the FIRST sample with that maximum, then adds
        # the 1-based relative index to start WITHOUT subtracting one.
        peak = min(len(p)-1, a+int(np.argmax(p[a:b+1]))+1)
        result.append((a,b,peak))
    return result


def _merge(p, runs, fs):
    # sqrt on negative filter tail values may be imaginary; for the legacy
    # relational comparisons MATLAB uses the real component (zero there).
    amplitude = np.sqrt(np.maximum(p, 0.))
    candidates = []
    for a, b, peak in runs:
        drop = amplitude[peak]/2
        # Source computes a left limit but does NOT use it. Right limit is 2 s.
        left = right = peak
        limit = min(len(p)-1, peak+int(2*fs))
        while left > 0 and amplitude[left] > drop:
            left -= 1
        while right < limit and amplitude[right] > drop:
            right += 1
        candidates.append(_Candidate(a,b,peak,left,right,(1000/fs)*(right-left)))
    for i in range(len(candidates)-1,0,-1):
        earlier, later = candidates[i-1:i+1]
        if max(earlier.left,later.left) <= min(earlier.right,later.right):
            # Do not use a max, select a higher peak, or recompute duration:
            # the M-file retains the earlier peak and PRE-merge duration.
            earlier.right = later.right
            del candidates[i]
    return candidates


def _spectrum_plan(fs, max_ms, bpparms):
    n = 2**int(np.ceil(np.log2(fs*max_ms/1000)))
    if n < 4:
        raise ValueError("Too few samples for the source FFT")
    # Not fftfreq(): Nyquist is labelled as the last bin although it is absent.
    f = np.linspace(0.,1.,n//2)*(fs/2)
    low = np.flatnonzero(f >= bpparms[0]); high = np.flatnonzero(f <= bpparms[1])
    if not len(low) or not len(high):
        raise ValueError("Source FFT search frequencies are outside the available grid")
    a = int(low[0]); b = max(a,int(high[-1]))
    noise = np.flatnonzero((f > 20.) & (f < 80.))
    # Source indexes low_art:high_art-1, excluding one more high-frequency bin.
    return n, f, a, b, noise[:-1]


def _isis(starts, fs):
    n = len(starts)
    previous = np.full(n,np.nan)
    following = np.full(n,np.nan)
    dif = np.diff(starts)/(fs/1000)
    previous[1:] = dif
    following[:-1] = dif
    mean = .5*(previous+following)
    if n > 1:
        mean[0],mean[-1] = dif[0],dif[-1]
    return dict(isi_previous_event_in_millis=previous, isi_next_event_in_millis=following,
                isi_min_in_millis=np.fmin(previous,following), isi_max_in_millis=np.fmax(previous,following),
                isi_mean_in_millis=mean)


def _detect_from_traces(raw, coeff, power, fs, *, label="CH1", bpparms=(8,10,16,18),
                       ampl_factor=9., minmaxdurs=(400.,3000.), manual_threshold=None,
                       do_wavelet=False, empty_policy="raise", inclusive_min_duration=True):
    """Single-channel decision stage. `power` is already smoothed real(coeff)².

    All standard detector-output fields match the source names. ISI arrays
    intentionally describe *pre-final-cull* candidates, unlike startSample.
    By default, like the M-file, no valid initial run is an error. Set
    empty_policy='empty' to return a well-defined empty result instead. The
    analysis protocol includes duration == minimum; pass inclusive_min_duration=False
    to reproduce the original M-file's strict final lower bound.
    """
    raw = np.asarray(raw,dtype=np.float64)
    coeff = np.asarray(coeff)
    p = np.asarray(power,dtype=np.float64)
    _valid_settings(fs, minmaxdurs)
    if (raw.ndim != 1 or not len(raw) or coeff.shape != raw.shape or p.shape != raw.shape
            or not all(np.isfinite(v).all() for v in (raw,coeff,p))):
        raise ValueError("Expected matching finite one-dimensional raw/coeff/power arrays")
    if empty_policy not in ("raise","empty"):
        raise ValueError("empty_policy must be 'raise' or 'empty'")
    if (len(bpparms)<2 or not np.isfinite(np.asarray(bpparms[:2])).all()
            or not np.isfinite(ampl_factor) or
            (manual_threshold is not None and not np.isfinite(manual_threshold))):
        raise ValueError("Invalid frequency or threshold parameters")
    median = float(np.median(p))
    reported_threshold = ampl_factor*median
    used_threshold = reported_threshold if manual_threshold is None else manual_threshold
    runs = _threshold_runs(p, fs, used_threshold, minmaxdurs[0])
    if not runs and empty_policy=="raise":
        raise _NoThresholdRunError("No threshold run survives the first-2-s exclusion; "
                                  "MATLAB indexes peak_idxs(end) here")
    candidates = _merge(p,runs,fs)
    n = len(candidates)
    integer = ("startSample","endSample","peakSample","filtPeakIdx","filtTroughIdx",
               "rawPeakIdx","rawTroughIdx","envPeakIdx")
    floating = ("duration","peakAmp","symmetry","freqFFT","filtPeakIdxAmp","filtTroughIdxAmp",
                "rawPeakIdxAmp","rawTroughIdxAmp","envPeakIdxAmp","envPeakIdxTraceVal",
                "spindlesFrSlope","spindlesWaveletFreq")
    out = {k:np.empty(n,dtype=np.int64) for k in integer}
    out.update({k:np.full(n,np.nan) for k in floating})
    nfft,f,fa,fb,noise = _spectrum_plan(fs, minmaxdurs[1], bpparms)
    good = np.zeros(n,dtype=bool)
    for i,c in enumerate(candidates):
        a,b = c.left,c.right
        out["startSample"][i],out["endSample"][i],out["peakSample"][i] = a+1,b+1,c.peak+1
        out["duration"][i],out["peakAmp"][i] = c.duration_ms,p[c.peak]
        if b>a: out["symmetry"][i] = (c.peak-a)/(b-a)
        for prefix,v,fn in (("filtPeak",coeff.real,np.argmax),("filtTrough",coeff.real,np.argmin),
                            ("rawPeak",raw,np.argmax),("rawTrough",raw,np.argmin),("envPeak",p,np.argmax)):
            j = a+int(fn(v[a:b+1]))
            out[prefix+"Idx"][i],out[prefix+"IdxAmp"][i] = j+1,v[j]
        out["envPeakIdxTraceVal"][i] = raw[out["envPeakIdx"][i]-1]
        # Use inclusive merged raw interval, WITHOUT detrending or tapering.
        # FFT is truncated if necessary but denominator is the interval's full length.
        amps = np.abs(np.fft.fft(raw[a:b+1],nfft)[:nfft//2]/(b-a+1))**2
        j = fa+int(np.argmax(amps[fa:fb+1]))
        out["freqFFT"][i] = f[j]
        sufficient = (c.duration_ms >= minmaxdurs[0] if inclusive_min_duration
                      else c.duration_ms > minmaxdurs[0])
        good[i] = sufficient and c.duration_ms < minmaxdurs[1] and not np.any(amps[noise] > amps[j])
    if do_wavelet and n:
        out["spindlesWaveletFreq"],out["spindlesFrSlope"] = _characterize(
            coeff.real,out["startSample"],out["endSample"],out["peakSample"],fs,bpparms)
    out = {k:np.asarray(v)[good] for k,v in out.items()}
    out.update(_isis(np.array([c.start for c in candidates],dtype=np.int64),fs))
    count = int(np.count_nonzero(good))
    out.update(fs=fs,datalen=len(p),minDuration=minmaxdurs[0],maxDuration=minmaxdurs[1],
               fc=13.5,midFreq=13.5,fb=.5,meanSigma=float(np.mean(p)),
               sdSigma=float(np.std(p,ddof=1)) if len(p)>1 else 0.,
               medianSigma=median,amplFactor=ampl_factor,thresholdType="median",
               threshold=reported_threshold,number=count,label=label,bads=0,
               density=count/((len(p)/fs)/60.))
    return out


def _detect_spindles(data, ch_names, fs, bpparms=(8,10,16,18), do_wavelet=False,
                    ampl_factor=9., minmaxdurs=(400.,3000.), sigproc="wavelet",
                    manualthreshs=None, *, empty_policy="raise", conjugate=False,
                    inclusive_min_duration=True):
    """MATLAB-order inputs; independent channel outputs; no filter–Hilbert branch.

    `do_wavelet` controls ONLY optional post-detection frequency/drift fields.
    The detector itself always uses the legacy cmor13.5-0.5 CWT. `conjugate`
    selects an alternate complex-CWT convention (True for PyWavelets 1.6,
    default False for the original MATLAB dispatch); it does not affect detection
    because power uses only the real component. Floating-point comparisons
    at exact thresholds, plateaus, or FFT ties can be release-sensitive.
    For the strict MATLAB-reference duration rule set inclusive_min_duration=False.
    This low-level routine expects already-selected samples, not a hypnogram.
    Use the stage-aware NREM workflow on recordings.
    """
    if sigproc!="wavelet":
        raise ValueError("Only the source 'wavelet' detection branch is supported")
    raw = np.asarray(data)
    if raw.ndim == 1: raw = raw[:,None]
    if raw.ndim != 2 or not raw.size or np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected finite real EEG as a vector or matrix")
    if raw.shape[1]>raw.shape[0]: raw = raw.T
    raw = np.asarray(raw,dtype=np.float64)
    if isinstance(ch_names,str): ch_names = [ch_names]
    if len(ch_names)!=raw.shape[1]: raise ValueError("Channel labels do not match oriented data")
    thresholds = np.array([]) if manualthreshs is None else np.asarray(manualthreshs).ravel()
    if len(thresholds) not in (0,raw.shape[1]): raise ValueError("Expected one manual threshold per channel")
    _valid_settings(fs,minmaxdurs)
    results,traces = [],[]
    for j,label in enumerate(ch_names):
        x = raw[:,j]
        c,p = _wavelet_trace(x,fs,conjugate=conjugate)
        result = _detect_from_traces(x,c,p,fs,label=label,bpparms=bpparms,ampl_factor=ampl_factor,
                                    minmaxdurs=minmaxdurs,do_wavelet=do_wavelet,
                                    manual_threshold=thresholds[j] if len(thresholds) else None,
                                    empty_policy=empty_policy, inclusive_min_duration=inclusive_min_duration)
        results.append(result)
        # np.emath.sqrt retains MATLAB's complex tails where filtfilt's
        # boundary extension produces a tiny negative squared-envelope value.
        traces.append(dict(filtereddata=c,envelope=np.emath.sqrt(p),raw=x))
    return results,traces


# From sleepmod/mains.py


LOW, HIGH, ORDER = 59., 61., 4


def _design_notch(fs):
    if not np.isfinite(fs) or fs/2 <= HIGH:
        raise ValueError("60 Hz rejection requires native EEG with Nyquist above 61 Hz; cannot notch a 64 Hz stream")
    return butter(ORDER, (LOW,HIGH), fs=fs, btype="bandstop",output="sos")


def _offline_guard_samples(fs):
    poles=sos2zpk(_design_notch(fs))[1]
    return int(np.ceil(np.log(1e-6)/np.log(np.max(np.abs(poles)))))


def _offline_notch(x, fs):
    """Filter one finite, continuous run; odd reflection (up to 10 seconds).

    Do not pad with another stage, another segment, or another channel. Caller
    decides how to flag boundary estimates. DC is preserved; no scaling.
    """
    a=np.asarray(x,dtype=float)
    if a.ndim not in (1,2) or not np.isfinite(a).all() or len(a)<3:
        raise ValueError("Need one finite native segment with at least three samples")
    return sosfiltfilt(_design_notch(fs),a,axis=0,padtype="odd",padlen=min(len(a)-1,round(10*fs)))


# From sleepmod/harvard_nrem.py


NREM = frozenset(("N2", "N3"))  # N1 is a valid stage label but is not eligible for detection


def _build_map(epochs):
    """Augment epoch records (global native half-open spans) and merge only real continuity."""
    bouts=[]; pos=0; last_stop=0
    for e in epochs:
        a,b,si = e["start"], e["stop"], e["segment_index"]
        if not last_stop<=a<b: raise ValueError("Epoch spans must be sorted, disjoint and nonempty")
        last_stop=b
        e.update(eligible=e["stage"] in NREM,bout=None,concat_start=None,concat_stop=None)
        if not e["eligible"]: continue
        if bouts and (bouts[-1]["segment_index"],bouts[-1]["stop"])==(si,a):
            group=bouts[-1]
        else:
            group=dict(bout=len(bouts),segment_index=si,start=a,concat_start=pos)
            bouts.append(group)
        e.update(bout=group["bout"], concat_start=pos, concat_stop=pos+b-a)
        pos+=b-a; group.update(stop=b,concat_stop=pos)
    if not pos: raise ValueError("No NREM epoch support is available")
    return bouts


def _support_margin(fs):
    """Both directions, conservative for the extra sample from differencing.

    At 250 Hz the reversed integrated CMOR kernel has 149 samples. The
    differentiated convolution has at most 75 samples of reach on either
    side, and the two-direction 25-tap FIR adds 24 each side: 99 in total.
    """
    length=int(np.floor(16*_detector_scale(fs)))+1
    taps=int(np.floor(.1*fs+.5))
    return (length+1)//2 + taps-1


def _support_test(a,z,bout,margin):
    return bout["concat_start"]+margin<=a and z<=bout["concat_stop"]-margin


def _bandpass_bouts(raw, bouts, fs, band, order=4):
    """Band-passed copy of the concatenated buffer, filtered one bout at a time (never across a join)."""
    sos=butter(order,band,fs=fs,btype="bandpass",output="sos")
    out=np.zeros_like(raw)
    for b in bouts:
        a,z=b["concat_start"],b["concat_stop"]
        if z-a>3:
            out[a:z]=sosfiltfilt(sos,raw[a:z],axis=0,padlen=min(z-a-1,3*(2*len(sos)+1)))
    return out


def _event_features(raw_seg, sigma_seg, fs, band):
    """Descriptive features of one accepted event from notched µV and its band-passed copy."""
    k=int(np.argmax(np.abs(sigma_seg)))
    nper=min(len(raw_seg),int(2*fs))
    f,p_sigma=welch(sigma_seg,fs=fs,nperseg=nper)
    _,p_raw=welch(raw_seg,fs=fs,nperseg=nper)
    in_band=(f>=band[0])&(f<=band[1]); broad=(f>=1.)&(f<=30.)
    df=f[1]-f[0] if len(f)>1 else np.nan
    band_power=float(np.sum(p_raw[in_band])*df) if in_band.any() else np.nan
    broad_power=float(np.sum(p_raw[broad])*df) if broad.any() else np.nan
    return dict(
        peak_amplitude=float(sigma_seg[k]),
        mean_amplitude=float(np.mean(np.abs(sigma_seg))),
        ptp_amplitude=float(np.ptp(sigma_seg)),
        rms=float(np.sqrt(np.mean(sigma_seg**2))),
        frequency=float(f[in_band][np.argmax(p_sigma[in_band])]) if in_band.any() else np.nan,
        n_oscillations=int(len(find_peaks(sigma_seg,height=0)[0])),
        abs_sigma_power=float(np.log10(band_power)) if band_power>0 else np.nan,
        rel_sigma_power=band_power/broad_power if broad_power>0 else np.nan)


def _detect_nrem(raw_uv, epochs, fs, *, notch60=True, spindle_band=(10., 16.)):
    """Inputs: corrected native EEG and ordered epoch dicts with original indices.

    Returns mapped accepted events, diagnostics and the actual concatenated
    traces. No other sleep stage's samples are read into the analysis buffers.
    Indices in this API are always zero-based, with EXCLUSIVE stop.
    """
    bouts=_build_map(epochs)
    raw=np.concatenate([np.asarray(raw_uv[b["start"]:b["stop"]],dtype=float) for b in bouts])
    if not np.all(np.isfinite(raw)) or raw.ndim!=2: raise ValueError("Expected finite channels of NREM EEG")
    # Canonical path: notch native data separately in each continuous NREM bout.
    # Never filter across a stage mask or restart. Save the exact notched µV
    # input, before subtracting the static baseline, for reproducible spectra,
    # morphology and the optional clean-reference threshold experiment.
    notch_guard=0
    conditioned=None
    if notch60:
        notch_guard=_offline_guard_samples(fs)
        for b in bouts:
            q=slice(b["concat_start"],b["concat_stop"])
            raw[q]=_offline_notch(raw[q],fs)
        conditioned=raw.copy()
    # An arbitrary static electrode bias should not become a step at a restart.
    # Exclude Wake and REM even from this one-time offset estimate.
    seg_bouts=defaultdict(list)
    for b in bouts: seg_bouts[b["segment_index"]].append(slice(b["concat_start"],b["concat_stop"]))
    offsets={}
    for seg,sections in seg_bouts.items():
        offset=np.median(np.concatenate([raw[q] for q in sections]),axis=0)
        for q in sections: raw[q]-=offset
        offsets[str(seg)]=offset.tolist()
    margin=_support_margin(fs)+notch_guard
    allowed=np.zeros(len(raw),bool)
    for b in bouts:
        a,z=b["concat_start"],b["concat_stop"]
        if z-a>2*margin: allowed[a+margin:z-margin]=True
    if not allowed.any(): raise ValueError("No NREM samples with complete wavelet and smoothing support")
    sigma=_bandpass_bouts(raw,bouts,fs,spindle_band)
    selected=[e for e in epochs if e["eligible"]]
    bout_ends=np.array([b["concat_stop"] for b in bouts]); ep_ends=np.array([e["concat_stop"] for e in selected])
    detections=[]; rejects=[]; checks=[]; coeffs=[]; powers=[]; thresholds=[]
    for ch in range(raw.shape[1]):
        label=f"CH{ch+1}"
        x=np.ascontiguousarray(raw[:,ch]); c,p=_wavelet_trace(x,fs)
        # Prove that independent filtering one bout at a time gives the same
        # interior power. This also detects future changes in CWT support/padding.
        mx=0.
        for b in bouts:
            a,z=b["concat_start"],b["concat_stop"]
            if z-a<=2*margin: continue
            _,one=_wavelet_trace(x[a:z],fs)
            ref=one[margin:-margin]; actual=p[a+margin:z-margin]
            mx=max(mx,float(abs(ref-actual).max()))
            np.testing.assert_allclose(actual,ref,rtol=1e-10,atol=1e-10)
        th=float(9*np.median(p[allowed]))
        result=_detect_from_traces(x,c,p,fs,label=label,empty_policy="empty",
                                  manual_threshold=th, inclusive_min_duration=True)
        # A strong duration ablation: compare actual strict run, not a displayed
        # interval width approximation (legacy merges retain pre-merge duration).
        strict=_detect_from_traces(x,c,p,fs,label=label,empty_policy="empty",
                                  manual_threshold=th, inclusive_min_duration=False)
        triple=lambda r: list(zip(r["startSample"]-1,r["endSample"],r["peakSample"]-1))
        strict_keys=set(triple(strict)); keys=triple(result)
        assert strict_keys=={key for j,key in enumerate(keys) if result["duration"][j]>400}
        runs=np.asarray(_threshold_runs(p,fs,th,400),int).reshape(-1,3)
        n=0
        for j,(a,z,k) in enumerate(keys):
            a,z,k=map(int,(a,z,k)); b=bouts[np.searchsorted(bout_ends,k,side="right")]
            # Include the run used to choose the peak and its minimum-duration
            # prefix, as well as the FWHM and full raw-FFT support. If a merge
            # brought in another peak, check the union of both contributors.
            u=np.searchsorted(runs[:,2],a); v=np.searchsorted(runs[:,2],z)
            rs=runs[u:v]
            if not len(rs): raise ValueError("Missing original threshold run")
            # The MATLAB loop waives the first run's prefix check.
            check_starts=rs[(1 if u==0 else 0):,0]
            dep_a=min(a,int(rs[:,0].min()))
            dep_z=max(z,int(rs[:,1].max())+1,min(len(raw),int(check_starts.max())+int(np.floor(.4*fs))) if len(check_starts) else 0)
            if not _support_test(dep_a,dep_z,b,margin):
                reason=("spans_discontinuous_bouts" if a<b["concat_start"] or z>b["concat_stop"] else
                        "edge_or_join_filter_support" if not _support_test(a,z,b,margin) else "threshold_run_context_at_edge_or_join")
                rejects.append(dict(channel=label,concat_start=a,concat_stop=z,concat_peak=k,
                                    dependency=[dep_a,dep_z],peak_bout=b["bout"],reason=reason,
                                    duration_ms=float(result["duration"][j])))
                continue
            off=b["start"]-b["concat_start"]; peak_ep=selected[np.searchsorted(ep_ends,k,side="right")]
            matches=selected[np.searchsorted(ep_ends,a,side="right"):np.searchsorted(ep_ends,z-1,side="right")+1]
            spans=[dict(epoch=e["epoch"],start_s=(max(a,e["concat_start"])-e["concat_start"])/fs,
                        stop_s=(min(z,e["concat_stop"])-e["concat_start"])/fs) for e in matches]
            assert all(e["bout"]==b["bout"] and e["eligible"] for e in matches)
            strict_pass=(a,z,k) in strict_keys; n+=1
            to_orig=lambda name: off+int(result[name][j])-1
            prefix="NREM-NOTCH60" if notch60 else "NREM"
            detections.append(dict(id=f"{prefix}-{label}-{n:04d}",run="nrem_notch60" if notch60 else "nrem_inclusive",channel=label,
                segment_index=b["segment_index"],bout=b["bout"],fs=fs,start=off+a,stop=off+z,peak=off+k,
                peak_epoch=peak_ep["epoch"],stage=peak_ep["stage"],stage_source=peak_ep["stage_source"],
                spans=spans,concat_start=a,concat_stop=z,concat_peak=k,
                dependency=[dep_a,dep_z],duration_ms=float(result["duration"][j]),
                passes_strict_min=strict_pass,threshold=th,peak_power=float(result["envPeakIdxAmp"][j]),
                fft_peak_hz=float(result["freqFFT"][j]),
                candidate_peak_power=float(result["peakAmp"][j]),symmetry=float(result["symmetry"][j]),
                filt_peak_idx=to_orig("filtPeakIdx"),filt_peak_amp=float(result["filtPeakIdxAmp"][j]),
                filt_trough_idx=to_orig("filtTroughIdx"),filt_trough_amp=float(result["filtTroughIdxAmp"][j]),
                raw_peak_idx=to_orig("rawPeakIdx"),raw_peak_amp=float(result["rawPeakIdxAmp"][j]),
                raw_trough_idx=to_orig("rawTroughIdx"),raw_trough_amp=float(result["rawTroughIdxAmp"][j]),
                env_peak_idx=to_orig("envPeakIdx"),env_peak_raw_uv=float(result["envPeakIdxTraceVal"][j]),
                **_event_features(x[a:z],sigma[a:z,ch],fs,spindle_band)))
        powers.append(p); coeffs.append(c.real); thresholds.append(th)
        checks.append(dict(channel=label,concat_inclusive_before_join_screen=len(keys),
                           concat_strict_before_join_screen=len(strict_keys),
                           max_abs_power_discrepancy_on_independent_bout_interiors=mx))
    traces=dict(power=np.column_stack(powers),coeff_real=np.column_stack(coeffs),threshold=np.array(thresholds),allowed=allowed)
    if notch60: traces["conditioned_eeg_uv"]=conditioned
    return detections,rejects,dict(
        bouts=bouts,fs=fs,threshold=thresholds,margin_samples=margin,margin_seconds=margin/fs,
        notch60=notch60,notch_guard_samples=notch_guard,cwt_guard_samples=_support_margin(fs),
        preprocessing=("Zero-phase fourth-order Butterworth 59–61 Hz stopband at native rate, each contiguous NREM bout in isolation. "
                       "Mask notch pole-settling time (1e-6 envelope) plus full CWT/smoother half-support per side. "
                       "All CWT, baseline power, thresholds, FFT gates and event features use this signed, notched signal."
                       if notch60 else "Legacy unnotched reference for reproducing the archived MATLAB input only."),
        selected_samples=len(raw),threshold_samples=int(allowed.sum()),channel_checks=checks,
        dc_medians_nrem_only_by_acquisition_segment=offsets),traces
