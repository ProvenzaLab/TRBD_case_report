# Sleep spindles before and after DBS: figure code

Code and data for Fig. 5b-f and Supplementary Figs. 1-5 of the case report. Each script draws one panel or page from
the tables in `data/` and saves it in `figures/` as PDF and PNG; `stats_tables.py` writes the statistics. Fig. 5a is an
illustration and has no code. The published figures were assembled from these panels in Illustrator.

## Run

```
python run_all.py            # or a single panel script, e.g. python fig5e_lfp_spindle_frequency.py
```

| Script | Figure |
|---|---|
| `fig5b_night_overview.py` | 5b: sleep stages, right LFP spectrogram and band power, and spindle rate of the Day 0 night |
| `fig5c_example_spindles.py` | 5c: example spindles in the right LFP and right frontal EEG |
| `fig5d_lfp_psds.py` | 5d: right LFP power spectra by sleep stage and visit |
| `fig5e_lfp_spindle_frequency.py` | 5e: spindle frequency in the LFP |
| `fig5f_eeg_spindle_frequency.py` | 5f: spindle frequency in the frontal EEG |
| `figS1_frequency_differences.py` | S1: the difference distributions behind the tests in 5e-f |
| `figS2_density_boxes.py` | S2: spindle density, boxes |
| `figS3_mixed_models.py` | S3: spindle frequency against night-level covariates |
| `figS4_density_violins.py` | S4: spindle density, violins |
| `figS5_all_psds.py` | S5: power spectra of both EEG channels and both LFP sides by sleep stage and visit |
| `stats_tables.py` | statistics of the frequency (5e-f) and density (S2) comparisons, as CSV in `tables/` |

`figutils/` holds the shared code. Dependencies are listed in `requirements.txt`.
The input files described below are maintained separately from the code.

## Data

Times are seconds from the local midnight of each night (negative: before midnight); there are no calendar dates.
Visits are named by the time since DBS activation, and Day -1 is the baseline night.

| File | Content |
|---|---|
| `spindle_events.csv` | every spindle: stage, time of its center, duration, frequency (Welch peak in 10-16 Hz), peak and RMS amplitude in 10-16 Hz (µV), and its sample numbers in the channel's recording |
| `spindle_minutes.csv` | spindles, detectable minutes and density in every clock minute with at least 0.5 detectable min |
| `spindle_summary.csv` | whole-night N2/N3 time, time cut as artifact, detectable time, spindles and density |
| `artifact_intervals.csv` | stretches of N2/N3 removed after manual review, per channel |
| `night_predictors.csv` | covariates of S3: sleep-stage ratios and efficiency (fractions), DBS amplitude, MADRS |
| `fig5b_stages_bands.csv`, `fig5b_spectrogram.npz` | 30 s sleep stages and band power, and spectrogram, of the Day 0 night |
| `fig5c_examples.csv` | 4 s of signal around the 12 clearest spindles of each signal that night |
| `sleep_stage_psds.csv` | PSD per visit, channel and sleep stage, 0-30 Hz (µV²/Hz), with the minutes of signal it averages (5d, S5) |

Channels: `AFz` is the left and `Fp2` the right frontal EEG. LFP channels are named by contact pair and hemisphere
(`ONE_THREE_LEFT`). Day -1 has three contact pairs per side and later visits one, so on Day -1:

- 5e shows one pair per side, `ONE_THREE_LEFT` and `ZERO_TWO_RIGHT`
- 5d and S5 show `ONE_THREE_RIGHT`, and S5 `ZERO_THREE_LEFT`
- S2 and S4 pool the three pairs

Every test compares a visit with the Day -1 values of the same channel, whichever pair is drawn.

## Statistics tables

`tables/spindle_frequency_stats.csv` and `tables/spindle_density_stats.csv` have one row per channel and visit:

| Column | Content |
|---|---|
| N | spindles of the visit (frequency), or its clock minutes with at least 0.5 detectable min (density) |
| Mean, SD | of those values (sample SD) |
| p (permutation test) | visit against Day -1 on the same channel, uncorrected |
| q (BH-corrected p) | the same p after Benjamini-Hochberg correction across the feature's 18 comparisons |
| Hedges' g | visit minus Day -1 over the pooled SD, from all N values of both nights |

The mean density is the mean over minutes. The numbers printed in S2 and S4 divide all spindles of a night by all its
detectable minutes, and pool the three contact pairs of Day -1, so they differ slightly.

Many minutes have no spindle, so the median difference between two nights is exactly 0 in 15 of the 18 density
comparisons, and the test then gives p = 1 whatever the means. There, p = 1 does not show that the densities are equal.

## Analysis

- **Spindles** were searched for in N2 and N3 with one threshold per night and channel, after artifacts were cut out.
  A detectable minute is N2/N3 time where the detector could find a spindle, which excludes about 6 s at each edge of
  a continuous stretch.
- **Visit comparisons** (`figutils/stats.py`): 250 random value pairs, visit minus Day -1, against 250 random pairs
  from both nights pooled; permutation test of the difference in medians (10,000 permutations);
  Benjamini-Hochberg across the 18 comparisons of a feature. The draws are seeded, so p-values reproduce exactly. They
  treat each pair as independent, so they depend on the number of pairs.
- **Mixed models** (`figutils/mixed_models.py`): one predictor at a time, random intercept per night, t tests with
  nights - 2 degrees of freedom, p uncorrected. They rest on 5 (LFP) or 6 (EEG) nights.
- **PSDs**: Welch, 2 s Hann windows with half overlap, none spanning a gap, a cut or a stage change. Artifacts were
  reviewed by hand in N2 and N3 only; Wake and REM had automatic rejection of outlying 30 s epochs.
