# Figure 4: NBU neural recordings

The analysis code is in `src/pipeline/`.

| File | Purpose |
| --- | --- |
| `compute_lfp_spectra.py` | Compute 10-second Welch spectra from cleaned LFP recordings |
| `group_visit_spectra.py` | Select channels and group recordings by visit and hemisphere |
| `fit_daytime_spectral_features.py` | Exclude sleep, fit spectra with Specparam and extract features |
| `extract_stimulation_settings.py` | Extract stimulation transitions and duration-weighted summaries |
| `plot_daytime_psd_and_features.py` | Plot PSDs and visit feature distributions; calculate permutation tests and BH correction |
| `plot_visit_time_frequency.py` | Plot time-frequency data by visit and hemisphere |
| `plot_stimulation_settings.py` | Plot amplitude, pulse width, fixed-impedance TEED and contacts |
| `analyze_within_visit_stimulation.py` | Compare right-hemisphere five-minute feature medians across stimulation-dose groups |
| `export_visit_feature_statistics.py` | Export visit-level feature statistics |
| `export_psd_band_statistics.py` | Export band-power and aperiodic-parameter statistics |
| `analyze_baseline_contact_configurations.py` | Compare baseline recording-contact configurations |
| `plot_baseline_contact_psds.py` | Plot baseline PSDs by contact configuration |
| `plot_recording_contact_availability.py` | Summarize recording-contact availability |
| `plot_visit_features_by_contact.py` | Plot visit-level features by recording contact |

`config.py` defines input and output paths; `workbook_reference.py` provides
workbook utilities. Dependencies are specified in `pyproject.toml`.

## Inputs

The scripts require cleaned LFP recordings, recording-to-visit mappings,
sleep and Oura annotations, clinical ratings, stimulation metadata and device
reports. These inputs are maintained separately from the code. `NBU_DATA_ROOT`
and `NBU_JSON_ROOT` select the recording and device-report directories.
Study-specific settings are supplied through local configuration.

## Methods

Spectra use nonoverlapping 10-second windows at 250 Hz, a Hann taper, constant
detrending, Welch density scaling and 0.1 Hz resolution. Channel preference is
ONE_THREE, ZERO_TWO, then ZERO_THREE. Spectral features are aggregated into
five-minute medians for visit and stimulation-dose comparisons.

The stimulation-settings display extends the first recorded ON settings back
to the first logged therapy ON event. This is a display assumption;
unrecorded intermediate changes are not reconstructed. Dose-group statistics
use recorded setting coverage. TEED assumes a fixed 1000-ohm impedance.

Statistics exports include permutation p-values, BH-adjusted q-values and
Hedges' g. Dose plots display uncorrected p-values. Tests treat five-minute bins
as independent and do not model serial dependence; dose comparisons are
exploratory. The band-power feature is the sum of linear aperiodic-subtracted
power, while PSD curves use log10 power.

Outputs are written to `src/analysis_results/figures/`, with intermediate
spectra, features and stimulation tables in `pre/pipeline_work/`.
