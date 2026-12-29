# TRBD case report analysis code

This repository contains the analysis code accompanying the paper
**[Longitudinal multimodal neural and behavioral monitoring in psychiatric disorders](https://www.medrxiv.org/content/10.64898/2026.12.10.26369886v1)**
by Merk et al., available on medRxiv.

## Analysis files

| Figure | Directory | Main code files |
| --- | --- | --- |
| Figure 1 | `figure1_overview/clinical_score_timeline/` | `plot_trbd001_timeline.py` |
| Figure 2 | `figure2_chronic/` | `run.py`; `figure2/plotting/full_figure.py`; `figure2/plotting/supplementary_table.py` |
| Figure 3 | `figure3_clinic/` | `paper_figure_2_ephys.py`; `spectra_date_colorcoded.py`; `plot_behavior.py`; `build_workbook.py` |
| Figure 4: neural recordings | `figure4_neural/src/pipeline/` | `plot_daytime_psd_and_features.py`; `plot_visit_time_frequency.py`; `plot_stimulation_settings.py`; `analyze_within_visit_stimulation.py` |
| Figure 4: speaker identification | `nbu_audio/diarization/` | `compile_TRBD001_all_visits.py` |
| Figure 4: speech affect | `nbu_audio/affect/` | `analyze_NBU_audio.py`; `create_NBU_summary_table.py` |
| Figure 5: sleep | `figure5_sleep/` | `fig5b_night_overview.py`; `fig5c_example_spindles.py`; `fig5d_lfp_psds.py`; `fig5e_lfp_spindle_frequency.py`; `fig5f_eeg_spindle_frequency.py` |

The Figure 3 electrophysiology script retains its original filename,
`paper_figure_2_ephys.py`.

## Figure 4 processing and statistics

The neural analysis uses the following files in `figure4_neural/src/pipeline/`:

| File | Analysis |
| --- | --- |
| `compute_lfp_spectra.py` | Welch spectra from cleaned LFP recordings |
| `group_visit_spectra.py` | Channel selection and grouping by visit and hemisphere |
| `fit_daytime_spectral_features.py` | Daytime spectral fitting and feature extraction |
| `extract_stimulation_settings.py` | Stimulation settings and duration-weighted summaries |
| `plot_daytime_psd_and_features.py` | PSDs, feature distributions and visit comparisons |
| `plot_visit_time_frequency.py` | Time-frequency plots by visit |
| `plot_stimulation_settings.py` | Stimulation parameters and TEED |
| `analyze_within_visit_stimulation.py` | Within-visit stimulation-dose comparisons |
| `export_visit_feature_statistics.py` | Visit-level feature statistics |
| `export_psd_band_statistics.py` | Band-power and aperiodic-parameter statistics |
| `analyze_baseline_contact_configurations.py` | Baseline recording-contact comparisons |

Shared paths and workbook utilities are defined in `config.py` and
`workbook_reference.py` in the same directory.

## Supplementary sleep analyses

`figure5_sleep/figS1_frequency_differences.py`, `figS2_density_boxes.py`,
`figS3_mixed_models.py`, `figS4_density_violins.py` and `figS5_all_psds.py` generate
the supplementary sleep analyses. `stats_tables.py` exports spindle-frequency
and density statistics. Shared functions are in `figure5_sleep/figutils/`.

## Dependencies and inputs

Dependency specifications are provided in each analysis directory's
`requirements*.txt`, `requirements.lock` or `pyproject.toml` files. Additional
speech plotting dependencies are in `nbu_audio/requirements-plotting.txt`.

Research data and study-specific configuration are maintained separately from
the code. Configuration is handled by `configure_private.py`,
`publication_private_config.py` and the configuration files in each analysis
directory. Section READMEs describe the required inputs and statistical methods.
