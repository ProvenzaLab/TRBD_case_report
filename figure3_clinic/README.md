# Figure 3: clinic neural and behavioral analyses

| File | Purpose |
| --- | --- |
| `paper_figure_2_ephys.py` | Figure 3 neural features and visit comparisons |
| `spectra_date_colorcoded.py` | Spectra by visit and recording contact |
| `plot_behavior.py` | Facial-activity clusters and associations with MADRS |
| `behavior_plots.py` | Shared behavior plotting functions |
| `build_workbook.py` | Supplementary workbook export |
| `build_supplementary_table_ephys.py` | Responder and non-responder neural-feature statistics |
| `refit_fau.py` | StandardScaler, PCA and KMeans refitting from extracted facial action units |

Dependencies are specified in `requirements.txt`, `requirements-tested.txt`
and `requirements-refit.txt`. The refitting dependencies are required for
`refit_fau.py`.

## Inputs

The analysis uses saved PSDs, clinical ratings, stimulation and contact
annotations, and facial-activity PCA coordinates and cluster labels.
Model refitting requires extracted facial action units. Research inputs and
visit-exclusion settings are maintained separately from the code.

## Methods

Behavior analyses use two principal components and three KMeans clusters,
with seed 42 and 50 initializations. Routine plotting aggregates saved
frame-level labels into visit-level cluster proportions.

Neural-feature comparisons use two-sided independent permutation tests,
10,000 resamples and seed 42, with exact enumeration when fewer partitions
exist. BH correction is applied across eight features per hemisphere.
Statistics include means, population standard deviations and small-sample
corrected Hedges' g; positive values indicate higher responder values.

The electrophysiology script retains its historical Figure 2 filename while
providing the Figure 3 analysis. Figure outputs are written to `figures/`;
behavior outputs are written to `behavior_analysis/preprocessed/`.
