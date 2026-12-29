# Longitudinal multimodal Figure 2

This repository reproduces Figure 2, its left-hemisphere counterpart, the
clinical item-score supplement, and Supplementary Table 3. The analysis aligns
clinical ratings, Qualtrics self-reports, Oura measurements, and chronic LFP
recordings. Participant data, local settings, and generated results stay local.

## Setup

Dependencies are listed in `requirements.lock` and `requirements-linux-tested.txt`.
From this directory:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
cp config.example.yaml config.yaml
```

Set the participant ID, home time zone, and input paths in the ignored
`config.yaml`. Set `analysis_end_date` to the last day before blinded
discontinuation, and enter any adjudicated clinical scores locally. The
clinical workbook supplies implantation and activation dates. Sustained
response onset is computed from the MADRS assessments.

Inputs follow this layout:

```text
CLINICAL_FOLDER/DBS in TRBD Clinical Outcomes Master Database*.xlsx
CLINICAL_FOLDER/PATIENT Data*.xlsx
PROJECT_ROOT/PATIENT/oura/
PROJECT_ROOT/PATIENT/LFP/
PROJECT_ROOT/PATIENT/qualtrics/{ASRM,PHQ-8}/YEAR/
```

The second workbook is required for the item-score supplement. Use Oura and
Percept JSON exports and one Qualtrics CSV per response. The pipeline selects
LFP recordings by recorded hemisphere. Verify the sensing band against the
device settings before using the figure's 9-Hz label.

## Reproduce

```sh
python run.py --hemisphere both
python -m figure2.plotting.clinical_subscores
python -m figure2.plotting.supplementary_table
```

The main pipeline reads local inputs, derives daily measures, runs the
association and phase comparisons, and exports the bilateral figures.
To rebuild from saved local inputs, add `--from-cache` to the main pipeline or
the item-score command. Use `python run.py --help` for individual stages.

Outputs are written under the configured results directory:

- `{right,left}/full_figure/` contains the figures as PDF, SVG, and 600-dpi TIFF,
  with legends and a CSV of the displayed Panel F correlations.
- `supplementary/clinical_subscores/` contains the MADRS and YMRS item-score
  figure and its source and plotted tables.
- `supplementary/table_3/` contains full-precision association and phase
  comparison CSVs, the caption, and source hashes. The selected figure
  associations are also exported to `manuscript/figure_associations.csv`.

SVG and PDF preserve vector artwork. Native AI export uses Adobe Illustrator
on macOS and verifies that text remains editable. For native AI, run
`FIGURE2_HEMISPHERE=right python -m figure2.plotting.full_figure --export-ai`
(or set the hemisphere to `left`). The item-score command also accepts
`--export-ai`.

[Manuscript methods](docs/methods.md) and [analysis details](docs/analysis.md)
describe the processing, correction groups, and limitations.
