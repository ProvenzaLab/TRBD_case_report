"""Statistics tables of the spindle frequency (Fig. 5e-f) and density (Supplementary Fig. 2) comparisons.

One CSV per feature in tables/, one row per channel and visit. N, mean and SD describe the visit's own values: spindles
for the frequency, clock minutes for the density. p (permutation test), q (p after Benjamini-Hochberg correction across
the 18 comparisons of the feature) and Hedges' g compare the visit with Day -1 on the same channel, so they are empty
for Day -1; a positive g is a higher value than on Day -1. LFP contacts recorded on Day -1 only have no comparison and
are left out.
"""
import pandas as pd

from figutils.config import BASELINE, SIGNAL_TITLES, TABLE_DIR, VISITS, side_of, signal_of
from figutils.spindles import compare_density, compare_frequency

TABLES = {      # file name: (comparisons, what N counts, unit)
    'spindle_frequency_stats': (compare_frequency, 'spindles', 'Hz'),
    'spindle_density_stats': (compare_density, 'minutes', 'spindles/min'),
}


def report(comparisons, counted, unit):
    """The comparisons (figutils/stats.py) as a table with a row per channel and visit, Day -1 included."""
    names = [f'N ({counted})', f'Mean ({unit})', f'SD ({unit})', 'p (permutation test)', 'q (BH-corrected p)',
             "Hedges' g"]
    rows = []
    for channel in sorted(set(comparisons['channel']), key=lambda ch: (signal_of(ch) == 'EEG', side_of(ch), ch)):
        tests = comparisons[comparisons['channel'] == channel].set_index('visit')
        for visit in VISITS:
            if visit == BASELINE:
                values = tests.iloc[0][['n_baseline', 'mean_baseline', 'sd_baseline']]
            elif visit in tests.index:
                values = tests.loc[visit, ['n_visit', 'mean_visit', 'sd_visit', 'p', 'q', 'hedges_g']]
            else:
                continue
            rows.append({'Signal': SIGNAL_TITLES[signal_of(channel)], 'Side': side_of(channel), 'Channel': channel,
                         'Visit': visit} | dict(zip(names, values)))
    return pd.DataFrame(rows)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, (compare, counted, unit) in TABLES.items():
        table = report(compare()[0], counted, unit)
        table.to_csv(TABLE_DIR / f'{name}.csv', index=False, float_format='%.6g')
        print(table.to_string(index=False, float_format='{:.4g}'.format, na_rep=''))
        print(f'Saved {TABLE_DIR / name}.csv\n')


if __name__ == '__main__':
    main()
