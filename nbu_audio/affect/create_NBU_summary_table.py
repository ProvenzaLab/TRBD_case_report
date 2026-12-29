"""Export 5-minute median summaries and Bonferroni correction across all 21 comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd

prefix = Path('figures/NBU_audio_features_5min_medians')
summary = pd.read_csv(f'{prefix}_group_stats.csv')
tests = pd.read_csv(f'{prefix}_bonferroni_all_features_permutation_tests.csv')
assert len(tests) == 21 and tests.reference.eq('Day 0').all()
tests['p_bonferroni'] = np.minimum(1.0, tests['p_raw'] * len(tests))
table = summary.merge(tests[['feature', 'group', 'p_raw', 'p_bonferroni']],
                      on=['feature', 'group'], how='left', validate='one_to_one')
# Signed standardized mean difference: comparison visit minus reference visit.
# Use unrounded sample statistics and the usual small-sample correction.
reference = summary.loc[summary['group'].eq('Day 0')].set_index('feature')
ref_n = table['feature'].map(reference['count'])
ref_mean = table['feature'].map(reference['mean'])
ref_std = table['feature'].map(reference['std'])
df = table['count'] + ref_n - 2
pooled_sd = np.sqrt(((table['count'] - 1) * table['std'] ** 2
                     + (ref_n - 1) * ref_std ** 2) / df)
table['hedges_g'] = (1 - 3 / (4 * df - 1)) * (table['mean'] - ref_mean) / pooled_sd
table.loc[table['group'].eq('Day 0'), 'hedges_g'] = np.nan
table['group'] = table['group'].replace({'Day 0': 'Day -1', 'Day 1': 'Day 0'})
table['mean_pm_std'] = [f'{mean:.5f} ± {std:.5f}' for mean, std in zip(table['mean'], table['std'])]
table = table.rename(columns={'feature': 'measure', 'group': 'visit', 'count': 'n_windows'})
table = table[['measure', 'visit', 'n_windows', 'mean_pm_std', 'p_raw', 'p_bonferroni', 'hedges_g']]
assert table.loc[table.visit.eq('Day -1'), 'p_raw'].isna().all()
assert table.p_raw.notna().sum() == 21
assert (table.loc[table.p_raw.notna(), 'p_bonferroni'] >= table.loc[table.p_raw.notna(), 'p_raw'] - 1e-12).all()
table.to_csv(f'{prefix}_summary_table.csv', index=False, float_format='%.5f')
notes = ('Values are mean ± sample SD across occupied, non-overlapping 5-minute window medians. '
         'n is the number of windows. Original Day 0 is labeled Day -1; original Day 1 is labeled Day 0. '
         'Two-sided permutation tests (10,000 resamples) compare means of window medians against Day -1. '
         'Bonferroni correction covers all 21 tests together (3 measures × 7 visits). '
         "Hedges' g is (visit mean − Day -1 mean) / pooled sample SD, corrected by "
         'J = 1 − 3 / [4(n_visit + n_reference − 2) − 1]. '
         'Positive g indicates a higher mean than Day -1. '
         'The reference visit has no p-value or effect size.\n\n')
lines = ["| Measure | Visit | n | Mean ± SD | Raw p | Bonferroni p | Hedges' g |",
         '|---|---|---:|---:|---:|---:|---:|']
for row in table.itertuples(index=False):
    raw = '—' if pd.isna(row.p_raw) else f'{row.p_raw:.5f}'
    fdr = '—' if pd.isna(row.p_bonferroni) else f'{row.p_bonferroni:.5f}'
    g = '—' if pd.isna(row.hedges_g) else f'{row.hedges_g:.5f}'
    lines.append(f'| {row.measure.title()} | {row.visit} | {row.n_windows} | {row.mean_pm_std} | {raw} | {fdr} | {g} |')
Path(f'{prefix}_summary_table.md').write_text(notes + '\n'.join(lines) + '\n')
print('\n'.join(lines))
