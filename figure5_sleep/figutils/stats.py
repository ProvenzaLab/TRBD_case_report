"""Comparisons of every visit with the baseline night (Fig. 5e-f, Supplementary Figs. 1 and 2).

For each channel, N_PAIRS random pairs of values (one from the visit, one from the baseline, with replacement) give
the observed distribution of visit - baseline differences, and N_PAIRS random pairs from both nights pooled give the
null distribution. A permutation test compares the medians of the two, and Benjamini-Hochberg corrects across all
comparisons of a feature (18: both EEG channels and every LFP contact also recorded at baseline).

Each pair counts as an independent value, so p depends on N_PAIRS as well as on the data.
"""
import zlib

import numpy as np
import pandas as pd
from scipy import stats as sps

from .config import BASELINE, VISITS

N_PAIRS = 250
N_PERM = 10000
PERM_CHUNK = 500        # permutations computed at once
MIN_VALUES = 10         # values each night needs on a channel to be compared
ALPHA = 0.05
SEED = 0


def fdr(p):
    """Benjamini-Hochberg across the non-missing p-values."""
    out = pd.Series(np.nan, index=p.index)
    valid = p.notna()
    if valid.any():
        out[valid] = sps.false_discovery_control(p[valid].values)
    return out


def hedges_g(base, visit):
    """Mean difference (visit - base) over the pooled SD, with the small-sample correction."""
    dof = len(base) + len(visit) - 2
    sd = np.sqrt(((len(base) - 1) * np.var(base, ddof=1) + (len(visit) - 1) * np.var(visit, ddof=1)) / dof)
    return (1 - 3 / (4 * dof - 1)) * (np.mean(visit) - np.mean(base)) / sd if sd else np.nan


def median_permutation_test(a, b, rng):
    """Two-sided permutation test of median(b) - median(a), and Cliff's delta of b against a."""
    observed = np.median(b) - np.median(a)
    pooled = np.concatenate([a, b])
    null = []
    for start in range(0, N_PERM, PERM_CHUNK):
        perms = rng.permuted(np.tile(pooled, (min(PERM_CHUNK, N_PERM - start), 1)), axis=1)
        null.append(np.median(perms[:, len(a):], axis=1) - np.median(perms[:, :len(a)], axis=1))
    null = np.concatenate(null)
    p = (1 + np.sum(np.abs(null) >= np.abs(observed) * (1 - 1e-9))) / (N_PERM + 1)
    u, _ = sps.mannwhitneyu(b, a)
    return observed, 2 * u / (len(a) * len(b)) - 1, p


def compare_with_baseline(values):
    """values: {(visit, channel): array}. Returns (one row per comparison, {(visit, channel): (observed, null)})."""
    rows, draws = [], {}
    for (visit, channel), other in values.items():
        base = values.get((BASELINE, channel))
        if visit == BASELINE or base is None:
            continue
        row = dict(visit=visit, channel=channel, n_baseline=len(base), n_visit=len(other),
                   median_baseline=np.median(base), mean_baseline=base.mean(), sd_baseline=base.std(ddof=1),
                   median_visit=np.median(other), mean_visit=other.mean(), sd_visit=other.std(ddof=1),
                   hedges_g=hedges_g(base, other), n_pairs=N_PAIRS)
        if min(len(base), len(other)) >= MIN_VALUES:
            # one generator per comparison, so its p does not depend on which others are run
            rng = np.random.default_rng([SEED, zlib.crc32(f'{channel}|{VISITS[visit]["recording"]}'.encode())])
            observed = rng.choice(other, N_PAIRS) - rng.choice(base, N_PAIRS)
            pool = np.concatenate([base, other])
            null = rng.choice(pool, N_PAIRS) - rng.choice(pool, N_PAIRS)
            diff, delta, p = median_permutation_test(null, observed, rng)
            row.update(median_pair_difference=np.median(observed), median_null_difference=np.median(null),
                       difference_of_medians=diff, cliffs_delta=delta, p=p)
            draws[(visit, channel)] = (observed, null)
        rows.append(row)
    table = pd.DataFrame(rows)
    table['q'] = fdr(table['p'])
    table['stars'] = table['q'].map(stars)
    return table, draws


def stars(q):
    if np.isnan(q):
        return ''
    return next((s for threshold, s in ((1e-3, '***'), (1e-2, '**'), (ALPHA, '*')) if q < threshold), 'n.s.')
