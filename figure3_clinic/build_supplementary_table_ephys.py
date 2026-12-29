"""Build the resting-state supplementary table from the figure's exported data.

Descriptive SD uses ddof=0 to match the figure annotations. Two-sided independent
permutation tests (10,000 resamples, seed 42) and BH correction across eight
features per hemisphere match paper_figure_2_ephys.py. Hedges' g uses pooled
sample variance and the exact small-sample correction; positive means R > NR.
Each row contains both groups, with NR as the comparison reference.
"""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[1]))
from publication_private_config import resolve as _private_text

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parent / "figures"
SUFFIX = _private_text("_exclude_{{PRIVATE_VALUE_018}}")
FEATURES = ["delta", "theta", "alpha", "low_beta", "high_beta", "low_gamma",
            "exponent", "offset"]


def build_table():
    data = pd.read_csv(ROOT / f"supplementary_figure2_ephys_1_values{SUFFIX}.csv")
    data = data.loc[data.band.isin(FEATURES)]
    rows = []
    for hemisphere in ("left", "right"):
        comparisons = []
        for feature in FEATURES:
            selected = data.loc[(data.hemisphere == hemisphere) & (data.band == feature)]
            nr = selected.loc[~selected.responder, "value"].to_numpy()
            r = selected.loc[selected.responder, "value"].to_numpy()
            if min(len(nr), len(r)) < 2 or not np.isfinite(np.r_[nr, r]).all():
                raise ValueError(f"Insufficient or invalid data for {hemisphere} {feature}")
            p = stats.permutation_test(
                (nr, r), statistic=lambda x, y: np.mean(x) - np.mean(y),
                vectorized=False, n_resamples=10000, alternative="two-sided",
                random_state=42,
            ).pvalue
            df = len(nr) + len(r) - 2
            pooled = np.sqrt(((len(nr)-1)*nr.var(ddof=1) +
                              (len(r)-1)*r.var(ddof=1)) / df)
            correction = np.exp(gammaln(df/2) - .5*np.log(df/2) - gammaln((df-1)/2))
            g = correction * (r.mean() - nr.mean()) / pooled if pooled > 0 else np.nan
            comparisons.append((feature, nr, r, p, g))
        q_values = multipletests([c[3] for c in comparisons], method="fdr_bh")[1]
        for (feature, nr, r, p, g), q in zip(comparisons, q_values):
            rows.append(dict(
                hemisphere=hemisphere.title(),
                frequency_band=feature.replace("_", " ").capitalize(),
                non_responder_mean_pm_std=f"{nr.mean():.3f} ± {nr.std(ddof=0):.3f}",
                non_responder_n=len(nr),
                responder_mean_pm_std=f"{r.mean():.3f} ± {r.std(ddof=0):.3f}",
                responder_n=len(r),
                p_value=f"{p:.5f}",
                q_value_bh=f"{q:.5f}",
                hedges_g=f"{g:.3f}",
            ))
    output = ROOT / f"supplementary_table_ephys{SUFFIX}_bh.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {len(rows)} rows to {output}")
    return pd.DataFrame(rows)
