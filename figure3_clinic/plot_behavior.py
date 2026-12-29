"""Redraw the 16-visit behavior figures from validated saved PCA/cluster results."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[1]))
from publication_private_config import resolve as _private_text

import json
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_plots import (
    aggregate_date_cluster_proportions,
    build_long_plot_df,
    _cluster_colors_by_pc2,
    plot_madrs_vs_cluster_proportion,
    plot_pc_scatter_by_cluster,
)

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "behavior_analysis" / "preprocessed" / _private_text("madrs_cluster_proportion_scatter_exclude_{{PRIVATE_VALUE_019}}_{{PRIVATE_VALUE_020}}")


def main():
    data_dir = HERE / "data" / "behavior"
    metadata = json.loads((data_dir / "provenance.json").read_text())
    frames = pd.read_parquet(data_dir / "frame_clusters.parquet")
    if set(frames.date) != set(metadata["retained_dates"]) or len(frames) != metadata["n_frames"]:
        raise ValueError("Cached behavior data does not match the reference run")
    if len(metadata["retained_dates"]) != 16 or not frames.cluster.isin([0, 1, 2]).all():
        raise ValueError("Expected 16 visits and three saved clusters")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    date_df = aggregate_date_cluster_proportions(frames, 3)
    np.testing.assert_allclose(date_df[[f"p_cluster_{i}" for i in range(3)]].sum(axis=1), 1)
    long_df = build_long_plot_df(date_df, 3)
    colors = _cluster_colors_by_pc2(frames, 3)
    plot_madrs_vs_cluster_proportion(long_df, str(OUTPUT), 3, False, colors)
    plot_pc_scatter_by_cluster(frames, str(OUTPUT), 3, metadata["pca_explained_variance_ratio"], colors)
    date_df.to_csv(OUTPUT / "date_cluster_proportions.csv", index=False)
    long_df.to_csv(OUTPUT / "date_cluster_proportions_long_for_plot.csv", index=False)
    stats = pd.read_csv(OUTPUT / "madrs_cluster_correlation_stats.csv")
    stats["pearson_p_bonferroni"] = (stats.pearson_p * 3).clip(upper=1)
    stats.to_csv(OUTPUT / "correlation_stats_with_correction.csv", index=False)


if __name__ == "__main__":
    main()
