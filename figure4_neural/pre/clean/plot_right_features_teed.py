"""Replot the two right-hemisphere panels with visit-average right TEED."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_analysis as original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spaced-significance", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = root / "analysis_results/figures"
    features = pd.read_csv(root / "analysis_results/daytime_specparam_10s_features.csv")
    styles = original._build_visit_styles(features, [])
    labels = {"day 0": "day -1", "day 1": "day 0", "month 12": "year 1"}
    for style in styles.values():
        style["label"] = labels.get(style["label"], style["label"])
    features = original._median_5min_features(features)
    right = features.loc[features.hemisphere == "right"]
    stats = pd.read_csv(out / "visit_vs_first_visit_stats_median5min.csv")
    for row in stats.loc[stats.hemisphere == "right"].itertuples():
        original.BH_Q[("visits", "right", row.feature, (int(row.visit), row.date))] = row.q_value_bh

    # Match the original figure's labels to the stimulation table's segments,
    # following fit_madrs_visit_average_teed.py (the baseline labels differ).
    segments = {
        _private_text("{{PRIVATE_VALUE_003}} Stim off"): "day -1", _private_text("{{PRIVATE_VALUE_037}}"): "day 0",
        _private_text("{{PRIVATE_VALUE_005}}"): "week 1", _private_text("{{PRIVATE_VALUE_007}}"): "month 6",
        _private_text("{{PRIVATE_VALUE_008}}"): "month 9", _private_text("{{PRIVATE_VALUE_009}}"): "year 1",
    }
    stimulation = pd.read_csv(root / "stim-parameters/average_daytime_settings_teed.csv")
    teed = stimulation.loc[stimulation.hemisphere == "right"].set_index("visit").teed_uW
    keys = sorted(styles, key=lambda key: styles[key]["order"])
    doses = np.array([teed.loc[segments[key[1]]] for key in keys])
    assert np.isfinite(doses).all() and doses[0] == 0
    color = "#C45122"
    fig, axes = plt.subplots(1, 2, figsize=(10, 7.5 if args.spaced_significance else 4.4))
    for ax, feature, title, ylabel in zip(
        axes,
        ["low_beta_band_power_sum", "aperiodic_offset"],
        ["Right | Low beta", "Right | Aperiodic offset"],
        ["Low beta band power sum [dB]", "Aperiodic offset"],
    ):
        original._draw_feature_panel(ax, right, feature, title, "right_features_teed",
                                     "right", styles, "visits")
        if args.spaced_significance:
            # Put each comparison in its own lane above both data series.
            for line in list(ax.lines):
                x = np.asarray(line.get_xdata())
                if len(x) == 4 and x[0] == x[1] == 0 and x[2] == x[3]:
                    line.remove()
            for annotation in list(ax.texts):
                annotation.remove()
            low, high = ax.get_ylim()
            ax.set_ylim(0, 1.85 * high)
            for index, key in enumerate(keys[1:], start=1):
                q = original.BH_Q[("visits", "right", feature, key)]
                if not np.isfinite(q):
                    continue
                y = 0.43 + (index - 1) * 0.04
                ax.plot([0, 0, index, index], [y, y + 0.012, y + 0.012, y],
                        transform=ax.get_xaxis_transform(), color="black", linewidth=0.6)
                label = "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."
                ax.text(index / 2, y + 0.016, label, transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(range(len(keys)), [styles[key]["label"] for key in keys])
        ax.tick_params(axis="x", labelbottom=True, labelrotation=35, labelsize=9)
        ax.tick_params(axis="y", labelsize=9)
        secondary = ax.twinx()
        secondary.plot(range(len(keys)), doses, "o--", color=color, linewidth=1.5,
                       markersize=4, label="Right TEED")
        secondary.set_ylabel("Right TEED [µW]", color=color, fontsize=10)
        secondary.tick_params(axis="y", colors=color, labelsize=9)
        secondary.spines["right"].set_color(color)
        secondary.spines["top"].set_visible(False)
        # Leave the upper part of the panels clear for significance brackets.
        if args.spaced_significance:
            # Keep TEED above the significance lanes and neural boxplots.
            secondary.set_ylim(-3000, 1800)
            secondary.set_yticks([0, 500, 1000, 1500])
        else:
            secondary.set_ylim(-80, 2300)
        secondary.grid(False)
    fig.legend(handles=[axes[0].figure.axes[2].lines[0]], loc="upper center",
               bbox_to_anchor=(0.5, 0.96), frameon=False, fontsize=9)
    fig.suptitle("Daytime neural features | 5-minute medians", fontsize=12, y=1.01)
    fig.text(0.5, 0.015,
             "vs day -1; original BH-adjusted q: * < 0.05, ** < 0.01, *** < 0.001; n.s. ≥ 0.05\n"
             "TEED: visit-average right stimulation settings; week 1 uses ON intervals.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.11, 1, 0.91], w_pad=2.5)
    stem = out / "daytime_right_low_beta_aperiodic_offset_median5min_teed"
    if args.spaced_significance:
        stem = stem.with_name(stem.name + "_option2_spaced")
    for extension in ("pdf", "png", "svg"):
        fig.savefig(stem.with_suffix("." + extension), dpi=300, bbox_inches="tight")
    pd.DataFrame({"visit": [styles[key]["label"] for key in keys],
                  "date": [key[1] for key in keys], "right_teed_uW": doses}).to_csv(
                      stem.with_suffix(".csv"), index=False)
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
