
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text
import pandas as pd
import os
import argparse
import numpy as np
from scipy import stats
from matplotlib import pyplot as plt
import seaborn as sns

# set font arial 5
font = {"family": "Arial", "size": 5}
plt.rc("font", **font)
plt.rcParams["axes.unicode_minus"] = False
plt.rc("axes", linewidth=0.5)
plt.rc("xtick", labelsize=5)
plt.rc("ytick", labelsize=5)
plt.rc("xtick.major", size=2.0, width=0.4)
plt.rc("ytick.major", size=2.0, width=0.4)

os.makedirs("figures", exist_ok=True)

# Argument parsing to optionally toggle significance annotations
parser = argparse.ArgumentParser(description="Analyze NBU audio features with optional significance annotations.")
parser.add_argument("--annotate", dest="add_annotations", action="store_true", default=True,
                    help="Add significance bars on top of the boxplot (default: True).")
parser.add_argument("--no-annotate", dest="add_annotations", action="store_false",
                    help="Disable significance bars and save standard boxplot only.")
parser.add_argument("--window-minutes", type=int, default=None,
                    help="Analyze feature medians in non-overlapping clock-aligned windows.")
parser.add_argument("--correction", choices=["bonferroni", "fdr_bh"], default="bonferroni",
                    help="Multiple-testing correction method.")
parser.add_argument("--correction-scope", choices=["feature", "all"], default="feature",
                    help="Correct within each feature or across all feature/visit comparisons.")
args, _ = parser.parse_known_args()
if args.window_minutes is not None and args.window_minutes <= 0:
    parser.error("--window-minutes must be positive")
output_prefix = "figures/NBU_audio_features"
if args.window_minutes is not None:
    output_prefix += f"_{args.window_minutes}min_medians"
if args.correction != "bonferroni":
    output_prefix += f"_{args.correction}"
if args.correction_scope == "all":
    output_prefix += f"_{args.correction}_all_features" if args.correction == "bonferroni" else "_all_features"
ADD_SIGNIFICANCE_BARS = args.add_annotations

# set fontsize to be 5
plt.rcParams.update({"font.size": 5})

df = pd.read_csv("TRBD001_NBU_audio_features_all.csv")
df["time"] = pd.to_datetime(df["time"], utc=True)
df["date"] = df["time"].dt.date
# sort by time
df = df.sort_values(by="time").reset_index(drop=True)

# setup a colum NBU_VISIT
# {{PRIVATE_VALUE_008}} and {{PRIVATE_VALUE_042}} is "Month 9)
# {{PRIVATE_VALUE_002}} and {{PRIVATE_VALUE_056}} is "Month -2"
# {{PRIVATE_VALUE_003}}   is "Day 0"
# {{PRIVATE_VALUE_004}} and {{PRIVATE_VALUE_037}} is "Day 1"
# {{PRIVATE_VALUE_005}} and {{PRIVATE_VALUE_036}} is "Week 1"
# {{PRIVATE_VALUE_006}} and {{PRIVATE_VALUE_058}} is "Week 2"
# {{PRIVATE_VALUE_007}} and {{PRIVATE_VALUE_041}} is "Month 6"
# {{PRIVATE_VALUE_008}} and {{PRIVATE_VALUE_042}} is "Month 9"
# {{PRIVATE_VALUE_009}} and {{PRIVATE_VALUE_043}} is "Year 1"
def map_date_to_visit(time_):
    date = time_.date()
    if date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_008}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_042}}")).date()]:
        return "Month 9"
    elif date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_002}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_056}}")).date()]:
        return "Month -2"
    # and smaller than {{PRIVATE_VALUE_035}}  # <-- this is the time some of first percept recording with on
    # the actual on time-point was during programming
    elif date == pd.Timestamp(_private_text("{{PRIVATE_VALUE_003}}")).date() or (date == pd.Timestamp(_private_text("{{PRIVATE_VALUE_004}}")).date() and time_ < pd.Timestamp(_private_text("{{PRIVATE_VALUE_057}}"), tz="America/Chicago").tz_convert("UTC")):
        return "Day 0"
    elif date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_004}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_037}}")).date()] and time_ > pd.Timestamp(_private_text("{{PRIVATE_VALUE_057}}"), tz="America/Chicago").tz_convert("UTC"):
        return "Day 1"
    elif date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_005}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_036}}")).date()]:
        return "Week 1"
    elif date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_006}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_058}}")).date()]:
        return "Week 2"
    elif date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_007}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_041}}")).date()]:
        return "Month 6"
    elif date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_008}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_042}}")).date()]:
        return "Month 9"
    elif date in [pd.Timestamp(_private_text("{{PRIVATE_VALUE_009}}")).date(), pd.Timestamp(_private_text("{{PRIVATE_VALUE_043}}")).date()]:
        return "Year 1"
    else:
        return None

df["NBU_VISIT"] = df["time"].apply(map_date_to_visit)

if args.window_minutes is not None:
    # Keep visits separate even if a treatment boundary falls within a window.
    # Each occupied window contributes one equally weighted observation.
    window_features = ["valence", "arousal", "dominance"]
    df["window_start"] = df["time"].dt.floor(f"{args.window_minutes}min")
    grouped = df.dropna(subset=["NBU_VISIT"]).groupby(
        ["NBU_VISIT", "window_start"], sort=True
    )
    window_medians = grouped[window_features].median()
    window_medians["utterance_count"] = grouped.size()
    for feature in window_features:
        window_medians[f"{feature}_count"] = grouped[feature].count()
    df = window_medians.reset_index()
    df.to_csv(f"{output_prefix}_windows.csv", index=False)

# there are columns valence, arousal, dominance
# I want to plot for each a kde plot with the x axis being either valence, arousal, dominance and the y axis being the density, and the hue being the date
# save the figures, with the three rows under "figures" as a pdf

# total patient-speech utterances: df.shape (10721)
# mean, std
#df.groupby("NBU_VISIT").count()["date"].mean() /std
# 1340 pm 388

# Color-code each visit explicitly.
colors_order = ["Month -2", "Day 0", "Day 1", "Week 1", "Week 2", "Month 6", "Month 9", "Year 1"]
color_dict = {
    "Month -2": "#5A5A5A",
    "Day 0": "#440154",
    "Day 1": "#414487",
    "Week 1": "#2A788E",
    "Week 2": "#539CA6",
    "Month 6": "#22A884",
    "Month 9": "#7AD151",
    "Year 1": "#FDE725",
}

plt.figure(figsize=(5, 7.5))
plt.subplot(3, 1, 1)
sns.kdeplot(data=df, x="valence", hue="NBU_VISIT", fill=True, palette=color_dict, common_norm=False, hue_order=colors_order)
plt.subplot(3, 1, 2)
sns.kdeplot(data=df, x="arousal", hue="NBU_VISIT", fill=True, palette=color_dict, common_norm=False, hue_order=colors_order)
plt.subplot(3, 1, 3)
sns.kdeplot(data=df, x="dominance", hue="NBU_VISIT", fill=True, palette=color_dict, common_norm=False, hue_order=colors_order)
plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")

# show also the boxplot melted the dataframe s.t. "valence", "arousal", "dominance" are in a single column called "feature", and the values are in a column called "value"
df_melted = df.melt(id_vars=["NBU_VISIT"], value_vars=["valence", "arousal", "dominance"], var_name="feature", value_name="value")

# plt.figure(figsize=(3, 2))
# sns.boxplot(
#     data=df_melted,
#     hue="NBU_VISIT",
#     y="value",
#     x="feature",
#     palette="viridis",
#     hue_order=colors_order,
#     showfliers=False,
#     showmeans=True,
#     meanprops={"markersize": 3},
# )
# # sns.swarmplot(data=df_melted, hue="NBU_VISIT",
# #               y="value", x="feature", color=".25", hue_order=colors_order,
# #               legend=False, dodge=True, alpha=0.5, size=1)
# plt.savefig("figures/NBU_audio_features_boxplot_small.pdf", bbox_inches="tight")

# -------------------------------------------------------------------------
# Descriptive statistics: mean and std for each group
# -------------------------------------------------------------------------
features = ["valence", "arousal", "dominance"]
reference_visit = "Day 0"
other_groups = [g for g in colors_order if g != reference_visit]

stats_rows = []
for feat in features:
    for group in colors_order:
        vals = df[df["NBU_VISIT"] == group][feat].dropna()
        stats_rows.append({
            "feature": feat,
            "group": group,
            "count": len(vals),
            "mean": vals.mean(),
            "std": vals.std(),
        })

df_stats = pd.DataFrame(stats_rows)
print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS: MEAN & STD FOR EACH GROUP")
print("=" * 70)
print(df_stats.to_string(index=False))
df_stats.to_csv(f"{output_prefix}_group_stats.csv", index=False)

# -------------------------------------------------------------------------
# Permutation test (10,000 iterations) comparing every other visit to Day 0
# with selectable correction method and scope
# -------------------------------------------------------------------------
def run_permutation_test(a, b, n_resamples=10000, random_state=42):
    res = stats.permutation_test(
        (a, b),
        lambda x, y, axis: np.mean(x, axis=axis) - np.mean(y, axis=axis),
        permutation_type="independent",
        n_resamples=n_resamples,
        batch=100,
        alternative="two-sided",
        vectorized=True,
        random_state=random_state,
    )
    return res.pvalue, res.statistic

perm_test_rows = []
n_tests = len(other_groups)  # seven comparisons per feature against Day 0

for feat in features:
    base_vals = df[df["NBU_VISIT"] == reference_visit][feat].dropna().values

    # Compare each other visit, including Month -2, to Day 0
    for g in other_groups:
        yg = df[df["NBU_VISIT"] == g][feat].dropna().values
        pval, diff = run_permutation_test(yg, base_vals)

        perm_test_rows.append({
            "feature": feat,
            "group": g,
            "reference": reference_visit,
            "diff_mean": diff,
            "p_raw": pval,
            "n_tests": n_tests,
        })

df_perm = pd.DataFrame(perm_test_rows)
correction_groups = (
    [df_perm.index] if args.correction_scope == "all" else
    [df_perm.index[df_perm["feature"] == feat] for feat in features]
)
for indices in correction_groups:
    pvalues = df_perm.loc[indices, "p_raw"].to_numpy()
    if args.correction == "fdr_bh":
        order = np.argsort(pvalues)
        ranked = pvalues[order] * len(pvalues) / np.arange(1, len(pvalues) + 1)
        adjusted = np.empty_like(pvalues)
        adjusted[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    else:
        adjusted = np.minimum(1.0, pvalues * len(pvalues))
    df_perm.loc[indices, "p_adj"] = adjusted
    df_perm.loc[indices, "n_tests"] = len(pvalues)
df_perm["correction"] = args.correction
df_perm["correction_scope"] = args.correction_scope
# Use the corrected p-values for each significance tier.
df_perm["significance"] = np.select(
    [df_perm["p_adj"] < 0.001, df_perm["p_adj"] < 0.01, df_perm["p_adj"] < 0.05],
    ["***", "**", "*"],
    default="n.s.",
)
print("\n" + "=" * 90)
print(f"PERMUTATION TEST COMPARISONS (10,000 RESAMPLES, {args.correction}, SCOPE={args.correction_scope})")
print("=" * 90)
print(df_perm.to_string(index=False))
df_perm.to_csv(f"{output_prefix}_permutation_tests.csv", index=False)

# -------------------------------------------------------------------------
# Optional: Boxplot with significance bars on top
# -------------------------------------------------------------------------
if ADD_SIGNIFICANCE_BARS:
    #with plt.rc_context({"font.size": 5}):
    fig, ax = plt.subplots(figsize=(2.7, 1.25))
    sns.boxplot(
        data=df_melted,
        hue="NBU_VISIT",
        y="value",
        x="feature",
        palette=color_dict,
        hue_order=colors_order,
        showfliers=False,
        showmeans=True,
        meanprops={"markersize": 1},
        linewidth=0.5,
        boxprops={"linewidth": 0.5},
        whiskerprops={"linewidth": 0.5},
        ax=ax,
    )
    for box in ax.patches:
        facecolor = box.get_facecolor()
        box.set_facecolor((*facecolor[:3], 0.55))

    n_hues = len(colors_order)
    width = 0.8 / n_hues

    def get_x_coord(feat_name, visit_name):
        feat_idx = features.index(feat_name)
        h_idx = colors_order.index(visit_name)
        return feat_idx + (h_idx - (n_hues - 1) / 2) * width

    def draw_significance_bracket(ax, x1, x2, y, h, label):
        ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], lw=0.6, color="black")
        ax.text((x1 + x2) / 2, y, label, ha="center", va="bottom", fontsize=6, color="black")

    y_start = 1.01
    dy = 0.045
    h_tick = 0.012

    for feat_idx, feat in enumerate(features):
        current_y = y_start
        x_reference = get_x_coord(feat, reference_visit)

        feat_tests = df_perm[df_perm["feature"] == feat]
        for _, row in feat_tests.iterrows():
            x_target = get_x_coord(feat, row["group"])
            draw_significance_bracket(ax, x_reference, x_target, current_y, h_tick, row["significance"])
            current_y += dy

    if args.window_minutes is not None:
        ax.set_ylabel(f"{args.window_minutes}-min median")
    ax.set_ylim(-0.08, y_start + len(other_groups) * dy + 0.04)
    ax.legend(title="NBU_VISIT", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=True)
    fig.savefig(f"{output_prefix}_boxplot_annotated.pdf", bbox_inches="tight")
    fig.savefig(f"{output_prefix}_boxplot_annotated.png", dpi=300, bbox_inches="tight")
    print(f"\nSaved annotated boxplot to {output_prefix}_boxplot_annotated.pdf")
