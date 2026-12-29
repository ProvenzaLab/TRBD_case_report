import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, permutation_test

CREATE_RESPONDER_BOXPLOTS = True
RESPONSE_THRESHOLD = 0.5
RANDOM_STATE = 42
N_PERMUTATIONS = 9999
RESPONDER_PALETTE = {"NR": "#785286", "R": "#DAE319"}


df_audio = pd.read_csv("/scratch/timonmerk/whisper_nbu/TRBD001_interview_features_all.csv")
df_audio["date"] = pd.to_datetime(df_audio["date"], format="%m/%d/%Y")
unique_dates = df_audio["date"].unique()
list_audio_features = ["Loudness_sma3", "alphaRatio_sma3", "hammarbergIndex_sma3", "slope0-500_sma3", "slope500-1500_sma3", "spectralFlux_sma3", "mfcc1_sma3", "mfcc2_sma3", "mfcc3_sma3", "mfcc4_sma3", "F0semitoneFrom27.5Hz_sma3nz", "jitterLocal_sma3nz", "shimmerLocaldB_sma3nz", "HNRdBACF_sma3nz", "logRelF0-H1-H2_sma3nz", "logRelF0-H1-A3_sma3nz", "F1frequency_sma3nz", "F1bandwidth_sma3nz", "F1amplitudeLogRelF0_sma3nz", "F2frequency_sma3nz", "F2bandwidth_sma3nz", "F2amplitudeLogRelF0_sma3nz", "F3frequency_sma3nz", "F3bandwidth_sma3nz", "F3amplitudeLogRelF0_sma3nz", "F0semitoneFrom27.5Hz_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm", "F0semitoneFrom27.5Hz_sma3nz_percentile20.0", "F0semitoneFrom27.5Hz_sma3nz_percentile50.0", "F0semitoneFrom27.5Hz_sma3nz_percentile80.0", "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2", "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope", "F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope", "F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope", "F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope", "loudness_sma3_amean", "loudness_sma3_stddevNorm", "loudness_sma3_percentile20.0", "loudness_sma3_percentile50.0", "loudness_sma3_percentile80.0", "loudness_sma3_pctlrange0-2", "loudness_sma3_meanRisingSlope", "loudness_sma3_stddevRisingSlope", "loudness_sma3_meanFallingSlope", "loudness_sma3_stddevFallingSlope", "spectralFlux_sma3_amean", "spectralFlux_sma3_stddevNorm", "mfcc1_sma3_amean", "mfcc1_sma3_stddevNorm", "mfcc2_sma3_amean", "mfcc2_sma3_stddevNorm", "mfcc3_sma3_amean", "mfcc3_sma3_stddevNorm", "mfcc4_sma3_amean", "mfcc4_sma3_stddevNorm", "jitterLocal_sma3nz_amean", "jitterLocal_sma3nz_stddevNorm", "shimmerLocaldB_sma3nz_amean", "shimmerLocaldB_sma3nz_stddevNorm", "HNRdBACF_sma3nz_amean", "HNRdBACF_sma3nz_stddevNorm", "logRelF0-H1-H2_sma3nz_amean", "logRelF0-H1-H2_sma3nz_stddevNorm", "logRelF0-H1-A3_sma3nz_amean", "logRelF0-H1-A3_sma3nz_stddevNorm", "F1frequency_sma3nz_amean", "F1frequency_sma3nz_stddevNorm", "F1bandwidth_sma3nz_amean", "F1bandwidth_sma3nz_stddevNorm", "F1amplitudeLogRelF0_sma3nz_amean", "F1amplitudeLogRelF0_sma3nz_stddevNorm", "F2frequency_sma3nz_amean", "F2frequency_sma3nz_stddevNorm", "F2bandwidth_sma3nz_amean", "F2bandwidth_sma3nz_stddevNorm", "F2amplitudeLogRelF0_sma3nz_amean", "F2amplitudeLogRelF0_sma3nz_stddevNorm", "F3frequency_sma3nz_amean", "F3frequency_sma3nz_stddevNorm", "F3bandwidth_sma3nz_amean", "F3bandwidth_sma3nz_stddevNorm", "F3amplitudeLogRelF0_sma3nz_amean", "F3amplitudeLogRelF0_sma3nz_stddevNorm", "alphaRatioV_sma3nz_amean", "alphaRatioV_sma3nz_stddevNorm", "hammarbergIndexV_sma3nz_amean", "hammarbergIndexV_sma3nz_stddevNorm", "slopeV0-500_sma3nz_amean", "slopeV0-500_sma3nz_stddevNorm", "slopeV500-1500_sma3nz_amean", "slopeV500-1500_sma3nz_stddevNorm", "spectralFluxV_sma3nz_amean", "spectralFluxV_sma3nz_stddevNorm", "mfcc1V_sma3nz_amean", "mfcc1V_sma3nz_stddevNorm", "mfcc2V_sma3nz_amean", "mfcc2V_sma3nz_stddevNorm", "mfcc3V_sma3nz_amean", "mfcc3V_sma3nz_stddevNorm", "mfcc4V_sma3nz_amean", "mfcc4V_sma3nz_stddevNorm", "alphaRatioUV_sma3nz_amean", "hammarbergIndexUV_sma3nz_amean", "slopeUV0-500_sma3nz_amean", "slopeUV500-1500_sma3nz_amean", "spectralFluxUV_sma3nz_amean", "loudnessPeaksPerSec", "VoicedSegmentsPerSec", "MeanVoicedSegmentLengthSec", "StddevVoicedSegmentLengthSec", "MeanUnvoicedSegmentLength", "StddevUnvoicedSegmentLength", "equivalentSoundLevel_dBp", "arousal", "dominance", "valence"]
list_audio_features = [
"F0semitoneFrom27.5Hz_sma3nz_amean",
"F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
"F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2",
"F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope",
"F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope",
"F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope",
"F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope",
"F1frequency_sma3nz_amean",
"F1frequency_sma3nz_stddevNorm",
"F1bandwidth_sma3nz_amean",
"F1bandwidth_sma3nz_stddevNorm",
"F2frequency_sma3nz_amean",
"F2frequency_sma3nz_stddevNorm",
"F2bandwidth_sma3nz_amean",
"F2bandwidth_sma3nz_stddevNorm",
"F3frequency_sma3nz_amean",
"F3frequency_sma3nz_stddevNorm",
"F3bandwidth_sma3nz_amean",
"F3bandwidth_sma3nz_stddevNorm",
"VoicedSegmentsPerSec",
"MeanVoicedSegmentLengthSec",
"StddevVoicedSegmentLengthSec",
"MeanUnvoicedSegmentLength",
"StddevUnvoicedSegmentLength",
"valence",
"arousal",
"dominance",
]
df_audio_mean = df_audio.groupby("date")[list_audio_features + ["MADRS"]].mean().reset_index()
df_audio_mean.to_csv("clean/behavior_analysis/preprocessed/mean_audio_features_per_date.csv")


def hedges_g(responder_values: pd.Series, non_responder_values: pd.Series) -> float:
    """Return signed Hedges' g (responder minus non-responder)."""
    n_responder = len(responder_values)
    n_non_responder = len(non_responder_values)
    degrees_of_freedom = n_responder + n_non_responder - 2
    if n_responder < 2 or n_non_responder < 2 or degrees_of_freedom <= 1:
        return float("nan")

    pooled_variance = (
        (n_responder - 1) * responder_values.var(ddof=1)
        + (n_non_responder - 1) * non_responder_values.var(ddof=1)
    ) / degrees_of_freedom
    if pooled_variance <= 0:
        return float("nan")

    cohens_d = (
        responder_values.mean() - non_responder_values.mean()
    ) / pooled_variance**0.5
    small_sample_correction = 1 - 3 / (4 * degrees_of_freedom - 1)
    return float(cohens_d * small_sample_correction)


def responder_permutation_p(
    responder_values: pd.Series, non_responder_values: pd.Series
) -> float:
    if responder_values.empty or non_responder_values.empty:
        return float("nan")

    result = permutation_test(
        (responder_values.to_numpy(), non_responder_values.to_numpy()),
        statistic=lambda responder, non_responder: (
            responder.mean() - non_responder.mean()
        ),
        n_resamples=N_PERMUTATIONS,
        alternative="two-sided",
        rng=np.random.default_rng(RANDOM_STATE),
    )
    return float(result.pvalue)


def plot_responder_feature_grid(
    df: pd.DataFrame, sorted_effects: pd.DataFrame, output_path: str
) -> None:
    feature_order = sorted_effects.index.tolist()
    n_columns = 4
    n_rows = (len(feature_order) + n_columns - 1) // n_columns
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(n_columns * 3.2, n_rows * 2.7),
        squeeze=False,
    )
    fig.suptitle(
        "Audio features by MADRS responder status (sorted by |Hedges' g|)",
        y=0.995,
        fontsize=12,
    )

    for ax, feature in zip(axes.flat, feature_order):
        plot_data = df[["responder", feature]].dropna().copy()
        plot_data["group"] = plot_data["responder"].map(
            {False: "NR", True: "R"}
        )
        plot_data = plot_data.dropna(subset=["group"])
        sns.boxplot(
            data=plot_data,
            x="group",
            y=feature,
            order=["NR", "R"],
            hue="group",
            hue_order=["NR", "R"],
            palette=RESPONDER_PALETTE,
            boxprops={"alpha": 0.4},
            showfliers=False,
            legend=False,
            ax=ax,
        )
        sns.swarmplot(
            data=plot_data,
            x="group",
            y=feature,
            order=["NR", "R"],
            color="gray",
            size=3,
            ax=ax,
        )
        effect = sorted_effects.loc[feature, "hedges_g"]
        n_non_responder = int((plot_data["group"] == "NR").sum())
        n_responder = int((plot_data["group"] == "R").sum())
        effect_label = f"{effect:+.2f}" if pd.notna(effect) else "n/a"
        permutation_p = sorted_effects.loc[feature, "permutation_p_value"]
        p_label = f"{permutation_p:.3g}" if pd.notna(permutation_p) else "n/a"
        non_responder_mean = plot_data.loc[
            plot_data["group"] == "NR", feature
        ].mean()
        non_responder_std = plot_data.loc[
            plot_data["group"] == "NR", feature
        ].std(ddof=0)
        responder_mean = plot_data.loc[
            plot_data["group"] == "R", feature
        ].mean()
        responder_std = plot_data.loc[
            plot_data["group"] == "R", feature
        ].std(ddof=0)
        ax.set_title(
            f"{feature}\nHedges' g={effect_label}; permutation p={p_label}\n"
            f"NR: {non_responder_mean:.2f} ± {non_responder_std:.2f} (n={n_non_responder})  "
            f"R: {responder_mean:.2f} ± {responder_std:.2f} (n={n_responder})",
            fontsize=5,
        )
        ax.set_xlabel("")
        ax.set_ylabel("")

    for ax in axes.flat[len(feature_order):]:
        ax.set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.2)
    fig.savefig(output_path)
    plt.close(fig)


# get each correlations with MADRS
correlation_results = {}
for feature in list_audio_features:
    valid = df_audio_mean[[feature, "MADRS"]].dropna()
    correlation_results[feature] = pearsonr(valid[feature], valid["MADRS"])

correlations = pd.Series(
    {feature: result[0] for feature, result in correlation_results.items()}
)
p_values = pd.Series(
    {feature: result[1] for feature, result in correlation_results.items()}
)
correlations_sorted = correlations.sort_values(ascending=False)
p_values_sorted = p_values.reindex(correlations_sorted.index)
correlation_stats = pd.DataFrame(
    {"correlation": correlations_sorted, "p_value": p_values_sorted}
)

highest_madrs = df_audio_mean["MADRS"].max()
if pd.isna(highest_madrs) or highest_madrs <= 0:
    raise ValueError("Cannot determine responder status without a positive MADRS score.")
madrs_reduction = (highest_madrs - df_audio_mean["MADRS"]) / highest_madrs
df_audio_mean["responder"] = (
    (madrs_reduction > RESPONSE_THRESHOLD)
    .where(df_audio_mean["MADRS"].notna())
    .astype("boolean")
)

effect_results = {}
for feature in list_audio_features:
    feature_data = df_audio_mean[[feature, "responder"]].dropna()
    responder_values = feature_data.loc[feature_data["responder"], feature]
    non_responder_values = feature_data.loc[~feature_data["responder"], feature]
    effect_results[feature] = {
        "hedges_g": hedges_g(responder_values, non_responder_values),
        "permutation_p_value": responder_permutation_p(
            responder_values, non_responder_values
        ),
        "n_non_responder": len(non_responder_values),
        "n_responder": len(responder_values),
    }

effect_stats = pd.DataFrame.from_dict(effect_results, orient="index")
correlation_stats = correlation_stats.join(effect_stats)
effects_sorted = correlation_stats.sort_values(
    "hedges_g",
    key=lambda values: values.abs(),
    ascending=False,
    na_position="last",
)

if CREATE_RESPONDER_BOXPLOTS:
    plot_responder_feature_grid(
        df_audio_mean,
        effects_sorted,
        "clean/behavior_analysis/figures/audio_features_by_responder.pdf",
    )

#correlations_sorted = correlations.abs().sort_values(ascending=False)
# plot those in a pdf
# top 10 pos and top 10 neg correlations
top_10_pos = correlations_sorted[correlations_sorted > 0].head(15)
top_10_neg = correlations_sorted[correlations_sorted < 0].head(15)

plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
sns.barplot(x=top_10_pos.values, y=top_10_pos.index, palette="Blues_d")
plt.title("Positive")
plt.xlabel("Correlation Coefficient")
plt.subplot(1, 2, 2)
sns.barplot(x=top_10_neg.values, y=top_10_neg.index, palette="Reds_d")
plt.title("Negative")
plt.xlabel("Correlation Coefficient")
plt.suptitle("Top 15 Correlations with MADRS (Audio Features)")
plt.tight_layout()
plt.savefig("clean/behavior_analysis/figures/top_15_correlations_madrs_audio_limited.pdf")
