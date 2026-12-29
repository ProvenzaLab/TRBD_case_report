
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[1]))
from publication_private_config import resolve as _private_text
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import specparam
from matplotlib import pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

# set font arial 5
from matplotlib.font_manager import fontManager
font = {"family": "Arial" if any(f.name == "Arial" for f in fontManager.ttflist) else "DejaVu Sans", "size": 5}
plt.rc("font", **font)
plt.rcParams["axes.unicode_minus"] = False
plt.rc("axes", linewidth=0.5)
plt.rc("xtick", labelsize=5)
plt.rc("ytick", labelsize=5)
plt.rc("xtick.major", size=2.0, width=0.4)
plt.rc("ytick.major", size=2.0, width=0.4)

OUTPUT_DIR = Path(__file__).resolve().parent / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXCLUDED_VISIT_DATES = {_private_text("{{PRIVATE_VALUE_022}}")}
EXCLUDE_ON_OR_AFTER = pd.Timestamp(_private_text("{{PRIVATE_VALUE_021}}"))
OUTPUT_SUFFIX = _private_text("_exclude_{{PRIVATE_VALUE_018}}")

FIT_RANGE = [1, 100]
RESPONSE_THRESHOLD = 0.5
RANDOM_STATE = 42
USE_BH_CORRECTION = True
SWARM_SIZE = 3.0
BOX_ALPHA = 0.4
MEAN_PROPS = dict(marker="^", markerfacecolor="green", markeredgecolor="black", markersize=5)
RESPONDER_PALETTE = {False: "#785286", True: "#DAE319"}
band_metric_suffix = "band_power_sum"
band_metric_label = "Band power sum"

gamma_bands = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "low_beta": (13, 20),
    "high_beta": (20, 30),
    "low_gamma": (30, 60),
    #"high_gamma": (60, 90),
}


def find_psd_pickle() -> Path:
    path = Path(__file__).resolve().parent / "data" / "psd_rs.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Required PSD input was not found: {path}")
    return path


def band_sums(freqs: np.ndarray, spectrum: np.ndarray, band_definitions: dict) -> dict:
    values = {}
    for band_name, (f_low, f_high) in band_definitions.items():
        mask = (freqs >= f_low) & (freqs <= f_high)
        band_spectrum = spectrum[mask]
        values[band_name] = (
            float(np.nansum(np.clip(band_spectrum, 0, None))) if np.any(np.isfinite(band_spectrum)) else np.nan
        )
    return values


def despine(*axes) -> None:
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def permutation_p(group1: np.ndarray, group2: np.ndarray) -> float:
    if len(group1) == 0 or len(group2) == 0:
        return np.nan
    result = stats.permutation_test(
        (group1, group2),
        statistic=lambda x, y: np.mean(x) - np.mean(y),
        vectorized=False,
        n_resamples=10000,
        alternative="two-sided",
        random_state=RANDOM_STATE,
    )
    return float(result.pvalue)


def add_significance_bar(ax, x1: float, x2: float, y: float, height: float, p_value: float) -> None:
    label = "*" if p_value < 0.05 else "n.s."
    ax.plot([x1, x1, x2, x2], [y, y + height, y + height, y], linewidth=0.6, color="black")
    ax.text((x1 + x2) / 2, y + height, label, ha="center", va="bottom", fontsize=6)


def plot_responder_box_swarm(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    title_prefix: str,
    *,
    p_value: float | None = None,
    p_label: str = "p",
) -> None:
    sns.boxplot(
        data=df,
        x="responder",
        y=value_col,
        order=[False, True],
        hue="responder",
        hue_order=[False, True],
        palette=RESPONDER_PALETTE,
        boxprops=dict(alpha=BOX_ALPHA),
        showmeans=False,
        showfliers=False,
        legend=False,
        ax=ax,
    )
    sns.swarmplot(
        data=df,
        x="responder",
        y=value_col,
        order=[False, True],
        color="gray",
        size=SWARM_SIZE,
        ax=ax,
    )

    group_no = df.loc[~df["responder"], value_col].to_numpy()
    group_yes = df.loc[df["responder"], value_col].to_numpy()
    if p_value is None:
        p_value = permutation_p(group_no, group_yes)
    mean_no, std_no = np.nanmean(group_no), np.nanstd(group_no)
    mean_yes, std_yes = np.nanmean(group_yes), np.nanstd(group_yes)

    # draw mean markers last so they sit in front of the swarm points
    ax.scatter(
        [0, 1],
        [mean_no, mean_yes],
        marker="^",
        color="green",
        edgecolors="none",
        s=MEAN_PROPS["markersize"] ** 2,
        zorder=10,
    )

    data_max = np.nanmax(np.concatenate([group_no, group_yes]))
    data_min = np.nanmin(np.concatenate([group_no, group_yes]))
    margin = 0.08 * (data_max - data_min + 1e-9)
    add_significance_bar(ax, 0, 1, data_max + margin, margin * 0.5, p_value)

    ax.set_title(
        f"{title_prefix}\n{p_label}={p_value:.3f}\nNR: {mean_no:.2f}\u00b1{std_no:.2f}  R: {mean_yes:.2f}\u00b1{std_yes:.2f}",
        fontsize=4,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["NR", "R"])
    ax.set_xlabel("")


psd_pickle = find_psd_pickle()
with open(psd_pickle, "rb") as f:
    psd_rs = pickle.load(f)

psds_left = {
    date: value for date, value in psd_rs["psds_left"].items()
    if date not in EXCLUDED_VISIT_DATES
    and pd.to_datetime(date, format="%Y_%m_%d") < EXCLUDE_ON_OR_AFTER
}
psds_right = {
    date: value for date, value in psd_rs["psds_right"].items()
    if date not in EXCLUDED_VISIT_DATES
    and pd.to_datetime(date, format="%Y_%m_%d") < EXCLUDE_ON_OR_AFTER
}
madrs = psd_rs["madrs"]

feature_rows = []
overlay_rows = {"right": [], "left": []}

for hemisphere, psd_dict in [("right", psds_right), ("left", psds_left)]:
    for date in sorted(psd_dict.keys()):
        freqs, psd = psd_dict[date]

        fm = specparam.SpectralModel(
            verbose=False, peak_width_limits=[3, 5], max_n_peaks=0
        )
        fm.fit(freqs, psd, FIT_RANGE)

        fit_freqs = fm.data.freqs
        original_log_power = fm.data.power_spectrum
        aperiodic_log_power = fm.results.model.get_component("aperiodic", space="log")
        aperiodic_linear_power = fm.results.model.get_component("aperiodic", space="linear")

        raw_linear_power = np.interp(fit_freqs, freqs, psd)
        ap_corrected_linear_power = raw_linear_power - aperiodic_linear_power

        overlay_rows[hemisphere].append(
            {
                "freqs": fit_freqs,
                "raw_log_power": original_log_power,
                "flattened_log_power": original_log_power - aperiodic_log_power,
                "madrs": madrs.get(date, np.nan),
            }
        )

        band_metric_values = band_sums(fit_freqs, ap_corrected_linear_power, gamma_bands)

        feature_row = {
            "date": date,
            "hemisphere": hemisphere,
            "madrs": madrs.get(date, np.nan),
            "aperiodic_offset": float(fm.results.get_params("aperiodic", "offset")),
            "aperiodic_exponent": float(fm.results.get_params("aperiodic", "exponent")),
        }
        for band_name, value in band_metric_values.items():
            feature_row[f"{band_name}_{band_metric_suffix}"] = value
        feature_rows.append(feature_row)

df_features = pd.DataFrame(feature_rows)
df_features = df_features.sort_values(["date", "hemisphere"]).reset_index(drop=True)

# responder = >50% reduction from the highest (baseline) MADRS observed across the whole series
highest_madrs = df_features["madrs"].max()
madrs_reduction = (highest_madrs - df_features["madrs"]) / highest_madrs
df_features["responder"] = madrs_reduction > RESPONSE_THRESHOLD

df_features.to_csv(OUTPUT_DIR / f"paper_figure_2_ephys_features{OUTPUT_SUFFIX}.csv", index=False)

# shared MADRS color scale across all overlay subplots in both figures
all_madrs = [row["madrs"] for rows in overlay_rows.values() for row in rows]
madrs_norm = plt.Normalize(np.nanmin(all_madrs), np.nanmax(all_madrs))
madrs_cmap = plt.cm.viridis_r


def plot_overlay(ax, hemisphere: str, power_key: str, title: str, xlim: list) -> None:
    for row in overlay_rows[hemisphere]:
        ax.plot(
            row["freqs"],
            row[power_key],
            color=madrs_cmap(madrs_norm(row["madrs"])),
            linewidth=0.7,
            alpha=0.8,
        )
    ax.set_xlim(xlim)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Log10 Power")
    ax.set_title(title)


def add_madrs_colorbar(fig, cax) -> None:
    mappable = plt.cm.ScalarMappable(cmap=madrs_cmap, norm=madrs_norm)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("MADRS")


# ---------------------------------------------------------------------------
# Figure 1: paper_figure_2_ephys.pdf
# ---------------------------------------------------------------------------
# narrow colorbar column (index 4) sits right before the two boxplot columns
fig1, axes1 = plt.subplots(
    1, 7, figsize=(9.5, 2.6), gridspec_kw={"width_ratios": [1.4, 1.4, 1.4, 1.4, 0.06, 1, 1]}
)

plot_overlay(axes1[0], "left", "raw_log_power", "Left | Raw PSD", [0, 40])
plot_overlay(axes1[1], "right", "raw_log_power", "Right | Raw PSD", [0, 40])
plot_overlay(axes1[2], "left", "flattened_log_power", "Left | Aperiodic-removed", [0, 40])
plot_overlay(axes1[3], "right", "flattened_log_power", "Right | Aperiodic-removed", [0, 40])
add_madrs_colorbar(fig1, axes1[4])

plot_responder_box_swarm(
    axes1[5],
    df_features.query("hemisphere == 'right'"),
    f"low_beta_{band_metric_suffix}",
    f"Low Beta (R) | {band_metric_label}",
)
plot_responder_box_swarm(
    axes1[6], df_features.query("hemisphere == 'right'"), "aperiodic_offset", "Offset (R)"
)

despine(*axes1[[0, 1, 2, 3, 5, 6]])
fig1.tight_layout()
fig1.savefig(OUTPUT_DIR / f"paper_figure_2_ephys{OUTPUT_SUFFIX}.pdf")
plt.close(fig1)

# ---------------------------------------------------------------------------
# Supplementary figure 1: boxplot + swarmplot across frequency bands, by responder
# ---------------------------------------------------------------------------
band_names = list(gamma_bands.keys())
long_rows = []
for _, row in df_features.iterrows():
    for band_name in band_names:
        long_rows.append(
            {
                "date": row["date"],
                "hemisphere": row["hemisphere"],
                "responder": row["responder"],
                "madrs": row["madrs"],
                "band": band_name,
                "value": row[f"{band_name}_{band_metric_suffix}"],
            }
        )
    for extra_col in ["aperiodic_exponent", "aperiodic_offset"]:
        long_rows.append(
            {
                "date": row["date"],
                "hemisphere": row["hemisphere"],
                "responder": row["responder"],
                "madrs": row["madrs"],
                "band": extra_col.replace("aperiodic_", ""),
                "value": row[extra_col],
            }
        )
df_bands_long = pd.DataFrame(long_rows)
df_bands_long.to_csv(OUTPUT_DIR / f"supplementary_figure2_ephys_1_values{OUTPUT_SUFFIX}.csv", index=False)

column_names = band_names + ["exponent", "offset"]
supplementary_comparisons = len(column_names)
fig2, axes2 = plt.subplots(2, len(column_names), figsize=(12, 4.6))
for row_idx, hemisphere in enumerate(["left", "right"]):
    df_hemi = df_bands_long.query("hemisphere == @hemisphere")
    feature_data = [
        (col_name, df_hemi.query("band == @col_name"))
        for col_name in column_names
    ]
    raw_p_values = np.array(
        [
            permutation_p(
                df_col.loc[~df_col["responder"], "value"].to_numpy(),
                df_col.loc[df_col["responder"], "value"].to_numpy(),
            )
            for _, df_col in feature_data
        ],
        dtype=float,
    )
    adjusted_p_values = raw_p_values.copy()
    if USE_BH_CORRECTION:
        valid_p_values = np.isfinite(raw_p_values)
        if np.any(valid_p_values):
            adjusted_p_values[valid_p_values] = multipletests(
                raw_p_values[valid_p_values],
                alpha=0.05,
                method="fdr_bh",
            )[1]

    for col_idx, col_name in enumerate(column_names):
        _, df_col = feature_data[col_idx]
        plot_responder_box_swarm(
            axes2[row_idx, col_idx],
            df_col,
            "value",
            f"{hemisphere.title()} | {col_name.replace('_', ' ').title()}",
            p_value=adjusted_p_values[col_idx],
            p_label="p_BH" if USE_BH_CORRECTION else "p",
        )

despine(*axes2.ravel())
if USE_BH_CORRECTION:
    fig2.suptitle(
        f"Benjamini-Hochberg FDR correction across {supplementary_comparisons} features per hemisphere",
        fontsize=6,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
else:
    fig2.tight_layout()
supplementary_figure_path = OUTPUT_DIR / f"supplementary_figure2_ephys_1{OUTPUT_SUFFIX}.pdf"
if USE_BH_CORRECTION:
    supplementary_figure_path = supplementary_figure_path.with_name(
        f"{supplementary_figure_path.stem}_bh{supplementary_figure_path.suffix}"
    )
fig2.savefig(supplementary_figure_path)
plt.close(fig2)

print(f"Saved ephys figures and source tables to {OUTPUT_DIR}")
