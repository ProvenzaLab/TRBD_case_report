"""Plot resting-state PSDs by visit date, with visit and stimulation metadata."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[1]))
from publication_private_config import resolve as _private_text

import pickle
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import specparam
from matplotlib import pyplot as plt, colors as mcolors


from matplotlib.font_manager import fontManager
font = {"family": "Arial" if any(f.name == "Arial" for f in fontManager.ttflist) else "DejaVu Sans", "size": 5}
plt.rc("font", **font)
plt.rcParams["axes.unicode_minus"] = False
plt.rc("axes", linewidth=0.5)
plt.rc("xtick", labelsize=5)
plt.rc("ytick", labelsize=5)
plt.rc("xtick.major", size=2.0, width=0.4)
plt.rc("ytick.major", size=2.0, width=0.4)


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUTPUT_DIR = HERE / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PSD_PICKLE = DATA_DIR / "psd_rs.pkl"
FIT_RANGE = [1, 100]
EXCLUDED_VISIT_DATES = {_private_text("{{PRIVATE_VALUE_022}}")}
EXCLUDE_ON_OR_AFTER = pd.Timestamp(_private_text("{{PRIVATE_VALUE_021}}"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--top-color-mode", choices=("time", "random"), default="time",
    help="Color the top two rows by visit time (default) or shuffled Tab20 colors.",
)
args = parser.parse_args()




def interval_label(days: int) -> str:
    if days <= 1:
        return f"day {days}"
    if days <= 30:
        weeks = days / 7
        return f"week {weeks:.1f} ({days} days)"
    months = days / 30.4375
    return f"month {months:.1f} ({days} days)"


def recording_duration(date: str) -> str:
    """Analyzed duration from unpadded multitaper bin spacing, nearest second."""
    durations = []
    for key in ("psds_left", "psds_right"):
        if date in psd_data[key]:
            freqs, _ = psd_data[key][date]
            spacing = np.diff(freqs)
            if spacing[0] <= 0 or not np.allclose(spacing, spacing[0]):
                raise ValueError(f"Invalid PSD frequency spacing for {date}")
            durations.append(1.0 / spacing[0])
    if not np.allclose(durations, durations[0]):
        raise ValueError(f"Left/right durations differ for {date}; use separate columns")
    hours, remainder = divmod(round(durations[0]), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def recording_configuration(date: str, hemisphere: str) -> str:
    """Contact pair of the channel used to compute this visit's PSD."""
    channel = psd_data[f"channel_name_{hemisphere}"][date]
    contacts = channel.removesuffix(f"_{hemisphere.upper()}").split("_")
    numbers = {"ZERO": "0", "ONE": "1", "TWO": "2", "THREE": "3"}
    if len(contacts) != 2 or any(contact not in numbers for contact in contacts):
        raise ValueError(f"Unexpected recording channel: {channel}")
    return "–".join(numbers[contact] for contact in contacts)








if not PSD_PICKLE.exists():
    raise FileNotFoundError(f"Required PSD input was not found: {PSD_PICKLE}")

with PSD_PICKLE.open("rb") as file:
    psd_data = pickle.load(file)

annotations = pd.read_csv(DATA_DIR / "visit_annotations.csv", keep_default_na=False).set_index("date")

all_dates = sorted(
    date for date in set(psd_data["psds_left"]) | set(psd_data["psds_right"])
    if date not in EXCLUDED_VISIT_DATES
    and pd.to_datetime(date, format="%Y_%m_%d") < EXCLUDE_ON_OR_AFTER
)
date_timestamps = {date: pd.to_datetime(date, format="%Y_%m_%d", utc=True) for date in all_dates}
# Stimulation was switched on during the {{PRIVATE_VALUE_024}} visit; use it as day 0.
baseline = date_timestamps.get(_private_text("{{PRIVATE_VALUE_023}}"), min(date_timestamps.values()))
date_days = {date: (timestamp - baseline).days for date, timestamp in date_timestamps.items()}
madrs = psd_data.get("madrs", {})
score_by_date = {date: madrs.get(date, np.nan) for date in all_dates}
unique_scores = np.array(sorted({float(score) for score in score_by_date.values() if pd.notna(score)}))
madrs_norm = mcolors.Normalize(vmin=float(unique_scores.min()), vmax=float(unique_scores.max()))
madrs_cmap = plt.cm.viridis_r
madrs_colors = {
    date: madrs_cmap(madrs_norm(float(score_by_date[date])))
    if pd.notna(score_by_date[date]) else "0.5"
    for date in all_dates
}
base_cmap = plt.get_cmap("jet", len(all_dates))
time_palette = base_cmap(np.arange(len(all_dates)))
if args.top_color_mode == "random":
    tab20_colors = plt.get_cmap("tab20")(np.arange(20))
    random_palette = tab20_colors[np.random.default_rng(42).permutation(20)[:len(all_dates)]]
    top_colors = dict(zip(all_dates, random_palette))
else:
    top_colors = dict(zip(all_dates, time_palette))

if set(all_dates) != set(annotations.index):
    raise ValueError("Visit annotations must match the plotted cohort exactly")

spectra = {"left": {}, "right": {}}
for hemisphere, key in (("left", "psds_left"), ("right", "psds_right")):
    for date, (freqs, power) in psd_data[key].items():
        if date not in all_dates:
            continue
        model = specparam.SpectralModel(verbose=False, peak_width_limits=[3, 5], max_n_peaks=0)
        model.fit(freqs, power, FIT_RANGE)
        fit_freqs = model.data.freqs
        raw_log_power = model.data.power_spectrum
        aperiodic_log_power = model.results.model.get_component("aperiodic", space="log")
        spectra[hemisphere][date] = {
            "freqs": fit_freqs,
            "raw": raw_log_power,
            "aperiodic_removed": raw_log_power - aperiodic_log_power,
        }

fig, axes = plt.subplots(4, 4, figsize=(17.5, 5.2))
column_specs = [
    ("raw", 90, "Raw PSD | 0–90 Hz"),
    ("raw", 40, "Raw PSD | 0–40 Hz"),
    ("aperiodic_removed", 90, "Aperiodic removed | 0–90 Hz"),
    ("aperiodic_removed", 40, "Aperiodic removed | 0–40 Hz"),
]
row_specs = [
    ("left", "time"),
    ("right", "time"),
    ("left", "madrs"),
    ("right", "madrs"),
]
for row, (hemisphere, color_mode) in enumerate(row_specs):
    for column, (component, max_hz, title) in enumerate(column_specs):
        ax = axes[row, column]
        plotted_values = []
        for date, spectrum in spectra[hemisphere].items():
            visible = (spectrum["freqs"] >= 0) & (spectrum["freqs"] <= max_hz)
            values = spectrum[component][visible]
            values = values[np.isfinite(values)]
            if values.size:
                plotted_values.append(values)
            ax.plot(
                spectrum["freqs"], spectrum[component],
                color=top_colors[date] if color_mode == "time" else madrs_colors[date],
                linewidth=0.25 if component == "aperiodic_removed" else 0.45,
                alpha=0.9,
            )
        ax.set_xlim(0, max_hz)
        if row == 0:
            ax.set_title(title, fontsize=5)
        ax.set_xlabel("Frequency (Hz)")
        if plotted_values:
            visible_values = np.concatenate(plotted_values)
            low, high = float(np.min(visible_values)), float(np.max(visible_values))
            margin = max((high - low) * 0.04, 0.02)
            ax.set_ylim(low - margin, high + margin)
        if column == 0:
            mode_label = "visit date" if color_mode == "time" else "MADRS"
            ax.set_ylabel(f"{hemisphere.title()} | {mode_label}\nLog10 power")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

legend_rows = []
for date in all_dates:
    days = date_days[date]
    metadata = annotations.loc[date]
    if recording_duration(date) != metadata["duration"] or float(madrs[date]) != float(metadata["MADRS"]):
        raise ValueError(f"Saved annotations disagree with PSD metadata for {date}")
    score = madrs.get(date, np.nan)
    score_label = f"{score:g}" if pd.notna(score) else "NA"
    legend_rows.append((
        date, f"{interval_label(days)} ({pd.to_datetime(date, format='%Y_%m_%d'):%Y-%m-%d})", score_label,
        metadata["left_stim"], metadata["right_stim"],
        metadata["left_stim"].split("/")[-1], metadata["right_stim"].split("/")[-1],
        metadata["left_sensing"], metadata["right_sensing"],
        recording_configuration(date, "left"), recording_configuration(date, "right"),
        recording_duration(date),
    ))

# Duplicate the same per-visit metadata table for each color-coded pair of rows.
# Only its color marker changes: date colors above, MADRS colors below.
table_headers = [
    "", "Day / week / month", "MADRS", "L stim (amp/pw/contacts)",
    "R stim (amp/pw/contacts)", "L sensing", "R sensing",
    "L recording", "R recording", "Duration\nHH:MM:SS",
]
table_col_widths = [0.025, 0.215, 0.045, 0.19, 0.19, 0.055, 0.055, 0.07, 0.07, 0.085]
for y0, marker_colors in ((0.515, top_colors), (0.04, madrs_colors)):
    legend_ax = fig.add_axes([0.48, y0, 0.515, 0.445 if y0 > 0.5 else 0.43])
    legend_ax.axis("off")
    table = legend_ax.table(
        cellText=[["●", timepoint, score, left_stim, right_stim,
                   left_sensing, right_sensing, left_recording, right_recording, duration]
                  for (_, timepoint, score, left_stim, right_stim,
                       left_stim_contacts, right_stim_contacts, left_sensing, right_sensing,
                       left_recording, right_recording,
                       duration) in legend_rows],
        colLabels=table_headers,
        colWidths=table_col_widths,
        cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(5)
    for col in range(len(table_headers)):
        table[(0, col)].set_text_props(weight="bold", ha="left")
        table[(0, col)].set_height(1 / (len(legend_rows) + 1))
    for row_index, (date, *_values) in enumerate(legend_rows, start=1):
        for col in range(len(table_headers)):
            cell = table[(row_index, col)]
            cell.set_height(1 / (len(legend_rows) + 1))
            cell.set_edgecolor("#cccccc")
            cell.set_linewidth(0.25)
            cell.get_text().set_ha("left")
        table[(row_index, 0)].get_text().set_color(marker_colors[date])

fig.tight_layout(rect=[0, 0, 0.475, 1], h_pad=0.02, w_pad=0.02)
output_name = _private_text("spectra_date_colorcoded_contacts_exclude_{{PRIVATE_VALUE_018}}")
if args.top_color_mode == "random":
    output_name += "_random"
output_path = OUTPUT_DIR / f"{output_name}.pdf"
fig.savefig(output_path, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {output_path}")
