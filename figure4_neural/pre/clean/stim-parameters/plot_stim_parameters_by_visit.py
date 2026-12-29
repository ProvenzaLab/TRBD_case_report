"""Plot per-visit left/right stimulation features and combine them in a PDF."""

from __future__ import annotations

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[4]))
from publication_private_config import resolve as _private_text

import pickle
import argparse
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_visit_stim_parameters as stim  # noqa: E402


FIGURE_DIR = HERE / "figures"
OUTPUT_PDF = HERE / "stim_parameters_by_visit.pdf"
IMPEDANCE_PATH = Path('/scratch/timonmerk/get_data_NBU/perceptparser/clean/impedance_control_analysis/impedance_values_bipolar_TRBD001.csv')
TIMEZONE = ZoneInfo(stim.LOCAL_TZ)
FEATURES = (
    ("stim_amplitude_mA", "Amplitude", "mA"),
    ("pulse_width_us", "Pulse width", "µs"),
    ("frequency_Hz", "Frequency", "Hz"),
    ("impedance_ohm", "Impedance", "Ω"),
    ("teed_uW", "TEED power", "µW"),
)
SIDE_COLORS = {"left": "#2864a5", "right": "#c15a27"}
VISIT_TITLES = {
    "day -1": "Day -1",
    "day 0": "Day 0",
    "week 1": "Week 1",
    "month 6": "Month 6",
    "month 9": "Month 9",
    "year 1": "Year 1",
}


def _as_local(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize(stim.LOCAL_TZ) if timestamp.tzinfo is None else timestamp.tz_convert(stim.LOCAL_TZ)


def _states_for_side(duration_frame: pd.DataFrame, side: str) -> pd.DataFrame:
    states = duration_frame.loc[duration_frame.hemisphere.eq(side)].drop_duplicates("setting_start", keep="first")
    states = states.copy()
    states["setting_start"] = pd.to_datetime(states["setting_start"], format="mixed", utc=True).dt.tz_convert(stim.LOCAL_TZ)
    states["setting_end"] = pd.to_datetime(states["setting_end"], format="mixed", utc=True).dt.tz_convert(stim.LOCAL_TZ)
    return states.sort_values("setting_start").reset_index(drop=True)


def _add_impedance_and_teed(states, impedance):
    """Split setting intervals at impedance updates; use latest prior measurement."""
    rows = []
    for _, setting in states.iterrows():
        updates = impedance.loc[(impedance.time > setting.setting_start) &
                                (impedance.time < setting.setting_end), 'time'].tolist()
        cuts = [setting.setting_start, *updates, setting.setting_end]
        for start, end in zip(cuts[:-1], cuts[1:]):
            prior = impedance.loc[impedance.time <= start]
            if prior.empty:
                raise ValueError(f'No prior impedance at {start}')
            measurement = prior.iloc[-1]
            row = setting.to_dict()
            row.update(setting_start=start, setting_end=end,
                       impedance_ohm=measurement.ResultValue, impedance_date=measurement.time)
            row['teed_uW'] = (row['stim_amplitude_mA']**2 * row['impedance_ohm'] *
                              row['pulse_width_us'] * row['frequency_Hz'] / 1e6)
            rows.append(row)
    return pd.DataFrame(rows)


def _draw_side(axis, states: pd.DataFrame, side: str, start: pd.Timestamp, end: pd.Timestamp, column: str):
    selected = states.loc[(states.setting_end > start) & (states.setting_start < end)].copy()
    if selected.empty:
        return
    starts = []
    ends = []
    values = []
    for row in selected.itertuples(index=False):
        left = max(start, row.setting_start)
        right = min(end, row.setting_end)
        if right <= left:
            continue
        starts.append(left)
        ends.append(right)
        values.append(float(getattr(row, column)) if pd.notna(getattr(row, column)) else float("nan"))
    if not values:
        return

    # These are setting intervals, so draw each setting as a horizontal step
    # and connect real parameter changes vertically.
    color = SIDE_COLORS[side]
    for index, (left, right, value) in enumerate(zip(starts, ends, values)):
        axis.hlines(value, left, right, color=color, linewidth=2.0)
        if index and starts[index] == ends[index - 1] and values[index] != values[index - 1]:
            axis.vlines(starts[index], values[index - 1], value, color=color, linewidth=1.5)


def _figure(title: str, left_states: pd.DataFrame, right_states: pd.DataFrame,
            start: pd.Timestamp, end: pd.Timestamp, sleep_intervals, fixed_impedance=None) -> plt.Figure:
    features = tuple(feature for feature in FEATURES
                     if fixed_impedance is None or feature[0] != 'impedance_ohm')
    nrows = len(features)
    fig = plt.figure(figsize=(14, 2.5 * nrows + 1))
    grid = fig.add_gridspec(nrows, 2)
    axes = [[fig.add_subplot(grid[row, col]) for col in range(2)] for row in range(nrows)]
    fig.suptitle(f"TRBD001 NBU stimulation settings — {title}", fontsize=15, y=0.99)
    for col, side in enumerate(("left", "right")):
        axes[0][col].set_title(side.title(), fontsize=12, weight="bold")
        states = left_states if side == "left" else right_states
        for row, (feature, label, unit) in enumerate(features):
            axis = axes[row][col]
            for sleep_start, sleep_end in sleep_intervals:
                shade_start = max(start, sleep_start)
                shade_end = min(end, sleep_end)
                if shade_end > shade_start:
                    axis.axvspan(shade_start, shade_end, color="#9bb9d3", alpha=0.34, linewidth=0)
            _draw_side(axis, states, side, start, end, feature)
            axis.set_ylabel(f"{label}\n({unit})")
            axis.grid(axis="y", alpha=0.25)
            axis.set_xlim(start, end)
            axis.spines[["top", "right"]].set_visible(False)
            if row == nrows - 1:
                axis.set_xlabel(f"Local time ({stim.LOCAL_TZ})")
                axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8, tz=TIMEZONE))
                axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M", tz=TIMEZONE))
                axis.tick_params(axis="x", labelrotation=0)
            else:
                axis.tick_params(axis='x', labelbottom=False)

    fig.legend(
        handles=[Patch(facecolor="#9bb9d3", alpha=0.5, label="Sleep / nighttime")],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        frameon=False,
    )
    impedance_note = (f'Impedance: assumed constant {fixed_impedance:g} Ω in both hemispheres.\n' if fixed_impedance is not None else
                      'Impedance: latest prior mean bipolar 0–2a/b/c per hemisphere (held until next measurement).\n')
    fig.text(.5, .012, impedance_note +
             'TEED power proxy = I² × R × pulse width × frequency / 10⁶.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0.03, 0.05, 0.99, 0.93), h_pad=1.4)
    return fig


def _stacked_figure(figure_specs, fixed_impedance=None):
    """Four parameter columns with both hemispheres overlaid per visit."""
    plt.rcParams.update({"font.size": 5, "axes.titlesize": 5,
                         "axes.labelsize": 5, "xtick.labelsize": 5,
                         "ytick.labelsize": 5, "legend.fontsize": 5,
                         "figure.titlesize": 5, "pdf.fonttype": 42})
    # Both initial specs use the same complete state frames: join their windows.
    first, second = figure_specs[:2]
    specs = [("Day −1 / Day 0", first[1], first[2], first[3], second[4], first[5]),
             *figure_specs[2:]]
    def contact_label(cathode, anode):
        return f"{stim._compact_contact(cathode)}− / {stim._compact_contact(anode)}+"

    contact_labels = sorted({contact_label(c, a)
                             for spec in specs for states in spec[1:3]
                             for c, a in zip(states.cathode, states.anode)})
    contact_codes = {label: index for index, label in enumerate(contact_labels)}
    features = (*FEATURES[:2], ("teed_mW", "TEED power", "mW"),
                ("contact_code", "Contacts (cathode− / anode+)", ""))
    fig, axes = plt.subplots(len(specs), 4, figsize=(7.2, 4.8), squeeze=False)
    column_limits = {feature: [] for feature, _, _ in features}
    # Display assumption requested by the user: carry the first recorded ON
    # settings backward to the first logged therapy ON event.
    gap_end = _as_local(_private_text("{{PRIVATE_VALUE_034}}"))
    first_logged_on = _as_local(_private_text("{{PRIVATE_VALUE_046}}"))
    for row, (key, left, right, start, end, sleeps) in enumerate(specs):
        left, right = left.copy(), right.copy()
        if row == 0:
            shifted = []
            for states in (left, right):
                before_on = states.loc[states.setting_start < first_logged_on].copy()
                before_on["setting_end"] = before_on.setting_end.clip(upper=first_logged_on)
                before_on["stim_amplitude_mA"] = 0.0
                before_on["teed_uW"] = 0.0
                for feature in ("pulse_width_us", "frequency_Hz"):
                    before_on[feature] = float("nan")
                after_on = states.loc[states.setting_end > gap_end].copy()
                after_on.loc[after_on.setting_start.eq(gap_end), "setting_start"] = first_logged_on
                shifted.append(pd.concat([before_on, after_on], ignore_index=True))
            left, right = shifted
        for states in (left, right):
            states["teed_mW"] = states["teed_uW"] / 1000
            states["contact_code"] = [contact_codes[contact_label(c, a)]
                                      for c, a in zip(states.cathode, states.anode)]
            if row == 0:
                states.loc[states.setting_start < first_logged_on, "contact_code"] = float("nan")
            for feature, _, _ in features:
                visible = states.loc[(states.setting_end > start) & (states.setting_start < end), feature]
                column_limits[feature].extend(visible.dropna().tolist())
        for col, (feature, label, unit) in enumerate(features):
            axis = axes[row, col]
            for sleep_start, sleep_end in sleeps:
                shade_start, shade_end = max(start, sleep_start), min(end, sleep_end)
                if shade_end > shade_start:
                    axis.axvspan(shade_start, shade_end, color="#9bb9d3", alpha=.34, linewidth=0)
            for side, states in (("left", left), ("right", right)):
                before = len(axis.collections)
                _draw_side(axis, states, side, start, end, feature)
                for collection in axis.collections[before:]:
                    collection.set_linewidth(.75)
                    # Dashes keep identical left/right settings visible.
                    if side == "right":
                        collection.set_linestyle((0, (3, 2)))
            if row == 0:
                axis.axvline(first_logged_on, color="#555555", linestyle="--", linewidth=.6)
                axis.annotate("Stim ON", xy=(first_logged_on, .96),
                              xycoords=("data", "axes fraction"), xytext=(2, 0),
                              textcoords="offset points", ha="left", va="top",
                              fontsize=5, color="#555555")
            axis.set_xlim(start, end)
            axis.set_ylabel({
                "stim_amplitude_mA": "[mA]",
                "pulse_width_us": "[µs]",
                "frequency_Hz": "Frequency [Hz]",
                "teed_mW": "[mW]",
                "contact_code": "",
            }[feature], labelpad=1)
            axis.grid(axis="y", alpha=.25, linewidth=.35)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(width=.4, length=2, pad=1)
            hour_step = max(1, int((end - start).total_seconds() / 3600 / 2.5))
            ticks = pd.date_range(start.ceil("h"), end.floor("h"), freq=f"{hour_step}h")
            axis.set_xticks(ticks)
            tick_labels = axis.get_xticklabels()
            for tick_label in tick_labels:
                tick_label.set_ha("center")
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TIMEZONE))
            if row == 0:
                axis.set_title(label, pad=4)
        axes[row, 0].annotate(
            VISIT_TITLES.get(key, key), xy=(-.29, .5), xycoords="axes fraction",
            rotation=90, ha="center", va="center", fontsize=5, fontweight="bold",
        )
    for col, (feature, _, _) in enumerate(features):
        values = column_limits[feature]
        low, high = min(values), max(values)
        padding = (high - low) * .06 if high > low else max(abs(low) * .05, .05)
        for axis in axes[:, col]:
            if feature == "pulse_width_us":
                axis.set_ylim(80, 130)
            elif feature == "stim_amplitude_mA":
                axis.set_ylim(3, 5)
                axis.set_yticks([3, 3.5, 4, 4.5, 5])
                if axis is axes[0, col]:
                    axis.set_ylim(0, 5)
                    axis.set_yticks(range(6))
            else:
                axis.set_ylim(low - padding, high + padding)
            if feature == "contact_code":
                axis.set_yticks(range(len(contact_labels)), contact_labels)
                axis.set_ylim(-.4, len(contact_labels) - .6)
                axis.tick_params(axis="y", labelsize=5)
    fig.suptitle("NBU stimulation settings", y=.99)
    fig.supxlabel("Time of day", fontsize=5, y=.008)
    handles = [Line2D([], [], color=SIDE_COLORS["left"], lw=.75, label="Left"),
               Line2D([], [], color=SIDE_COLORS["right"], lw=.75, ls="--", label="Right"),
               Patch(facecolor="#9bb9d3", alpha=.5, label="Sleep / nighttime"),
               Line2D([], [], color="#555555", lw=.6, ls="--", label="First stimulation ON timepoint")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .968),
               frameon=False, ncol=4)
    fig.subplots_adjust(left=.075, right=.98, top=.89, bottom=.075, hspace=.48, wspace=.25)
    # Compact numeric columns; reserve a wider label gutter for contacts.
    for col, (x, width) in enumerate(((.075, .17), (.295, .17), (.515, .17), (.81, .17))):
        for axis in axes[:, col]:
            position = axis.get_position()
            axis.set_position([x, position.y0, width, position.height])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed-impedance-ohm', type=float)
    parser.add_argument('--stacked-parameters', action='store_true',
                        help='One page with four parameter columns and colored hemispheres per visit.')
    args = parser.parse_args()
    if args.fixed_impedance_ohm is not None and args.fixed_impedance_ohm <= 0:
        parser.error('Impedance must be positive')
    figure_dir = FIGURE_DIR if args.fixed_impedance_ohm is None else HERE / f'figures_fixed_{args.fixed_impedance_ohm:g}ohm'
    output_pdf = OUTPUT_PDF if args.fixed_impedance_ohm is None else HERE / f'stim_parameters_by_visit_fixed_{args.fixed_impedance_ohm:g}ohm.pdf'
    figure_dir.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    if args.fixed_impedance_ohm is not None:
        impedance = pd.DataFrame({'SessionDate': [_private_text('{{PRIVATE_VALUE_040}}')] * 2,
                                  'Hemisphere': ['Left', 'Right'], 'ResultValue': [args.fixed_impedance_ohm] * 2})
    else:
        impedance = pd.read_csv(IMPEDANCE_PATH).drop_duplicates()
    impedance['time'] = pd.to_datetime(impedance.SessionDate, utc=True).dt.tz_convert(stim.LOCAL_TZ)
    impedance['hemisphere'] = impedance.Hemisphere.str.lower()
    impedance = impedance.groupby(['hemisphere', 'time'], as_index=False).ResultValue.mean()
    duration_frames = {}
    for folder, _ in stim.VISITS:
        duration_frames[folder] = pd.read_csv(HERE / f"{folder}_stim_setting_durations.csv")

    with stim.OURA_PATH.open("rb") as file:
        oura = pickle.load(file)
    with (stim.PROJECT_ROOT / "trbd001_nbu_sleep_onset.pkl").open("rb") as file:
        onset_data = pickle.load(file)

    figure_specs = []
    for folder, visit_label in stim.VISITS:
        duration_frame = duration_frames[folder]
        left_states = _states_for_side(duration_frame, "left")
        right_states = _states_for_side(duration_frame, "right")
        left_states = _add_impedance_and_teed(left_states, impedance[impedance.hemisphere.eq('left')].sort_values('time'))
        right_states = _add_impedance_and_teed(right_states, impedance[impedance.hemisphere.eq('right')].sort_values('time'))
        start_date, end_date = (pd.Timestamp(value) for value in folder.split("_"))
        sleep_intervals = stim._sleep_intervals(oura, start_date, end_date, onset_data)

        if folder == stim.VISITS[0][0]:
            change_frame = pd.read_csv(HERE / f"{folder}_stim_parameter_changes.csv")
            left_amp = pd.to_numeric(change_frame.left_stim_amplitude_mA, errors="coerce")
            right_amp = pd.to_numeric(change_frame.right_stim_amplitude_mA, errors="coerce")
            onset = _as_local(change_frame.loc[(left_amp > 0) | (right_amp > 0), "timestamp"].min())
            visit_start = min(left_states.setting_start.min(), right_states.setting_start.min())
            visit_end = max(left_states.setting_end.max(), right_states.setting_end.max())
            figure_specs.extend([
                ("day -1", left_states, right_states, visit_start, onset, sleep_intervals),
                ("day 0", left_states, right_states, onset, visit_end, sleep_intervals),
            ])
        else:
            visit_start = min(left_states.setting_start.min(), right_states.setting_start.min())
            visit_end = max(left_states.setting_end.max(), right_states.setting_end.max())
            figure_specs.append((visit_label, left_states, right_states, visit_start, visit_end, sleep_intervals))

    if args.stacked_parameters:
        output_pdf = output_pdf.with_stem(output_pdf.stem + "_stacked_parameters_font5")
        fig = _stacked_figure(figure_specs, args.fixed_impedance_ohm)
        fig.savefig(output_pdf)
        fig.savefig(output_pdf.with_suffix(".png"), dpi=180)
        plt.close(fig)
        print(f"Wrote stacked PDF: {output_pdf}")
        return

    with PdfPages(output_pdf) as pdf:
        for key, left_states, right_states, start, end, sleep_intervals in figure_specs:
            title = VISIT_TITLES.get(key, key.title())
            fig = _figure(title, left_states, right_states, start, end, sleep_intervals, args.fixed_impedance_ohm)
            filename = title.lower().replace(" ", "_").replace("-", "minus")
            png_path = figure_dir / f"stim_parameters_{filename}.png"
            fig.savefig(png_path, dpi=180, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            print(f"Wrote {png_path}")
    print(f"Wrote combined PDF: {output_pdf}")


if __name__ == "__main__":
    main()
