
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

# reads directories starting with files_
dirs = [d for d in os.listdir() if d.startswith("files_") and os.path.isdir(d)]
# for each directory, read the csv file ending with _concat_meta.csv
dfs = []
for d in dirs:
    csv_files = [f for f in os.listdir(d) if f.endswith("_concat_meta.csv")]
    df = pd.read_csv(os.path.join(d, csv_files[0]))
    if d == _private_text('files_NBU_TRBD001_{{PRIVATE_VALUE_003}}'):
        # split the dataframe before {{PRIVATE_VALUE_035}} and after
        df_before = df[df["time"] < _private_text("{{PRIVATE_VALUE_035}}")]
        df_after = df[df["time"] >= _private_text("{{PRIVATE_VALUE_035}}")]
        df_before["visits"] = _private_text("{{PRIVATE_VALUE_003}}")
        df_after["visits"] = _private_text("{{PRIVATE_VALUE_004}}")
        df = pd.concat([df_before, df_after])
        dfs.append(df)
    else:
        df["visits"] = d.split("_")[-1]
        dfs.append(df)
df = pd.concat(dfs)
# make visits a date column, it has type "{{PRIVATE_VALUE_002}}"
df["visits"] = pd.to_datetime(df["visits"], format="%Y-%m-%d")
df["days_since_first_visit"] = (df["visits"] - df["visits"].min()).dt.days


df["time"] = pd.to_datetime(df["time"], format="mixed")
# "time" is in utc, make it to ct time
df["time"] = df["time"].dt.tz_convert("America/Chicago")
df_speaker = df.query("sid_clip_avg_cosine_dist < 0.7")

# word_count
# duration_s
# compute average word_duration
df_speaker["word_duration"] = df_speaker["duration_s"] / df_speaker["word_count"]
# remove entries with word_count = 0
df_speaker = df_speaker[df_speaker["word_count"] > 0]
df_speaker.to_csv("df_speaker_all_NBU_visits.csv", index=False)

x_tick_order = sorted(df_speaker["visits"].dropna().unique())
# make a kdeplot of left subplot word_duration, hue is the visit, right wubplot is the word_count, hue is the visit
plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
# sns.kdeplot(
#     data=df_speaker,
#     x="word_duration",
#     hue="days_since_first_visit",
#     common_norm=False,
#     bw_adjust=0.5,
#     palette="viridis",
# )
sns.boxplot(
    data=df_speaker,
    x="visits",
    y="word_duration",
    palette="viridis",
    showfliers=False,
    order=x_tick_order,
    showmeans=True
)
plt.xticks(rotation=90)

# limit to xlim 0 to 2
plt.xlabel("word_duration (s)")
plt.title("Normalized Density per visits")
plt.subplot(1, 2, 2)
# sns.kdeplot(
#     data=df_speaker,
#     x="word_count",
#     hue="days_since_first_visit",
#     common_norm=False,
#     bw_adjust=0.5,
#     palette="viridis",
# )
sns.boxplot(
    data=df_speaker,
    x="visits",
    y="word_count",
    palette="viridis",
    showfliers=False,
    order=x_tick_order,
    showmeans=True,
)
plt.xlabel("word_count")
plt.xticks(rotation=90)
plt.title("Normalized Density per visits")
plt.suptitle("Distribution of word_duration and word_count for each visit\n<0.7 speaker ID = patient")
plt.tight_layout()
plt.savefig("word_duration_word_count_histogram_by_visit_boxplot.pdf")


# make a polarplot of distribution of number of snippets per 10 min bin, for each visit, with a different color for each visit, overlayed on top of each other
df_speaker["time_bin"] = df_speaker["time"].dt.floor("10min")

df_speaker_group_10min = df_speaker.groupby(["time_bin", "days_since_first_visit"]).agg(
    word_count=("word_count", "sum"),
    snippet_count=("word_count", "count"),
    visits=("visits", "first"),
).reset_index()
# Minutes since midnight
df_speaker_group_10min["time_of_day"] = (
    df_speaker_group_10min["time_bin"].dt.hour * 60
    + df_speaker_group_10min["time_bin"].dt.minute
)

plt.figure(figsize=(10, 6))

sns.kdeplot(
    data=df_speaker_group_10min,
    x="time_of_day",
    hue="visits",
    bw_adjust=.2,
    weights="word_count",      # optional: weight by number of words
    common_norm=False,
    fill=False,
    palette="viridis",
)

# put in the legend the number of snippets per visit, e.g. "visit 1 (n=123)"
visit_counts = df_speaker.groupby("days_since_first_visit").size()
visit_date = df_speaker.groupby("days_since_first_visit")["visits"].first().dt.strftime("%Y-%m-%d")
labels = [f"visit {i+1} date: {visit_date.iloc[i]} (n={count})" for i, count in enumerate(visit_counts)]
plt.legend(title="Visits", labels=labels)

# Tick every 2 hours
ticks = np.arange(0, 24 * 60 + 1, 120)
labels = [f"{t//60:02d}:00" for t in ticks]

plt.xticks(ticks, labels)
plt.xlim(0, 24 * 60)

plt.xlabel("Time of day")
plt.ylabel("Density")
plt.title("Distribution across the day")
plt.tight_layout()
plt.savefig("distribution_of_number_of_snippets_per_10_min_bin_by_visit_bw_adjusted.pdf")





# make a histogram of "sid_clip_avg_cosine_dist" for each visit, with a different color for each visit
plt.figure(figsize=(10, 6))
# sns.histplot(data=df, x="sid_clip_avg_cosine_dist", hue="days_since_first_visit", bins=50,
#              kde=True, stat="density", color="none", palette="viridis", common_norm=False, element=None)
visit_order = sorted(df["visits"].dropna().unique())
visit_days = df.groupby("visits")["days_since_first_visit"].first().reindex(visit_order)
visit_colors = sns.color_palette("viridis", n_colors=len(visit_order))

plt.subplot(1, 2, 1)
sns.kdeplot(
    data=df,
    x="sid_clip_avg_cosine_dist",
    hue="visits",
    hue_order=visit_order,
    palette=visit_colors,
    legend=False,
    common_norm=False,
)
# add a vertical line at x=0.7
plt.axvline(x=0.7, color="red", linestyle="--", label="Threshold 0.7")
handles = [
    Line2D([0], [0], color=color, lw=2, label=f"visit {idx + 1} ({pd.to_datetime(visit):%Y-%m-%d}, days_since_first_visit={visit_days.loc[visit]})")
    for idx, (visit, color) in enumerate(zip(visit_order, visit_colors))
]
handles.append(Line2D([0], [0], color="red", lw=2, linestyle="--", label="Threshold 0.7"))
plt.legend(handles=handles, title="Visits")
plt.xlabel("sid_clip_avg_cosine_dist")
plt.title("Normalized Density per visits")
plt.ylabel("Density")
plt.subplot(1, 2, 2)
# don't normalize in the second plot, just show the counts
sns.kdeplot(
    data=df,
    x="sid_clip_avg_cosine_dist",
    hue="visits",
    hue_order=visit_order,
    palette=visit_colors,
    legend=False,
    common_norm=True,
    fill=False,
)
plt.axvline(x=0.7, color="red", linestyle="--", label="Threshold 0.7")
handles = [
    Line2D([0], [0], color=color, lw=2, label=f"visit {idx + 1} ({pd.to_datetime(visit):%Y-%m-%d}, days_since_first_visit={visit_days.loc[visit]})")
    for idx, (visit, color) in enumerate(zip(visit_order, visit_colors))
]
handles.append(Line2D([0], [0], color="red", lw=2, linestyle="--", label="Threshold 0.7"))
plt.legend(handles=handles, title="Visits")
plt.title("Normmalized across all visits")
plt.suptitle("Histogram of sid_clip_avg_cosine_dist for each visit\n<0.7 speaker ID = patient")
plt.savefig("sid_clip_avg_cosine_dist_histogram_by_date.pdf")
