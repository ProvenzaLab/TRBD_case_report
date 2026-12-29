
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

df_concat_speaker = pd.read_csv("df_speaker_all_NBU_visits.csv")
df_concat_speaker["time"] = pd.to_datetime(df_concat_speaker["time"], utc=True)
df_concat_speaker["time"] = df_concat_speaker["time"].dt.tz_convert("America/Chicago")
# select on the {{PRIVATE_VALUE_008}} visit, which is the first visit
# query the date
df_concat_speaker = df_concat_speaker.query(_private_text("visits == '{{PRIVATE_VALUE_008}}'"))


## there is a column word_count in df_concat_clip, plot a histogram of it in averages of 10 min
df_concat_speaker["time_bin"] = df_concat_speaker["time"].dt.floor("1min")
# plot a histogram of word_count by time_bin, with a separate line for each environment
df_concat_group_10min = df_concat_speaker.groupby(["time_bin", "environment"])["word_count"].sum().reset_index()
plt.figure(figsize=(7, 2))
# do not connect dots
sns.lineplot(data=df_concat_group_10min,
             x="time_bin", y="word_count", marker="o", markeredgecolor="none",
             linestyle="", markersize=3) # hue="environment",
plt.xlabel('Time (10 min bins)')
plt.ylabel('Word Count')
plt.title('Word Count per 10 min')
plt.xticks(rotation=45)
# limit x axis to 26.02.19_09.00 to 26.02.20_06.00
plt.xlim(pd.to_datetime(_private_text("{{PRIVATE_VALUE_075}}"), utc=True).tz_convert("America/Chicago"), pd.to_datetime(_private_text("{{PRIVATE_VALUE_076}}"), utc=True).tz_convert("America/Chicago"))
plt.tight_layout()
plt.savefig(_private_text("files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/figures/word_count_by_time_and_environment_line.pdf"))
