
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text
from pathlib import Path
import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt
import os
import numpy as np
from tqdm import tqdm

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 10

date = _private_text("{{PRIVATE_VALUE_009}}") # "{{PRIVATE_VALUE_008}}" # "{{PRIVATE_VALUE_007}}" # "{{PRIVATE_VALUE_006}}" # "{{PRIVATE_VALUE_005}}"#  "{{PRIVATE_VALUE_003}}" #"{{PRIVATE_VALUE_002}}" # , {{PRIVATE_VALUE_007}}, ,

path_base = f"/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{date}"
time_stamps_start = pd.read_csv("timon_audio_start_timestamps.csv")
time_stamps_start["file"] = time_stamps_start["raw_audio_path"].apply(lambda x: os.path.basename(x))
time_stamps_start["lounge_file"] = time_stamps_start["room"]+"_"+time_stamps_start["file"]
time_stamps_start["start_time_utc"] = pd.to_datetime(time_stamps_start["start_time_utc"])

df_ = []
OLD_NAMING = False
for environment in ["sleep", "lounge"]:
    path_ = os.path.join(path_base, environment+"_16k")
    for xx in Path(path_).glob("**/*_meta.csv"):

        df = pd.read_csv(xx)
        df["environment"] = environment
        if xx.stem.startswith("01-"):
            df["time"] = xx.stem.split("/")[-1][3:-len("_pyannoteSegs_meta")]
            OLD_NAMING = False
        else:
            search_name = environment+"_"+os.path.basename(xx)[:-len("_pyannoteSegs_meta.csv")]+".mp3"
            df_match = time_stamps_start[time_stamps_start["lounge_file"] == search_name]
            if len(df_match) > 0:
                if len(df_match["start_time_utc"]) > 1:
                    print(f"Found start time for {search_name}: {df_match['start_time_utc'].iloc[0]}")
                start_time = df_match["start_time_utc"].iloc[0]
            else:
                print(f"No start time found for {search_name}")
            start_time_str = start_time.strftime("%y%m%d_%H%M")
            df["time"] = start_time_str
            OLD_NAMING = True
        df_.append(df)

df_concat = pd.concat(df_)
df_concat_clip = df_concat[df_concat['sid_clip_avg_cosine_dist'] != 999]
# if value in "time" ends with "-01", remove it
df_concat_clip["time"] = df_concat_clip["time"].astype(str).str.replace("-01$", "", regex=True)
df_concat_clip["time"] = pd.to_datetime(df_concat_clip["time"], format="%y%m%d_%H%M")
# add to "time" the column t_start [in s]
if OLD_NAMING is True:
    # set time to utc timezone
    df_concat_clip["time"] = df_concat_clip["time"].dt.tz_localize("UTC")
else:
    # set time from ct to utc timezone
    df_concat_clip["time"] = df_concat_clip["time"].dt.tz_localize("America/Chicago").dt.tz_convert("UTC")
df_concat_clip["time"] = df_concat_clip["time"] + pd.to_timedelta(df_concat_clip["t_start"], unit='s')
df_concat_clip.sort_values(by="time", inplace=True)
df_concat_clip.to_csv(f"files_NBU_TRBD001_{date}/{date}_concat_meta.csv", index=False)

# find the snippets where both environments have a snippet in the same 10 min bin
#df_concat_pivot = df_concat_clip.pivot_table(index="time_bin", columns="environment", values="word_count", aggfunc="sum").reset_index()
#df_concat_pivot = df_concat_pivot.dropna(subset=["sleep", "lounge"])


# sort by sid_clip_avg_cosine_dist
df_concat_clip = df_concat_clip.sort_values(by='sid_clip_avg_cosine_dist')
df_sorted = df_concat_clip[["sid_clip_avg_cosine_dist", "seg_fpath", "fpath"]]
df_sorted["index"] = range(len(df_sorted))



# resave into files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/sorted_snippets put the index in the filename, e.g. 0001_ os.path.basename(fpath)
output_dir = os.path.join(path_base, "sorted_snippets")
os.makedirs(output_dir, exist_ok=True)
for idx, row in tqdm(df_sorted.iterrows(), total=len(df_sorted)):
    fpath = row["seg_fpath"]
    index = row["index"]
    sid_clip_avg_cosine_dist = np.round(row["sid_clip_avg_cosine_dist"], decimals=3)
    if OLD_NAMING is True:
        folder_of_fpath = os.path.dirname(fpath).split("/")[-2][:-4] + "_" + os.path.dirname(fpath).split("/")[-1][:-len("_pyannoteSegs")] + ".wav"
        output_path = os.path.join(output_dir, f"{index:04d}_{sid_clip_avg_cosine_dist}_{folder_of_fpath}")
    else:
        environment_of_fpath = os.path.dirname(fpath).split("/")[-2][:-4]
        folder_ = os.path.dirname(fpath).split("/")[-1][:-len("_pyannoteSegs")]
        name_ = environment_of_fpath + "_" + folder_ + os.path.basename(fpath)
        output_path = os.path.join(output_dir, f"{index:04d}_{sid_clip_avg_cosine_dist}_{name_}")


    if not os.path.exists(output_path):
        os.system(f"cp {fpath} {output_path}")

df_concat_speaker = df_concat_clip.query("sid_clip_avg_cosine_dist < 0.7")



plt.figure(figsize=(10, 6))
sns.histplot(data=df_concat_clip, x="sid_clip_avg_cosine_dist", hue="environment", bins=50, kde=True)
plt.xlabel('sid_clip_avg_cosine_dist')
plt.ylabel('Frequency')
plt.title('Histogram of sid_clip_avg_cosine_dist by Environment')
plt.savefig(_private_text("files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/figures/sid_clip_avg_cosine_dist_histogram.pdf"))


df = pd.read_csv(_private_text('/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/lounge_16k/01-260219_1027_pyannoteSegs_meta.csv'))

# plot a histogram of "sid_clip_avg_cosine_dist"

# and save as example_hist.pdf
# remove all instances of 999
df = df[df['sid_clip_avg_cosine_dist'] != 999]
plt.hist(df['sid_clip_avg_cosine_dist'], bins=50)
plt.xlabel('sid_clip_avg_cosine_dist')
plt.ylabel('Frequency')
plt.title('Histogram of sid_clip_avg_cosine_dist')
plt.savefig('example_hist_2.pdf')
