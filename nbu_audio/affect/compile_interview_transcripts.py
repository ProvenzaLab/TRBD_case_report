import pandas as pd
import os

path_ = "TRBD001_transcript_diarized"
files_ = os.listdir(path_)

PATH_FILES = "/scratch/timonmerk/whisper_nbu/mp3folder_TRBD001_interviews"
list_mp3_files = [f for f in os.listdir(PATH_FILES) if f.endswith(".mp3")]

# read all xlsx files in the folder and concatenate them into a single dataframe
all_features = pd.DataFrame()
for file_ in files_:
    if file_.endswith(".xlsx"):
        df = pd.read_excel(os.path.join(path_, file_))
        df["file"] = file_
        mp3_file_path = os.path.join(PATH_FILES, file_.replace(".xlsx", ".mp3"))
        df["mp3_file"] = mp3_file_path
        all_features = pd.concat([all_features, df], ignore_index=True)

all_features = all_features.query("SPEAKER_ID == 1")
all_features.to_csv("TRBD001_transcript_diarized_all.csv", index=False)
