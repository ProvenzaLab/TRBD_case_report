import pandas as pd
import os

path_ = "TRBD001_interview_features"
files_ = os.listdir(path_)
df_dates_and_scores = pd.read_csv("/scratch/timonmerk/whisper_nbu/TRBD001 Timestamps All Videos(Sheet1).csv")
df_dates_and_scores["Video_name"] = df_dates_and_scores["Video"].apply(lambda x: os.path.splitext(os.path.basename(x))[0])

combined_df = pd.DataFrame()
for file_ in files_:
    if file_.endswith(".csv"):
        fname = os.path.splitext(file_)[0][:-len("_features")]
        date = df_dates_and_scores[df_dates_and_scores["Video_name"] == fname]["Date"].values[0]
        programming_session = df_dates_and_scores[df_dates_and_scores["Video_name"] == fname]["Programming Session"].values[0]
        MADRS = df_dates_and_scores[df_dates_and_scores["Video_name"] == fname]["MADRS"].values[0]
        YMRS = df_dates_and_scores[df_dates_and_scores["Video_name"] == fname]["YMRS"].values[0]
        df = pd.read_csv(os.path.join(path_, file_))
        df["file"] = file_
        df["date"] = date
        df["MADRS"] = MADRS
        df["YMRS"] = YMRS
        df["programming_session"] = programming_session
        combined_df = pd.concat([combined_df, df], ignore_index=True)

combined_df.to_csv("TRBD001_interview_features_all.csv", index=False)
