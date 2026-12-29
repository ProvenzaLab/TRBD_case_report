import pandas as pd
import os

path_ = "TRBD001_NBU_audio_features"
files_ = os.listdir(path_)
df_concat = pd.DataFrame()
for file_ in files_:
    if file_.endswith(".csv"):
        df = pd.read_csv(os.path.join(path_, file_))
        df_concat = pd.concat([df_concat, df], ignore_index=True)
df_concat.to_csv("TRBD001_NBU_audio_features_all.csv", index=False)
