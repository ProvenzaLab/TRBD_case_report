import pandas as pd
import os
import librosa
import opensmile
import pandas as pd
import numpy as np
import torch
from transformers import Wav2Vec2Processor
from wav2vec_model import EmotionModel
from tqdm import tqdm

DEVICE_ = "cuda" if torch.cuda.is_available() else "cpu"
MIN_UTTERANCE_DURATION = 1.0  # seconds
MAX_UTTERANCE_DURATION = 10.0  # seconds

def run_audio_analysis(
    filepath,
    df_diarization: pd.DataFrame,
    out_path: str,
    max_chunk_duration=5.0,
    ADD_W2V2_EMBEDDINGS=False,
    TAKE_MEAN=False
):
    # Load audio
    sig, sr = librosa.load(filepath, sr=None, mono=True)
    # make sure to resample to 16kHz
    if sr != 16000:
        sig = librosa.resample(sig, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Initialize extractors once
    smile_func = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals
    )
    smile_lld = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors
    )
    model_name = 'audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim'
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = EmotionModel.from_pretrained(model_name)
    model.to(DEVICE_)

    def process_func(x, sr, embeddings=False):
        # VAD and embeddings will be only single vectors for the whole utterance
        y = processor(x, sampling_rate=sr)['input_values'][0]
        y = torch.from_numpy(y).to(DEVICE_)
        with torch.no_grad():
            y = model(y)[0 if embeddings else 1]
        return y.detach().cpu().numpy()

    # Extract features chunk-wise
    results = []
    for i, (start, end) in enumerate(zip(df_diarization['start'], df_diarization['end'])):
        #print(f"Processing chunk {i} of {len(speaker_chunks)} from {start} to {end}")
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        chunk_sig = sig[start_sample:end_sample]

        # OpenSMILE LLDs
        lld_df = smile_lld.process_signal(chunk_sig, sampling_rate=sr).reset_index()
        lld_df.rename(columns={"start": "start_time", "end": "end_time"}, inplace=True)
        lld_df["start_time"] = lld_df["start_time"].dt.total_seconds() + start
        lld_df["end_time"] = lld_df["end_time"].dt.total_seconds() + start
        lld_df["center_time"] = (lld_df["start_time"] + lld_df["end_time"]) / 2

        # OpenSMILE functionals
        func = smile_func.process_signal(chunk_sig, sampling_rate=sr)
        func["center_time"] = (start + end) / 2
        func_df = func.reset_index(drop=True)

        # Merge features
        combined = pd.merge_asof(
            lld_df.sort_values("center_time"),
            func_df.sort_values("center_time"),
            on="center_time",
            direction="nearest",
            tolerance=max_chunk_duration / 2
        )

        # Wav2Vec2 features
        chunk_tensor = torch.from_numpy(np.expand_dims(chunk_sig, axis=0))
        vad_preds = process_func(chunk_tensor, sr, embeddings=False)
        vad_embed = process_func(chunk_tensor, sr, embeddings=True)
        combined[['arousal', 'dominance', 'valence']] = pd.Series(vad_preds[0])
        if ADD_W2V2_EMBEDDINGS:
            dim_df = pd.DataFrame([vad_embed[0]], columns=[f"Dim {i}" for i in range(vad_embed.shape[1])])
            dim_df = pd.concat([dim_df] * len(combined), ignore_index=True)
            combined = pd.concat([combined.reset_index(drop=True), dim_df], axis=1)

        combined_m = combined.mean(axis=0).to_frame().T
        # add columns from df_diarization.iloc[i] to combined_m
        for col in df_diarization.columns:
            combined_m[col] = df_diarization.iloc[i][col]
        if TAKE_MEAN:
            results.append(combined_m)
        else:
            results.append(combined)

    all_features = pd.concat(results, axis=0, ignore_index=True)
    all_features = all_features.drop(columns=["center_time"], errors="ignore")

    # Save file
    all_features.to_csv(out_path, index=False)

PATH_all_diarzations = "TRBD001_transcript_diarized_all.csv"
df_dia = pd.read_csv(PATH_all_diarzations, sep=",")

PATH_OUT = "TRBD001_interview_features"

df_dia["duration"] = df_dia["end"] - df_dia["start"]

df_dia_f = df_dia[df_dia["duration"] >= MIN_UTTERANCE_DURATION]
unique_audio_files = df_dia_f["mp3_file"].unique()

for audio_file in tqdm(unique_audio_files, desc="Processing audio files"):
    run_audio_analysis(audio_file,
                       df_dia_f[df_dia_f["mp3_file"] == audio_file],
                       os.path.join(PATH_OUT, f"{os.path.basename(audio_file).replace('.mp3', '')}_features.csv"),
                       max_chunk_duration=MAX_UTTERANCE_DURATION,
                       ADD_W2V2_EMBEDDINGS=False, TAKE_MEAN=True)
