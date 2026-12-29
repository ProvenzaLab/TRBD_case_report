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
    #for i, (start, end) in enumerate(zip(df_diarization['start'], df_diarization['end'])):
    #print(f"Processing chunk {i} of {len(speaker_chunks)} from {start} to {end}")
    #start_sample = int(start * sr)
    #end_sample = int(end * sr)
    chunk_sig = sig # [start_sample:end_sample]

    # OpenSMILE LLDs
    lld_df = smile_lld.process_signal(chunk_sig, sampling_rate=sr).reset_index()
    lld_df.rename(columns={"start": "start_time", "end": "end_time"}, inplace=True)
    lld_df["start_time"] = lld_df["start_time"].dt.total_seconds() # + start
    lld_df["end_time"] = lld_df["end_time"].dt.total_seconds() # + start
    lld_df["center_time"] = (lld_df["start_time"] + lld_df["end_time"]) / 2
    lld_series = lld_df.mean()

    # OpenSMILE functionals
    func = smile_func.process_signal(chunk_sig, sampling_rate=sr)
    #func["center_time"] = (start + end) / 2
    func_df = func.reset_index(drop=True)

    # Merge features
    combined = pd.concat([func_df, lld_series.to_frame().T], axis=1)

    # Wav2Vec2 features
    chunk_tensor = torch.from_numpy(np.expand_dims(chunk_sig, axis=0))
    vad_preds = process_func(chunk_tensor, sr, embeddings=False)
    #vad_embed = process_func(chunk_tensor, sr, embeddings=True)
    combined[['arousal', 'dominance', 'valence']] = pd.Series(vad_preds[0])
    # if ADD_W2V2_EMBEDDINGS:
    #     dim_df = pd.DataFrame([vad_embed[0]], columns=[f"Dim {i}" for i in range(vad_embed.shape[1])])
    #     dim_df = pd.concat([dim_df] * len(combined), ignore_index=True)
    #     combined = pd.concat([combined.reset_index(drop=True), dim_df], axis=1)

    # add columns from df_diarization.iloc[i] to combined_m
    for col in ["sid_clip_avg_cosine_dist", "environment", "visits", "word_duration", "days_since_first_visit", "fpath", "seg_fpath", "t_start", "t_end ", "duration_s", "vad_median", "sample_start", "sample_end", "trans", "word_count", "time", "s3qa_score"]:
        combined[col] = df_diarization[col]

    # df_diarization["seg_fpath"] is '/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/sleep_16k/01-260219_0859_pyannoteSegs/5.wav'
    # concatenate the output to be files_NBU_TRBD001_{{PRIVATE_VALUE_008}}_sleep_16k_01-260219_0859_pyannoteSegs_5.wav
    # files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/sleep_16k/01-260219_0859_pyannoteSegs/5.wav
    str_ = df_diarization["seg_fpath"]
    str_save = str_.replace("/scratch/timonmerk/nbu-audiovisual-pipeline/audio/", "").replace("/", "_")
    # replace also .wav with .csv
    str_save = str_save.replace(".wav", ".csv")

    combined.to_csv(os.path.join(out_path, str_save), index=False)

PATH_ = "/scratch/timonmerk/nbu-audiovisual-pipeline/audio/df_speaker_all_NBU_visits.csv"
df = pd.read_csv(PATH_, sep=",")
df = df[df["duration_s"] >= MIN_UTTERANCE_DURATION]


df.to_csv

for idx, entry in tqdm(df.iterrows(), total=df.shape[0], desc="Processing audio files"):

    run_audio_analysis(entry["seg_fpath"], entry, "TRBD001_NBU_audio_features",
                       max_chunk_duration=MAX_UTTERANCE_DURATION,
                       ADD_W2V2_EMBEDDINGS=False, TAKE_MEAN=False)
