import os
import math
import pandas as pd
import torch
import pyannote.audio.core.task
from torch.torch_version import TorchVersion
from omegaconf.listconfig import ListConfig
from omegaconf.dictconfig import DictConfig
import torchaudio
from moviepy import VideoFileClip
torch.serialization.add_safe_globals([TorchVersion, ListConfig, DictConfig])
torch.serialization.add_safe_globals([pyannote.audio.core.task.Specifications])
torch.serialization.add_safe_globals([pyannote.audio.core.task.Problem])
torch.serialization.safe_globals([pyannote.audio.core.task.Problem])
from tqdm import tqdm

#nohup python main.py > main_new.out 2>&1 &

import whisperx
from whisperx.diarize import DiarizationPipeline


WRITE_MP3 = False


PATH_FILES = "/scratch/timonmerk/whisper_nbu/mp3folder_TRBD001_interviews"
videos_df = pd.read_csv("/scratch/timonmerk/whisper_nbu/TRBD001 Timestamps All Videos(Sheet1).csv")
list_mp3_files = [f for f in os.listdir(PATH_FILES) if f.endswith(".mp3")]

if WRITE_MP3:

    outpath = PATH_FILES
    for idx_run in range(len(videos_df)):
        videos_df["Video"] = videos_df["Video"].str.replace("/Volumes/datalake", "/mnt/datalake/data", regex=False)
        video_path = videos_df["Video"].iloc[idx_run]  # just take the first video for now
        # there is a column "Start" and "Finish", that has format {{PRIVATE_VALUE_060}} till {{PRIVATE_VALUE_061}}, I will convert that to seconds
        video = VideoFileClip(video_path)
        basename = os.path.splitext(os.path.basename(video_path))[0]
        audio_file = os.path.join(outpath, f"{basename}.mp3")
        if not os.path.exists(audio_file):
            try:
                video.audio.write_audiofile(audio_file, fps=16000, nbytes=2, codec="mp3", bitrate="192k", logger=None)
            except Exception as e:
                print(f"Error occurred while writing audio file for {video_path}: {e}")

for audio_file in tqdm(list_mp3_files):

    IDX_RUN = videos_df[videos_df["Video"].str.contains(os.path.splitext(audio_file)[0])].index[0]


    start = videos_df["Start"].iloc[IDX_RUN]
    start_min, start_sec = map(int, start.split(":"))
    start = start_min * 60 + start_sec
    finish = videos_df["Finish"].iloc[IDX_RUN]
    finish_min, finish_sec = map(int, finish.split(":"))
    end = finish_min * 60 + finish_sec


    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "int8"
    SR = 16000


    def sec_to_hms(seconds: float) -> str:
        if pd.isna(seconds):
            return None
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}"

    model = whisperx.load_model(
        "large-v2",
        device=device,
        compute_type=compute_type,
        vad_method="silero",
    )

    # Load audio once
    audio = whisperx.load_audio(os.path.join(PATH_FILES, audio_file)).astype("float32")
    audio_chunk = audio[start * SR:end * SR]
    #waveform, sr = torchaudio.load(os.path.join(PATH_FILES, audio_file))
    n_samples = len(audio)

    base = os.path.splitext(os.path.basename(audio_file))[0]


    result = model.transcribe(audio_chunk, batch_size=8, language="en")

    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    df_ = pd.DataFrame(result.get("segments", []))
    # delete 'words' column to save space
    if "words" in df_.columns:
        del df_["words"]

    chunk_offset_sec = start / SR

    if not df_.empty:
        df_["chunk_start_sec"] = chunk_offset_sec

        if "start" in df_.columns:
            df_["start_hms"] = df_["start"].apply(sec_to_hms)

        if "end" in df_.columns:
            df_["end_hms"] = df_["end"].apply(sec_to_hms)

    out_csv = os.path.join(
        "/scratch/timonmerk/whisper_nbu/TRBD001_transcripts",
        f"{base}.csv"
    )

    df_.to_csv(out_csv, index=False)
