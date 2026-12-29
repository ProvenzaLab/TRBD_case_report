
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text
import os
import math
import pandas as pd
import torch
import pyannote.audio.core.task
from torch.torch_version import TorchVersion
from omegaconf.listconfig import ListConfig
from omegaconf.dictconfig import DictConfig
import torchaudio
torch.serialization.add_safe_globals([TorchVersion, ListConfig, DictConfig])
torch.serialization.add_safe_globals([pyannote.audio.core.task.Specifications])
torch.serialization.add_safe_globals([pyannote.audio.core.task.Problem])
torch.serialization.safe_globals([pyannote.audio.core.task.Problem])

#nohup python main.py > main_new.out 2>&1 &

import whisperx
from whisperx.diarize import DiarizationPipeline

# -------------------- CONFIG --------------------
audio_file = _private_text("/mnt/datalake/data/TRBD-53761/TRBD001/NBU/{{PRIVATE_VALUE_002}}/audio/lounge/TRBD001_04-16-{{PRIVATE_VALUE_059}}.mp3")
out_dir = "out_dir_ex"
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "int8"
batch_size = 8

N_CORES = 40
CHUNK_MINUTES = 15
SR = 16000
CHUNK_SAMPLES = CHUNK_MINUTES * 60 * SR
# ------------------------------------------------

# CPU threading
os.environ["OMP_NUM_THREADS"] = str(N_CORES)
os.environ["MKL_NUM_THREADS"] = str(N_CORES)
os.environ["OPENBLAS_NUM_THREADS"] = str(N_CORES)
os.environ["NUMEXPR_NUM_THREADS"] = str(N_CORES)
torch.set_num_threads(N_CORES)
torch.set_num_interop_threads(min(4, N_CORES))

os.makedirs(out_dir, exist_ok=True)

def sec_to_hms(seconds: float) -> str:
    if pd.isna(seconds):
        return None
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"

# Load model once
model = whisperx.load_model(
    "large-v2",
    device=device,
    compute_type=compute_type,
    vad_method="silero",
)

# Load audio once
#audio = whisperx.load_audio(audio_file).astype("float32")

waveform, sr = torchaudio.load(audio_file)
n_samples = len(audio)
n_chunks = math.ceil(n_samples / CHUNK_SAMPLES)

base = os.path.splitext(os.path.basename(audio_file))[0]

for i in range(n_chunks):
    #i = 17
    start = i * CHUNK_SAMPLES
    end = min((i + 1) * CHUNK_SAMPLES, n_samples)
    chunk = audio[start:end]
    #if len(chunk) == 0:
    #    continue

    result = model.transcribe(chunk, batch_size=batch_size, language="en")

    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    # diarize_model = DiarizationPipeline(use_auth_token="REPLACE_WITH_HF_TOKEN", device=device)

    # # add min/max number of speakers if known
    # diarize_segments = diarize_model(audio)

    # result = whisperx.assign_word_speakers(diarize_segments, result)

    df_ = pd.DataFrame(result.get("segments", []))
    # delete 'words' column to save space
    if "words" in df_.columns:
        del df_["words"]

    chunk_offset_sec = start / SR

    if not df_.empty:
        df_["chunk_index"] = i
        df_["chunk_start_sec"] = chunk_offset_sec

        if "start" in df_.columns:
            df_["start"] = df_["start"] + chunk_offset_sec
            df_["start_hms"] = df_["start"].apply(sec_to_hms)

        if "end" in df_.columns:
            df_["end"] = df_["end"] + chunk_offset_sec
            df_["end_hms"] = df_["end"].apply(sec_to_hms)

    start_min = int(chunk_offset_sec // 60)
    end_min = int((end / SR) // 60)
    out_csv = os.path.join(
        out_dir,
        f"{base}_chunk{i:04d}_{start_min:06d}m_to_{end_min:06d}m.csv"
    )

    df_.to_csv(out_csv, index=False)
    print(f"[{i+1}/{n_chunks}] saved {out_csv}")
