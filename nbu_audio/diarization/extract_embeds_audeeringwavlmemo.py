#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
from pathlib import Path
import multiprocessing
import numpy as np
import random
import torch
import torch.nn as nn
import sys
import librosa
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

# https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim

class RegressionHead(nn.Module):
    r"""Classification head."""

    def __init__(self, config):

        super().__init__()

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):

        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)

        return x


class EmotionModel(Wav2Vec2PreTrainedModel):
    r"""Speech emotion classifier."""

    def __init__(self, config):

        super().__init__(config)

        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        self.init_weights()

    def forward(
            self,
            input_values,
    ):

        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits = self.classifier(hidden_states)

        return hidden_states, logits



# load model from hub
torch.set_default_device("cpu")
device = 'cpu'
model_name = 'audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim'
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = EmotionModel.from_pretrained(model_name).to(device)
sampling_rate = 16000

def process_func(
    x: np.ndarray,
    sampling_rate: int,
    embeddings: bool = False,
) -> np.ndarray:
    r"""Predict emotions or extract embeddings from raw audio signal."""

    # run through processor to normalize signal
    # always returns a batch, so we just get the first entry
    # then we put it on the device
    y = processor(x, sampling_rate=sampling_rate)
    y = y['input_values'][0]
    y = y.reshape(1, -1)
    y = torch.from_numpy(y).to(device)

    # run through model
    with torch.no_grad():
        y = model(y)[0 if embeddings else 1]

    # convert to numpy
    y = y.detach().cpu().numpy()

    return y



corpus_path = sys.argv[1]

print('starting: ',corpus_path)
print('collecting audio...')

audio_files = []
for xx in Path(corpus_path).glob("**/*.wav"):
    audio_files.append(xx)
for xx in Path(corpus_path).glob("**/*.mp3"):
    audio_files.append(xx)
for xx in Path(corpus_path).glob("**/*.flac"):
    audio_files.append(xx)
all_audio_files = audio_files
audio_files = [item for item in audio_files if '_pyannoteSegs/' in str(item)]
# audio_files.reverse()
# random.shuffle(audio_files)


print('collected audio files: ',str(len(audio_files)))

print('extracting embeds from audio files!')
for idx, f in enumerate(audio_files):

    in_path = str(audio_files[idx])

    out_path = in_path.replace('.wav','_audeeringwavlmemo.npy')
    labs_out_path = in_path.replace('.wav','_audeeringwavlmemolabs.npy')
    print('starting!',out_path)

    if not os.path.exists(out_path):

        if not os.path.exists(os.path.dirname(out_path)):
            os.makedirs(os.path.dirname(out_path))

        raw_wav, samplerate = librosa.load(in_path, sr=sampling_rate)

        if (raw_wav.shape[-1] / samplerate) < 0.1:
            continue

        lab_out = process_func(raw_wav, sampling_rate)
        # output format is:
        #  Arousal    dominance valence
        # [[0.5460754  0.6062266  0.40431657]]
        lab_out_np = np.squeeze(lab_out)
        np.save(labs_out_path,lab_out)

        embeddings = process_func(raw_wav, sampling_rate, embeddings=True)
        rep_avg = np.squeeze(embeddings)
        np.save(out_path,rep_avg)
        print('done! ',in_path)

    else:
        print('already done!',out_path)
        continue
