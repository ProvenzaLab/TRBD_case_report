#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
import multiprocessing
import numpy as np
import random

import torch
import torchaudio
import sys

from speechbrain.inference.speaker import EncoderClassifier
classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-xvect-voxceleb", savedir="pretrained_models/spkrec-xvect-voxceleb")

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

print('collected audio files: ',str(len(audio_files)))

print('extracting embeds from audio files!')
for idx, f in enumerate(audio_files):

    in_path = str(audio_files[idx])

    out_path = in_path.replace('.wav','_sbxvector.npy')
    print('starting!',out_path)

    if not os.path.exists(out_path):

        if not os.path.exists(os.path.dirname(out_path)):
            os.makedirs(os.path.dirname(out_path))

        wav_input_16khz, samplerate = torchaudio.load(in_path)
        if (wav_input_16khz.shape[-1] / samplerate) < 0.1:
            # return
            continue

        embeddings = classifier.encode_batch(wav_input_16khz)
        embeddings = torch.squeeze(embeddings, dim=0)
        embeddings = torch.squeeze(embeddings).detach().numpy()
        print(embeddings.shape)
        np.save(out_path,embeddings)
        print('done! ',in_path)

    else:
        print('already done!',out_path)
        continue
