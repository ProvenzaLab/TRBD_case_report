#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
from pathlib import Path
import multiprocessing
import numpy as np
import random
from pyannote.audio import Inference
from pyannote.audio import Model
import torch
import torchaudio
import sys

model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
inference = Inference(model, window="whole")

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

    out_path = in_path.replace('.wav','_wsxvector.npy')
    print('starting!',out_path)

    if not os.path.exists(out_path):

        if not os.path.exists(os.path.dirname(out_path)):
            os.makedirs(os.path.dirname(out_path))

        wavform_vec, samplerate = torchaudio.load(in_path)

        # some short files fail bc they are smaller than the initial kernel
        if (wavform_vec.shape[-1] / samplerate) < 0.1:
            # return
            continue

        embeddings = inference(in_path)

        print(embeddings.shape)
        np.save(out_path,embeddings)
        print('done! ',in_path)

    else:
        print('already done!',out_path)
        continue
