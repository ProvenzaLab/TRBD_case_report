#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
import librosa
import multiprocessing
import numpy as np
import soundfile as sf
import sys
import torchaudio

data_path = sys.argv[1]
if not data_path.endswith(os.path.sep):
    data_path += os.path.sep

print('starting: ',data_path)
print('collecting audio...')

audio_files = []
for xx in Path(data_path).glob("**/*.wav"): # wav
    if '.wav.reapeaks' in str(xx):
        continue
    if '.rpp' in str(xx):
        continue
    audio_files.append(xx)
# for xx in Path(data_path).glob("**/*.WAV"):
#     audio_files.append(xx)
# for xx in Path(data_path).glob("**/*.mp3"):
#     audio_files.append(xx)
for xx in Path(data_path).glob("**/*.flac"):
    audio_files.append(xx)


print('collected audio files: ',str(len(audio_files)))
print('resampling audio files!')

for idx, f in enumerate(audio_files):

    in_path = str(audio_files[idx])
    in_ext = os.path.splitext(in_path)[1]
    out_path = in_path.replace(os.path.dirname(data_path),os.path.dirname(data_path)+'_16k')
    out_path = out_path.replace(in_ext, '.wav')

    if os.path.exists(out_path):
        print('skipping existing output: ', out_path)
        continue

    if not os.path.exists(os.path.dirname(out_path)):
        os.makedirs(os.path.dirname(out_path))

    # a small kludge for mp3s
    # these can be hard for librosa to load, but easier for torchaudio to load
    # so temporarily load it as a .mp3, then write to a .wav and continue the rest of the pipeline
    # will delete the temp file at the end
    is_mp3=False
    if in_ext == '.mp3':
        #audio_tmp, sr_tmp = torchaudio.load(in_path)
        audio_tmp, sr_tmp = sf.read(in_path, dtype='float32')

        #torchaudio.save(in_path.replace('.mp3','.wav'), audio_tmp, sr_tmp)
        sf.write(in_path.replace('.mp3','.wav'), audio_tmp, sr_tmp)
        in_path = in_path.replace('.mp3','.wav')
        is_mp3=True

    y, sr = librosa.load(in_path,sr = 16000,mono=True)

    sf.write(out_path, y, sr)

    # if we made a temp file to deal with an mp3, delete the temp file
    if is_mp3:
        os.remove(in_path)


    print('done! ',in_path)
