#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
from pathlib import Path
import multiprocessing
import numpy as np
import random
import sys
import opensmile
import pandas as pd
import librosa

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

# initialize pipelines

opensmile_ComParE_2016_functionals = opensmile.Smile(
    feature_set=opensmile.FeatureSet.ComParE_2016,
    feature_level=opensmile.FeatureLevel.Functionals,
)
opensmile_ComParE_2016_functionals.feature_names
pd.DataFrame({'feat_names': opensmile_ComParE_2016_functionals.feature_names}).to_csv('opensmile_ComParE_2016_functionals_feature_names.csv', index=None)
opensmile_ComParE_2016_lld = opensmile.Smile(
    feature_set=opensmile.FeatureSet.ComParE_2016,
    feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
)
opensmile_ComParE_2016_lld.feature_names
pd.DataFrame({'feat_names': opensmile_ComParE_2016_lld.feature_names}).to_csv('opensmile_ComParE_2016_lld_feature_names.csv', index=None)

opensmile_eGeMAPSv02_functionals = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals,
)
opensmile_eGeMAPSv02_functionals.feature_names
pd.DataFrame({'feat_names': opensmile_eGeMAPSv02_functionals.feature_names}).to_csv('opensmile_eGeMAPSv02_functionals_feature_names.csv', index=None)

opensmile_eGeMAPSv02_lld = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
)
opensmile_eGeMAPSv02_lld.feature_names
pd.DataFrame({'feat_names': opensmile_ComParE_2016_lld.feature_names}).to_csv('opensmile_eGeMAPSv02_lld_feature_names.csv', index=None)


print('collected audio files: ',str(len(audio_files)))

print('extracting embeds from audio files!')
for idx, f in enumerate(audio_files):

    in_path = str(audio_files[idx])

    out_path_compare2026 = in_path.replace('.wav','_opensmilecompare2026.npy')
    out_path_egemapsv02 = in_path.replace('.wav','_opensmileegemapsv02.npy')
    out_path_compare2026_llds = in_path.replace('.wav','_opensmilecompare2026_llds.npy')
    out_path_egemapsv02_llds = in_path.replace('.wav','_opensmileegemapsv02_llds.npy')

    print('starting!',out_path_compare2026)

    if not os.path.exists(out_path_egemapsv02_llds):

        if not os.path.exists(os.path.dirname(out_path_egemapsv02)):
            os.makedirs(os.path.dirname(out_path_egemapsv02))


        raw_wav, samplerate = librosa.load(in_path, sr=16000)

        # some short files fail bc they are smaller than the initial kernel
        if (raw_wav.shape[-1] / samplerate) < 0.1:
            continue


        opensmile_eGeMAPSv02_functionals_y = opensmile_eGeMAPSv02_functionals.process_file(in_path)
        opensmile_eGeMAPSv02_functionals_y.to_csv(out_path_egemapsv02.replace('.npy','.csv'))

        opensmile_eGeMAPSv02_functionals_y_np = np.squeeze(opensmile_eGeMAPSv02_functionals_y)
        np.save(out_path_egemapsv02,opensmile_eGeMAPSv02_functionals_y_np)

        opensmile_eGeMAPSv02_lld_y = opensmile_eGeMAPSv02_lld.process_file(in_path)
        opensmile_eGeMAPSv02_lld_y['f0_hz'] = 27.5 * (2 ** (opensmile_eGeMAPSv02_lld_y['F0semitoneFrom27.5Hz_sma3nz'] / 12))
        opensmile_eGeMAPSv02_lld_y.loc[opensmile_eGeMAPSv02_lld_y['F0semitoneFrom27.5Hz_sma3nz'] == 0, "f0_hz"] = 0
        opensmile_eGeMAPSv02_lld_y.to_csv(out_path_egemapsv02_llds.replace('.npy','.csv'))

        opensmile_eGeMAPSv02_lld_y_np = np.squeeze(opensmile_eGeMAPSv02_lld_y)

        np.save(out_path_egemapsv02_llds,opensmile_eGeMAPSv02_lld_y_np)

        print('done! ',in_path)

    else:
        print('already done!',out_path_egemapsv02)
        continue
