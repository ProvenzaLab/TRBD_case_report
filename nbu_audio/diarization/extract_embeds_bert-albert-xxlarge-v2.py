#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
import torch
import sys
import pandas as pd
from transformers import AlbertTokenizer, AlbertModel
from tqdm import tqdm
import numpy as np

tokenizer = AlbertTokenizer.from_pretrained('albert-xxlarge-v2')
model = AlbertModel.from_pretrained("albert-xxlarge-v2")
model.eval()

data_path = sys.argv[1]
if not data_path.endswith(os.path.sep):
    data_path += os.path.sep

print('starting: ',data_path)
print('collecting data...')

data_files = []
for xx in Path(data_path).glob("**/*_pyannoteSegs_meta.csv"):
    data_files.append(xx)
data_files.sort()
data_files.reverse()

print('collected audio files: ',str(len(data_files)))
print('resampling audio files!')

for idx, f in enumerate(data_files):

    in_path = str(data_files[idx])
    in_path = in_path.replace('/projects/RealSpeechFM/avec-2019-raw_16k','/Users/oggmw1/Desktop/CLSP_Sabbatical/avec-2019-raw_16k')
    this_df = pd.read_csv(in_path)
    print(in_path)

    for index, row in tqdm(this_df.iterrows(), total=len(this_df)):

        if pd.isna(row['word_count']):
            continue

        out_path = row['seg_fpath']
        out_path = out_path.replace('/projects/RealSpeechFM/avec-2019-raw_16k','/Users/oggmw1/Desktop/CLSP_Sabbatical/avec-2019-raw_16k')


        if row['word_count'] >= 1:
            with torch.no_grad():
                encoded_input = tokenizer(row['trans'], return_tensors='pt')
                output = model(**encoded_input)
                bert_embed = output.last_hidden_state[0][0]

                np.save(out_path.replace('.wav', '_albert-xxlarge-v2.npy'), bert_embed.detach().cpu().numpy())
