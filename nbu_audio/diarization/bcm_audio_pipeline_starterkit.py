#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on {{PRIVATE_VALUE_063}}

@author: mattson ogg
"""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text

import os
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys
from silero_vad import load_silero_vad, read_audio, get_speech_timestamps, VADIterator
import torchaudio
import whisper
import torch
from s3qa.utils import s3qa_Model
from torchaudio.pipelines import SQUIM_OBJECTIVE, SQUIM_SUBJECTIVE
import soundfile as sf
import pyloudnorm as pyln
from io import StringIO
from huggingface_hub import login
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from pyannote.audio import Inference
from pyannote.audio import Model
from scipy.spatial import distance

import nemo.collections.asr as nemo_asr
from wer import wer


import gc; import torch; gc.collect(); torch.cuda.empty_cache()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

login(token="REPLACE_WITH_HF_TOKEN")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
pipeline.to(device)

hook = lambda segmentation: np.max(segmentation, axis=2, keepdims=True)
vad_model = Model.from_pretrained("pyannote/segmentation-3.0")
pyannote_vad_inference = Inference(vad_model, pre_aggregation_hook=hook, device=device)
# pyannote_vad_inference = Inference("pyannote/segmentation-3.0", pre_aggregation_hook=hook)


asr_model = whisper.load_model("large-v3", device=device)
# could also be "turbo" or "tiny" or "base" or any other model you like from the whisper repo


# Note, these MOS, STOI, SNR and PESQ are all DNN estimations of these metrics without a clean reference.
# https://docs.pytorch.org/audio/main/tutorials/squim_tutorial.html
#squim_nmr, squim_nmr_fs = torchaudio.load('s3qa/squim_nmr.wav')
# load instead with soundfile to avoid resampling to 16k by default with torchaudio.load
squim_nmr, squim_nmr_fs = sf.read('s3qa/squim_nmr.wav', dtype='float32')
squim_nmr = torch.tensor(squim_nmr).T
if len(squim_nmr.shape) == 1:
    squim_nmr = squim_nmr.unsqueeze(0)
squim_objective_model = SQUIM_OBJECTIVE.get_model().to(device)
squim_subjective_model = SQUIM_SUBJECTIVE.get_model().to(device)

nvidia_asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")

def clean_trans(in_string):

    delete_strings = [',','.','-','?','!',':',';',
    'MALE 1','MALE 2','MALE 3','MALE 4','MALE 5','FEMALE 1','FEMALE 2','FEMALE 3','FEMALE 4','FEMALE 5',
    'MALE1','MALE2','MALE3','MALE4','MALE5','FEMALE1','FEMALE2','FEMALE3','FEMALE4','FEMALE5',]
    out_string = in_string.upper()
    for rmstr in delete_strings:
        out_string = out_string.replace(rmstr,'')

    return out_string


s3qa_ckpt_path = 's3qa/ckpts/small/BEST.ckpt'
s3qa_ckpt_path = "/scratch/timonmerk/nbu-audiovisual-pipeline/audio/s3qa/ckpt/small/BEST.ckpt"

s3qa_checkpoint = torch.load(s3qa_ckpt_path,map_location=device)
s3qa_model = s3qa_Model(nclasses = 1, batch_size = 1, lr = 0.0005,dur_aug=False)
s3qa_model.load_state_dict(s3qa_checkpoint['state_dict'])
s3qa_model.eval()

seg_dur_s = 4
seg_hop_s = 1

def get_s3qa_score(mod_speech, m_sr, seg_dur_s, seg_hop_s):

    mod_speech = mod_speech / torch.abs(mod_speech).max()

    meter = pyln.Meter(m_sr)
    mod_speech_np = torch.squeeze(mod_speech).numpy()
    seg_loudness = meter.integrated_loudness(mod_speech_np)
    mod_speech_np = pyln.normalize.loudness(mod_speech_np, seg_loudness, -35.0)
    mod_speech = torch.unsqueeze(torch.tensor(mod_speech_np),0)

    if mod_speech.shape[-1] <= (m_sr * seg_dur_s):


        with torch.no_grad():
            out_logit, _, _, _, _, _, _ = s3qa_model(mod_speech.unsqueeze(0).float())

        y_hat_logits = torch.squeeze(out_logit,1)
        y_hat_logits = torch.squeeze(y_hat_logits,1)
        s3qa_score = y_hat_logits.detach().numpy()[0]

    else:

        sn = 0
        next_end_idx = 0
        s3qa_seg_scores = []
        while next_end_idx <= mod_speech.shape[-1]:

            start_idx = (seg_hop_s * m_sr) * sn
            end_idx = start_idx + (m_sr * seg_dur_s)
            next_end_idx = end_idx + (seg_hop_s * m_sr)
            this_seg = mod_speech[:,int(start_idx):int(end_idx)]

            sn+=1

            seg_meter = pyln.Meter(m_sr)
            this_seg_np = torch.squeeze(this_seg).numpy()
            seg_loudness = seg_meter.integrated_loudness(this_seg_np)
            this_seg_np = pyln.normalize.loudness(this_seg_np, seg_loudness, -35.0)
            this_seg = torch.unsqueeze(torch.tensor(this_seg_np),0)

            with torch.no_grad():
                out_logit, _, _, _, _, _, _ = s3qa_model(this_seg.unsqueeze(0).float())

            y_hat_logits = torch.squeeze(out_logit,1)
            y_hat_logits = torch.squeeze(y_hat_logits,1)
            s3qa_seg_scores.append(y_hat_logits.detach().numpy()[0])

        s3qa_score = np.mean(s3qa_seg_scores)

    return s3qa_score



###########################
#### LOAD, SET UP DATA ####
###########################

# Hardcoded path pairs for SLURM job arrays:
# task 0 -> lounge
# task 1 -> sleep
list_dates = [_private_text("{{PRIVATE_VALUE_002}}"), _private_text("{{PRIVATE_VALUE_003}}"), _private_text("{{PRIVATE_VALUE_005}}"), _private_text("{{PRIVATE_VALUE_006}}"), _private_text("{{PRIVATE_VALUE_007}}"), _private_text("{{PRIVATE_VALUE_009}}")]

JOB_CONFIGS = []
for date in list_dates:
    JOB_CONFIGS.append({
        "name": "lounge",
        "data_path": f"/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{date}/lounge_16k",
        "embeddings_path": _private_text("/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/example_sample_files/lounge"),
    })
    JOB_CONFIGS.append({
        "name": "sleep",
        "data_path": f"/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{date}/sleep_16k",
        "embeddings_path": _private_text("/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/example_sample_files/sleep"),
    })

if len(sys.argv) < 2:
    task_id = 0
else:
    task_id = int(sys.argv[1])

print(f"Selected task ID: {task_id}")
print(f"length of sys.argv: {len(sys.argv)}")
job_cfg = JOB_CONFIGS[task_id]
data_path = job_cfg["data_path"]
embeddings_path = job_cfg["embeddings_path"]
participant_id = job_cfg["name"]

print(f"Running job config: {job_cfg['name']} (task {task_id})")

#data_path = "/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/lounge_16k"
if not data_path.endswith(os.path.sep):
    data_path += os.path.sep

print('starting: ',data_path)
print('collecting audio...')

audio_files = []
for xx in Path(data_path).glob("**/*.wav"):
    audio_files.append(xx)
for xx in Path(data_path).glob("**/*.WAV"):
    audio_files.append(xx)
for xx in Path(data_path).glob("**/*.mp3"):
    audio_files.append(xx)
for xx in Path(data_path).glob("**/*.flac"):
    audio_files.append(xx)

all_audio_files = audio_files
audio_files = [item for item in audio_files if '_segs/' not in str(item)]
audio_files = [item for item in audio_files if '_sileroSegs/' not in str(item)]
audio_files = [item for item in audio_files if '_pyannoteSegs/' not in str(item)]
audio_files = [item for item in audio_files if '_pyannoteVADSegs/' not in str(item)]
audio_files = [item for item in audio_files if 'Segs/' not in str(item)]
audio_files = [item for item in audio_files if '_enh.wav' not in str(item)]
audio_files = [item for item in audio_files if '_est1.wav' not in str(item)]
audio_files.reverse()
print('collected audio files: ',str(len(audio_files)))


###################################
#### Set Up Speaker Embeddings ####
###################################

run_sid = True
run_enh = False

if run_sid:
    print("Loading / Generating Speaker Embeddings")

    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inference = Inference(model, window="whole")
    inference.to(device)

    # Needs a folder populated apriori with examples of the target speaker.
    # Best practice is no additional speakers, and at least 10 seconds of audio with minimal background if you can
    # assert participant_id in embeddings_path
    #embeddings_path = 'unit_test_SID_enrollment_sample_emilia_16k'
    #embeddings_path = "/scratch/timonmerk/nbu-audiovisual-pipeline/audio/files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/example_sample_files/lounge"

    embedding_files = []
    for xx in Path(embeddings_path).glob("**/*.wav"):
        embedding_files.append(xx)
    for xx in Path(embeddings_path).glob("**/*.WAV"):
        embedding_files.append(xx)
    for xx in Path(embeddings_path).glob("**/*.mp3"):
        embedding_files.append(xx)
    for xx in Path(embeddings_path).glob("**/*.flac"):
        embedding_files.append(xx)

    initialize_embed_stack = True

    for em, emf in enumerate(tqdm(embedding_files)):
        #long_wav, SAMPLING_RATE = torchaudio.load(str(emf))
        # read instead with soundfile
        long_wav, SAMPLING_RATE = sf.read(str(emf), dtype='float32')
        # make long_wav a (channel, time) torch Tensor
        long_wav = torch.tensor(long_wav).T
        # expand dims if mono to make it (1, time)
        if len(long_wav.shape) == 1:
            long_wav = long_wav.unsqueeze(0)
        assert SAMPLING_RATE == 16000
        sid_file_dict = {"waveform": long_wav, "sample_rate": SAMPLING_RATE}
        sid_embeddings = inference(sid_file_dict)
        if initialize_embed_stack:
            sid_embed_stack = sid_embeddings
            initialize_embed_stack = False
        else:
            sid_embed_stack =  np.vstack((sid_embed_stack, sid_embeddings))

        print(sid_embed_stack.shape)


    average_sid_embed = np.mean(sid_embed_stack, axis=0)
    sid_embed_stack =  np.vstack((sid_embed_stack, average_sid_embed))
    print(sid_embed_stack.shape)

    # do it again for speaker embeddings from the enhanced audio, if using that
    if run_enh:
        embeddings_path = embeddings_path+'_enh'
        assert participant_id in embeddings_path
        embedding_files = []
        for xx in Path(embeddings_path).glob("**/*.wav"):
            embedding_files.append(xx)
        for xx in Path(embeddings_path).glob("**/*.WAV"):
            embedding_files.append(xx)
        for xx in Path(embeddings_path).glob("**/*.mp3"):
            embedding_files.append(xx)
        for xx in Path(embeddings_path).glob("**/*.flac"):
            embedding_files.append(xx)

        initialize_embed_stack = True
        for em, emf in enumerate(tqdm(embedding_files)):
            #long_wav, SAMPLING_RATE = torchaudio.load(str(emf))
            long_wav, SAMPLING_RATE = sf.read(str(emf), dtype='float32')
            long_wav = torch.tensor(long_wav).T
            if len(long_wav.shape) == 1:
                long_wav = long_wav.unsqueeze(0)

            assert SAMPLING_RATE == 16000
            sid_file_dict = {"waveform": long_wav, "sample_rate": SAMPLING_RATE}
            sid_embeddings_enh = inference(sid_file_dict)
            if initialize_embed_stack:
                enh_sid_embeddings_stack = sid_embeddings_enh
                initialize_embed_stack = False
            else:
                enh_sid_embeddings_stack =  np.vstack((enh_sid_embeddings_stack, sid_embeddings_enh))

        average_sid_embed_enh = np.mean(enh_sid_embeddings_stack, axis=0)
        enh_sid_embeddings_stack =  np.vstack((enh_sid_embeddings_stack, average_sid_embed_enh))



##################################
#### KICK OFF INFERENCE ####
##################################


for idx, f in enumerate(tqdm(audio_files)):

    print('Starting! ' + str(f))

    _, file_extension = os.path.splitext(str(f))
    this_meta_out = str(f).replace(file_extension,'_pyannoteSegs_meta.csv')
    if os.path.exists(this_meta_out):
        print('Skipping existing output: ' + this_meta_out)
        continue

    #long_wav, SAMPLING_RATE = torchaudio.load(str(f))
    long_wav, SAMPLING_RATE = sf.read(str(f), dtype='float32')
    long_wav = torch.tensor(long_wav).T
    if len(long_wav.shape) == 1:
        long_wav = long_wav.unsqueeze(0)

    assert SAMPLING_RATE == 16000
    this_seg_out = str(f).replace(file_extension,'_pyannoteSegs.csv')

    wav = read_audio(str(f), sampling_rate=SAMPLING_RATE)
    seg_dir = str(f).replace(file_extension,'_pyannoteSegs/')
    if not os.path.exists(seg_dir):
        os.makedirs(seg_dir)



    print('Extracting Speech Segments!')
    # perform speaker diarization locally
    file_dict = {"waveform": long_wav, "sample_rate": SAMPLING_RATE}
    output = pipeline(file_dict, min_speakers=1, max_speakers=3, min_duration_on=1, max_duration_off=0.75)

    # pyannote.audio 4.x returns DiarizeOutput; annotation is inside output.speaker_diarization
    ann = output.speaker_diarization if hasattr(output, "speaker_diarization") else output

    rows = []
    for turn, _, speaker in ann.itertracks(yield_label=True):
        rows.append((float(turn.start), float(turn.end), str(speaker)))

    vad_dia_df = pd.DataFrame(rows, columns=["start", "end", "label"])

    # Convert start and end times from strings to floats if needed (they should be by default)
    vad_dia_df['start'] = vad_dia_df['start'].astype(float)
    vad_dia_df['end'] = vad_dia_df['end'].astype(float)

    print(vad_dia_df)

    this_f = []
    this_sample_start = []
    this_sample_end = []
    this_t_start = []
    this_t_end = []
    speaker_lab = []
    seg_list = []
    for index, row in vad_dia_df.iterrows():
        this_f.append(str(f))
        seg_list.append(index)
        this_sample_start.append(row['start'] * SAMPLING_RATE)
        this_sample_end.append(row['end'] * SAMPLING_RATE)
        this_t_start.append(row['start'])
        this_t_end.append(row['end'])
        speaker_lab.append(row['label'])

    this_output_txt = {
        'fpath': this_f,
        'seg_num': seg_list,
        'sample_start': this_sample_start,
        'sample_end': this_sample_end,
        't_start': this_t_start,
        't_end': this_t_end,
        'speaker_lab': speaker_lab
    }
    speech_timestamps_df = pd.DataFrame(this_output_txt)
    speech_timestamps_df.to_csv(this_seg_out, index = False, header = True, mode = 'w')

    print('done! ', str(f) )






    print('Extracting segment-level Metadata!')

    this_f = []
    seg_list = []
    this_seg_f = []
    this_sample_start = []
    this_sample_end = []
    this_t_start = []
    this_t_end = []
    speaker_lab = []
    trans = []
    nvidia_trans = []
    wer_scores = []
    s3qa_score = []
    vad_prob_mean = []
    vad_prob_median = []
    tas_stoi = []
    tas_pesq = []
    tas_si_sdr = []
    tas_mos = []
    dur = []
    LUFs = []
    word_count = []
    sid_clip_1_cosine_dist = []
    sid_clip_2_cosine_dist = []
    sid_clip_3_cosine_dist = []
    sid_clip_4_cosine_dist = []
    sid_clip_5_cosine_dist = []
    sid_clip_avg_cosine_dist = []
    vad_min = []
    vad_max = []
    enh_sid_clip_1_cosine_dist = []
    enh_sid_clip_2_cosine_dist = []
    enh_sid_clip_3_cosine_dist = []
    enh_sid_clip_4_cosine_dist = []
    enh_sid_clip_5_cosine_dist = []
    enh_sid_clip_avg_cosine_dist = []
    enh_trans = []
    enh_word_count = []


    for index, row in tqdm(speech_timestamps_df.iterrows(), total=len(speech_timestamps_df)):
        # print(ix)
        # print(i)

        print('Writing Seg...')
        audio_seg_path = os.path.join(seg_dir, str(index) + '.wav')
        num_frames = int( (row['t_end'] * SAMPLING_RATE) - (row['t_start'] * SAMPLING_RATE) )
        #audio_seg, seg_Fs = torchaudio.load( str(f), frame_offset = int( row['t_start'] * SAMPLING_RATE ), num_frames = num_frames )
        audio_seg, seg_Fs = sf.read( str(f), start = int( row['t_start'] * SAMPLING_RATE ), frames = num_frames, dtype='float32' )


        audio_seg = torch.tensor(audio_seg).T
        if len(audio_seg.shape) == 1:
            audio_seg = audio_seg.unsqueeze(0)

        #torchaudio.save(audio_seg_path, audio_seg, seg_Fs)
        sf.write(audio_seg_path, audio_seg.numpy().T, seg_Fs)

        print('Calculating VAD Prob...')
        pyannote_vad = pyannote_vad_inference({"waveform": audio_seg, "sample_rate": SAMPLING_RATE})

        print('Transcribing...')
        asr_result = asr_model.transcribe(audio_seg_path, language='en')
        seg_trans = asr_result['text']

        # studying if a second ASR transcription is also useful as a measure of quality for triage
        print('Transcribing again! ...')
        try:
            nvidia_asr_output = nvidia_asr_model.transcribe([audio_seg_path])
        except ValueError:
            continue

        if run_enh:
            enh_asr_result = asr_model.transcribe(audio_seg_path.replace('.wav','_est1.wav'), language='en')
            enh_seg_trans = enh_asr_result['text']
            enh_trans.append(enh_seg_trans)
            enh_word_count.append(len(enh_seg_trans.split()))


        pyannote_scores = []
        for frame, score in pyannote_vad:
            pyannote_scores.append(score)

        trans.append(seg_trans)
        word_count.append(len(seg_trans.split()))

        this_seg_f.append(audio_seg_path)

        this_f.append(str(f))
        seg_list.append(index)
        this_sample_start.append(row['t_start'] * SAMPLING_RATE)
        this_sample_end.append(row['t_end'] * SAMPLING_RATE)
        this_t_start.append(row['t_start'])
        this_t_end.append(row['t_end'])
        dur.append(row['t_end'] - row['t_start'])

        speaker_lab.append(row['speaker_lab'])

        this_vad_prob_mean = np.mean(pyannote_scores)
        this_vad_prob_median = np.median(pyannote_scores)
        max_vad = np.max(pyannote_scores)
        min_vad = np.min(pyannote_scores)
        vad_prob_mean.append(this_vad_prob_mean)
        vad_prob_median.append(this_vad_prob_median)
        vad_min.append(min_vad)
        vad_max.append(max_vad)

        nvidia_asr_output_text = nvidia_asr_output[0].text
        nvidia_trans.append(nvidia_asr_output_text)

        clean_whisper_text = clean_trans(seg_trans)
        len1 = len(clean_whisper_text)
        clean_nvidia_asr_output_text = clean_trans(nvidia_asr_output_text)
        len2 = len(clean_nvidia_asr_output_text)


        print(' ')
        print(clean_whisper_text)
        print(len1)
        print(clean_nvidia_asr_output_text)
        print(len2)
        print(' ')
        if len1 > 0:
            try:
                wer_score, s, i, d, w = wer(clean_whisper_text.split(), clean_nvidia_asr_output_text.split())
            except:
                wer_score = 999.0

        else:
            wer_score = 999.0
        wer_scores.append(wer_score)

        if (row['t_end'] - row['t_start']) > 0.5:

            if run_sid:
                print('Scoring Speaker...')
                sid_file_dict = {"waveform": audio_seg, "sample_rate": seg_Fs}
                this_sid_embedding = inference(sid_file_dict)
                dists = []
                for xx, yy in enumerate(list(range(sid_embed_stack.shape[0]))):
                    dists.append(distance.cosine(sid_embed_stack[xx,:],np.squeeze(this_sid_embedding)))

                sid_clip_1_cosine_dist.append(dists[0])
                sid_clip_2_cosine_dist.append(dists[1])
                sid_clip_3_cosine_dist.append(dists[2])
                sid_clip_4_cosine_dist.append(dists[3])
                sid_clip_5_cosine_dist.append(dists[4])
                sid_clip_avg_cosine_dist.append(dists[5])

                if run_enh:
                    this_enh_sid_embedding = inference(audio_seg_path.replace('.wav','_est1.wav'))
                    enh_dists = []
                    for xx, yy in enumerate(list(range(enh_sid_embeddings_stack.shape[0]))):
                        enh_dists.append(distance.cosine(enh_sid_embeddings_stack[xx,:],np.squeeze(this_enh_sid_embedding)))

                    enh_sid_clip_1_cosine_dist.append(enh_dists[0])
                    enh_sid_clip_2_cosine_dist.append(enh_dists[1])
                    enh_sid_clip_3_cosine_dist.append(enh_dists[2])
                    enh_sid_clip_4_cosine_dist.append(enh_dists[3])
                    enh_sid_clip_5_cosine_dist.append(enh_dists[4])
                    enh_sid_clip_avg_cosine_dist.append(enh_dists[5])

            else:
                sid_clip_1_cosine_dist.append(999.0)
                sid_clip_2_cosine_dist.append(999.0)
                sid_clip_3_cosine_dist.append(999.0)
                sid_clip_4_cosine_dist.append(999.0)
                sid_clip_5_cosine_dist.append(999.0)
                sid_clip_avg_cosine_dist.append(999.0)

                if run_enh:
                    enh_sid_clip_1_cosine_dist.append(999.0)
                    enh_sid_clip_2_cosine_dist.append(999.0)
                    enh_sid_clip_3_cosine_dist.append(999.0)
                    enh_sid_clip_4_cosine_dist.append(999.0)
                    enh_sid_clip_5_cosine_dist.append(999.0)
                    enh_sid_clip_avg_cosine_dist.append(999.0)




            print('Calculating PyLoudnorm LUFs...')
            meter = pyln.Meter(seg_Fs)
            audio_seg_np = torch.squeeze(audio_seg).numpy()
            seg_loudness = meter.integrated_loudness(audio_seg_np)
            LUFs.append(seg_loudness)

            print('Calculating S3QA Score...')
            seg_s3qa_score = get_s3qa_score(audio_seg, seg_Fs, seg_dur_s, seg_hop_s)
            s3qa_score.append(seg_s3qa_score)

            print('Calculating Other Quality Metrics...')
            tas_stoi_hyp, tas_pesq_hyp, tas_si_sdr_hyp = squim_objective_model(audio_seg.to(device))
            tas_mos_hyp = squim_subjective_model(audio_seg.to(device), squim_nmr.to(device))
            tas_stoi.append(tas_stoi_hyp.cpu().detach().numpy()[0])
            tas_pesq.append(tas_pesq_hyp.cpu().detach().numpy()[0])
            tas_si_sdr.append(tas_si_sdr_hyp.cpu().detach().numpy()[0])
            tas_mos.append(tas_mos_hyp.cpu().detach().numpy()[0])

        else:
            sid_clip_1_cosine_dist.append(999.0)
            sid_clip_2_cosine_dist.append(999.0)
            sid_clip_3_cosine_dist.append(999.0)
            sid_clip_4_cosine_dist.append(999.0)
            sid_clip_5_cosine_dist.append(999.0)
            sid_clip_avg_cosine_dist.append(999.0)
            LUFs.append(999.0)
            s3qa_score.append(999.0)
            tas_stoi.append(999.0)
            tas_pesq.append(999.0)
            tas_si_sdr.append(999.0)
            tas_mos.append(999.0)
            if run_enh:
                enh_sid_clip_1_cosine_dist.append(999.0)
                enh_sid_clip_2_cosine_dist.append(999.0)
                enh_sid_clip_3_cosine_dist.append(999.0)
                enh_sid_clip_4_cosine_dist.append(999.0)
                enh_sid_clip_5_cosine_dist.append(999.0)
                enh_sid_clip_avg_cosine_dist.append(999.0)

    if run_enh:
        seg_metadata_df = pd.DataFrame({
            'fpath': this_f,
            'seg_fpath': this_seg_f,
            'seg_num': seg_list,
            'sample_start': this_sample_start,
            'sample_end': this_sample_end,
            't_start': this_t_start,
            't_end ': this_t_end,
            'duration_s': dur,
            'loudness_LUFs': LUFs,
            'vad_mean':vad_prob_mean,
            'vad_median':vad_prob_median,
            'vad_min':vad_min,
            'vad_max': vad_max,
            'trans':trans,
            'trans_nvidia':nvidia_trans,
            'wer':wer_scores,
            'word_count':word_count,
            'speaker_lab':speaker_lab,
            's3qa_score': s3qa_score,
            'tas_stoi': tas_stoi,
            'tas_pesq': tas_pesq,
            'tas_si_sdr': tas_si_sdr,
            'tas_mos': tas_mos,
            'enh_trans':enh_trans,
            'enh_word_count':enh_word_count,
            'sid_clip_1_cosine_dist': sid_clip_1_cosine_dist,
            'sid_clip_2_cosine_dist': sid_clip_2_cosine_dist,
            'sid_clip_3_cosine_dist': sid_clip_3_cosine_dist,
            'sid_clip_4_cosine_dist': sid_clip_4_cosine_dist,
            'sid_clip_5_cosine_dist': sid_clip_5_cosine_dist,
            'sid_clip_avg_cosine_dist': sid_clip_avg_cosine_dist,
            'enh_sid_clip_1_cosine_dist': enh_sid_clip_1_cosine_dist,
            'enh_sid_clip_2_cosine_dist': enh_sid_clip_2_cosine_dist,
            'enh_sid_clip_3_cosine_dist': enh_sid_clip_3_cosine_dist,
            'enh_sid_clip_4_cosine_dist': enh_sid_clip_4_cosine_dist,
            'enh_sid_clip_5_cosine_dist': enh_sid_clip_5_cosine_dist,
            'enh_sid_clip_avg_cosine_dist': enh_sid_clip_avg_cosine_dist,
        })
    else:
        seg_metadata_df = pd.DataFrame({
            'fpath': this_f,
            'seg_fpath': this_seg_f,
            'seg_num': seg_list,
            'sample_start': this_sample_start,
            'sample_end': this_sample_end,
            't_start': this_t_start,
            't_end ': this_t_end,
            'duration_s': dur,
            'loudness_LUFs': LUFs,
            'vad_mean':vad_prob_mean,
            'vad_median':vad_prob_median,
            'vad_min':vad_min,
            'vad_max': vad_max,
            'trans':trans,
            'trans_nvidia':nvidia_trans,
            'wer':wer_scores,
            'word_count':word_count,
            'speaker_lab':speaker_lab,
            's3qa_score': s3qa_score,
            'tas_stoi': tas_stoi,
            'tas_pesq': tas_pesq,
            'tas_si_sdr': tas_si_sdr,
            'tas_mos': tas_mos,
            'sid_clip_1_cosine_dist': sid_clip_1_cosine_dist,
            'sid_clip_2_cosine_dist': sid_clip_2_cosine_dist,
            'sid_clip_3_cosine_dist': sid_clip_3_cosine_dist,
            'sid_clip_4_cosine_dist': sid_clip_4_cosine_dist,
            'sid_clip_5_cosine_dist': sid_clip_5_cosine_dist,
            'sid_clip_avg_cosine_dist': sid_clip_avg_cosine_dist,
        })

    seg_metadata_df.to_csv(this_meta_out, index = True, header = True, mode = 'w')


    print('done! ', str(f) )

# nohup python bcm_audio_pipeline_starterkit.py 0 > lounge_log.txt 2>&1 &
# nohup python bcm_audio_pipeline_starterkit.py 1 > sleep_log.txt 2>&1 &
