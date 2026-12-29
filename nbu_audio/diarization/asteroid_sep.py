import os
import soundfile as sf

import torch
from asteroid import ConvTasNet
import sys
from asteroid.dsp.overlap_add import LambdaOverlapAdd
import torchaudio

# ckpt_path = '/Users/oggmw1/Desktop/bcm/wayne/asteroid_models/ConvTasNet_enh_single_mo_mk0/exp/train_convtasnet_c6e0864e/checkpoints/epoch=175-step=372416.ckpt'
# checkpoint = torch.load(ckpt_path, map_location=torch.device('cpu'))
# state_dict = {key[6:] : checkpoint['state_dict'][key] for key in checkpoint['state_dict']}
# model = ConvTasNet(n_src=1, sample_rate=16000)
# model.load_state_dict(state_dict)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = ConvTasNet.from_pretrained('JorisCos/ConvTasNet_Libri1Mix_enhsingle_16k')
model.to(device)

fx = sys.argv[1]

file_name_no_ext, ext = os.path.splitext(fx)

continuous_nnet = LambdaOverlapAdd(
		nnet=model,  # function to apply to each segment.
		n_src=1,  # number of sources in the output of nnet
		# window_size=int(16000 * 60 * 30),  # Size of segmenting window
		window_size=int(16000 * 4),  # Size of segmenting window
        hop_size=None,  # segmentation hop size
		window="hann",  # Type of the window (see scipy.signal.get_window
		reorder_chunks=True,  # Whether to reorder each consecutive segment.
		enable_grad=False,  # Set gradient calculation on of off (see torch.set_grad_enabled)
)

wav, fs = torchaudio.load(fx)
wav = torch.unsqueeze(wav, dim=0)
assert fs == 16000


continuous_nnet.to(device)
wav = wav.to(device)
out_wavs_gpu = continuous_nnet.forward(wav)
out_wavs_gpu = out_wavs_gpu / torch.max(torch.abs(out_wavs_gpu))
out_wavs_gpu = torch.squeeze(out_wavs_gpu, dim=0).cpu()

out_path = os.path.join(fx.replace(ext,'_enh.wav'))
torchaudio.save(out_path, out_wavs_gpu, fs)
