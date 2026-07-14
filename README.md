
chronic-home Figure:
 - ask Thomas to prepare Repo

NBU data availability Figure:
 - https://github.com/ProvenzaLab/nbu_lfp_preproc/tree/add_psd_computation
 - /scratch/timonmerk/nbu_lfp_preproc/
 - tf plots of each 2026-02-19 visit: plot_for_annotation.py:
 - .png with /scratch/timonmerk/nbu_lfp_preproc/out_figures_concat_single_channel_tight_TRBD001/all_visits_side_by_side_RIGHT_clipped.png; but then also pdf:
 /scratch/timonmerk/nbu_lfp_preproc/out_figures_concat_single_channel_tight/all_visits_side_by_side_RIGHT_clipped.pdf
 - mean psd's each visit:
   /scratch/timonmerk/nbu_lfp_preproc/out_figures_concat_single_channel_tight/avg_psd_non_sleep_by_visit.pdf
   /scratch/timonmerk/nbu_lfp_preproc/plot_avg_psd.py
 - mean power band changes --> Figure Jeff

NBU 9Hz power annotation:
 - /scratch/timonmerk/nbu_lfp_preproc/write_out_events_NBU.py

NBU diarization (repo from Mattson):
 - https://github.com/BCM-Neurosurgery/nbu-audiovisual-pipeline/tree/timon_nbu_run
 - /scratch/timonmerk/nbu-audiovisual-pipeline/audio
 - Figure speech diarization:
   /scratch/timonmerk/nbu-audiovisual-pipeline/audio/sid_clip_avg_cosine_dist_histogram_by_date.pdf
   /scratch/timonmerk/nbu-audiovisual-pipeline/audio/compile_TRBD001_all_visits.py

Speech analysis:
 - https://github.com/ProvenzaLab/whisper-nbu-diarization.git branch diarization_audio_analysis_NBU_casereport
 - /scratch/timonmerk/whisper_nbu
 - Boxplot figure speech features NBU:
   /scratch/timonmerk/whisper_nbu/figures/NBU_audio_features_boxplot_small.pdf
   /scratch/timonmerk/whisper_nbu/analyze_NBU_audio.py

Resting-state NBU anaylsis:
 - https://github.com/ProvenzaLab/whisper-nbu-diarization/tree/diarization_audio_analysis_NBU_casereport
 - /scratch/timonmerk/get_data_NBU/perceptparser
 - PSD resting-states:
    /scratch/timonmerk/get_data_NBU/perceptparser/psd_left_right_2min.pdf
    /scratch/timonmerk/get_data_NBU/perceptparser/case-report-get-resting-state-date/combine_data.py

Impedance analysis longitudinal:
 - /scratch/timonmerk/get_data_NBU/perceptparser/stim_changes

Resting-state NBU decoding:
 - /scratch/timonmerk/get_data_NBU/perceptparser/case-report-decoding-comparison
