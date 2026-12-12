"""Shared constants: remote paths, split definitions, feature configuration.

All paths are the ones fixed on the Guizhou supercomputer (see the project
brief).  Nothing here is machine-local: the module is import-safe from any
working directory.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------- data roots
HPC_HOME = "/hpc_stor03/sjtu_home/xiangrui.wang"
PROJECT = os.path.join(HPC_HOME, "sensevoice-stream")

#: timestamp-v1 JSON directory (one JSON per LibriSpeech subset)
TIMESTAMP_JSON_DIR = os.path.join(HPC_HOME, "librispeech-word-timestamps-v1", "json")
#: root of the original LibriSpeech FLAC tree
AUDIO_ROOT = os.path.join(HPC_HOME, "datasets", "librispeech", "LibriSpeech")

#: pretrained SenseVoiceSmall checkpoint directory
MODEL_DIR = os.path.join(PROJECT, "models", "SenseVoiceSmall")
MODEL_PT = os.path.join(MODEL_DIR, "model.pt")
MODEL_CONFIG = os.path.join(MODEL_DIR, "config.yaml")
MODEL_CMVN = os.path.join(MODEL_DIR, "am.mvn")
MODEL_TOKENS = os.path.join(MODEL_DIR, "tokens.json")
MODEL_BPE = os.path.join(MODEL_DIR, "chn_jpn_yue_eng_ko_spectok.bpe.model")

#: agent-A owned working directories
DATA_DIR = os.path.join(PROJECT, "data")
FEATURE_DIR = os.path.join(PROJECT, "features")
SHARED_DIR = os.path.join(PROJECT, "shared")
ALIGN_DIR = os.path.join(SHARED_DIR, "align")

# ------------------------------------------------------------------- splits
#: the three training subsets -> used for training
TRAIN_SUBSETS = ("train-clean-100", "train-clean-360", "train-other-500")
#: the two dev subsets -> used for validation
DEV_SUBSETS = ("dev-clean", "dev-other")
#: the two test subsets -> held out for final evaluation
TEST_SUBSETS = ("test-clean", "test-other")

SPLITS = {"train": TRAIN_SUBSETS, "dev": DEV_SUBSETS, "test": TEST_SUBSETS}

#: expected utterance counts (verified by build_manifest.py)
EXPECTED_COUNTS = {
    "train-clean-100": 28539,
    "train-clean-360": 104014,
    "train-other-500": 148688,
    "dev-clean": 2703,
    "dev-other": 2864,
    "test-clean": 2620,
    "test-other": 2939,
}
EXPECTED_TRAIN_TOTAL = 281241

# ---------------------------------------------------------- feature extractor
#: verified against models/SenseVoiceSmall/config.yaml -> frontend_conf and
#: against funasr.frontends.wav_frontend.WavFrontend.
SAMPLE_RATE = 16000
FRAME_LENGTH_MS = 25.0          # config.yaml frontend_conf.frame_length
FRAME_SHIFT_MS = 10.0           # config.yaml frontend_conf.frame_shift
N_MELS = 80                     # config.yaml frontend_conf.n_mels
WINDOW_TYPE = "hamming"         # config.yaml frontend_conf.window
LFR_M = 7                       # config.yaml frontend_conf.lfr_m
LFR_N = 6                       # config.yaml frontend_conf.lfr_n

#: 25 ms @ 16 kHz, and 10 ms @ 16 kHz, exactly as int() in WavFrontendOnline
FRAME_LEN = int(FRAME_LENGTH_MS * SAMPLE_RATE / 1000)     # 400 samples
FRAME_SHIFT = int(FRAME_SHIFT_MS * SAMPLE_RATE / 1000)    # 160 samples

#: WavFrontend scales the [-1, 1] waveform to int16 range before fbank.
WAVE_SCALE = 1 << 15

#: feature dimension produced by the frontend (n_mels * lfr_m)
FEAT_DIM = N_MELS * LFR_M       # 560, matches am.mvn <Splice> 560

#: number of leading fbank frames padded on the left by apply_lfr
LFR_LEFT_PAD = (LFR_M - 1) // 2  # 3

#: CTC blank id of the pretrained model (model.py: blank_id: int = 0)
CTC_BLANK_ID = 0
