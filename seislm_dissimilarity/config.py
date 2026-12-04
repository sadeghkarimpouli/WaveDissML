"""All settings of the workflow in one place.

Edit this file (or override single values in the notebooks) to adapt the
workflow to another station, checkpoint or parameter choice.
"""

import os
from pathlib import Path

import pandas as pd

# ============================================================
# Paths
# ============================================================
REPO_ROOT = Path(__file__).resolve().parents[1]

STATION = "SRT"

# One file per component, e.g. SRT_event_20190705_201911_HHZ.npy
WAVEFORM_DIR = REPO_ROOT / "data" / "waveforms" / STATION

# Single component shipped with the repository (used by notebook 01).
EXAMPLE_FILE = REPO_ROOT / "data" / "example" / "SRT_event_20181001_043732_HHZ.npy"

FEATURE_DIR = REPO_ROOT / "data" / "features"
RESULT_DIR = REPO_ROOT / "results"
FIGURE_DIR = REPO_ROOT / "figures"

# ============================================================
# Waveforms
# ============================================================
# SeisLM input order is always Z, N, E. An event may come with either
# complete component set; the first complete one in this list is used.
COMPONENT_SETS = [
    ["EHZ", "EH1", "EH2"],
    ["HHZ", "HHN", "HHE"],
]
SAMPLING_RATE = 100.0  # Hz
EXPECTED_N_SAMPLES = 3000  # 30 s at 100 Hz

# Times in the file names are the S-arrival time in fixed UTC-7.
# (POSIX convention: the sign of "Etc/GMT+7" is reversed.)
FILENAME_TIMEZONE = "Etc/GMT+7"

# Position of the S arrival inside the 30 s window, in seconds.
# Only used to draw a marker on waveform plots. None = no marker.
S_ARRIVAL_OFFSET_SECONDS = None

# ============================================================
# Waveform preprocessing (applied to every event before SeisLM)
# ============================================================
# Linear detrend -> mean removal -> high-pass filter.
# Set PREPROCESS_WAVEFORMS = False if the files on disk are already
# preprocessed in this way.
PREPROCESS_WAVEFORMS = False
HIGHPASS_HZ = 0.5          # corner frequency in Hz; None skips the filter
HIGHPASS_ORDER = 4         # Butterworth order
HIGHPASS_ZERO_PHASE = True  # forward-backward filtering (no phase shift)

# ============================================================
# SeisLM feature extraction
# ============================================================
# The pretrained SeisLM model is NOT part of this repository. It is
# downloaded once from the Hugging Face Hub and kept in the local Hugging
# Face cache (~/.cache/huggingface, or the folder set by HF_HOME).
#   Code   : https://github.com/liutianlin0121/seisLM
#   Weights: https://huggingface.co/ltlltl2006/seislm-large
SEISLM_MODEL_ID = os.environ.get("SEISLM_MODEL_ID", "ltlltl2006/seislm-large")

# Model-repository commit, pinned so that everyone gets the same weights.
SEISLM_REVISION = os.environ.get(
    "SEISLM_REVISION", "3ad2a723faeded0ca45b555c9c0ea8823affcc4f"
)

# Optional: path to a local Lightning checkpoint (.ckpt) of SeisLM. If the
# environment variable SEISLM_CHECKPOINT is set, that file is used instead
# of the Hugging Face model (needs the seisLM GitHub code installed).
SEISLM_CHECKPOINT = os.environ.get("SEISLM_CHECKPOINT") or None

# Amplitude normalization applied before SeisLM:
#   "peak"   - one factor for all three components, absolute peak of the
#              event scaled to NORMALIZATION_PEAK
#   "zscore" - every component demeaned and divided by its standard
#              deviation (the preprocessing given on the SeisLM model card)
NORMALIZATION = "peak"
NORMALIZATION_PEAK = 20000.0

BATCH_SIZE = 16

# Optional: overwrite the first PRE_S_SECONDS of every waveform with the
# same portion of the baseline waveform (first event in time), so that
# all inputs share the P-to-S part and differ only in the coda.
REPLACE_PRE_S_WITH_BASELINE = True
PRE_S_SECONDS = 12.0

# ============================================================
# Dissimilarity
# ============================================================
# 2019-07-05 20:19:53 PDT = 2019-07-06 03:19:53 UTC (Mw 7.1 Ridgecrest)
MAINSHOCK_UTC = pd.Timestamp("2019-07-06 03:19:53", tz="UTC")
MAINSHOCK_LABEL = "2019 $M_W$ 7.1"

# Drop the first N events (in time) before anything else is computed.
SKIP_FIRST_N_EVENTS = 20

# Optional time selection (UTC). None keeps the complete record.
START_TIME = None
END_TIME = None
KEEP_ONLY_BEFORE_MAINSHOCK = False

# Per-dimension feature scaling: "minmax", "standard" or "none".
FEATURE_SCALING = "minmax"

# Baseline = mean feature vector of the first BASELINE_N retained events.
BASELINE_N = 20

# Divide the Euclidean distance by sqrt(feature dimension).
NORMALIZE_DISTANCE_BY_DIMENSION = False

# Shift the curve so that the smallest dissimilarity is zero.
SHIFT_MINIMUM_TO_ZERO = True

# Moving average: an integer is a number of events, a string such as
# "1D" is a time window.
MOVING_AVERAGE_WINDOW = 50
MOVING_AVERAGE_MIN_PERIODS = 1

# Daily curve (resampled moving average).
DAILY_FREQUENCY = "1D"
NORMALIZE_DAILY_CURVE = True
DAILY_SMOOTHING_DAYS = 7  # None disables the extra smoothing

# ============================================================
# Plots
# ============================================================
ZOOM_DAYS_BEFORE_MAINSHOCK = 7
SAVE_DPI = 250
