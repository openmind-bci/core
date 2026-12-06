"""Preprocessing shared by offline training and the online decoder."""

from openmind_core.preprocessing.artifacts import REJECT_PTP_UV, amplitude_mask
from openmind_core.preprocessing.bandpower import (
    BANDS,
    BandPowerConfig,
    BandPowerEstimator,
    BandPowerFrame,
    band_power,
    channel_ok,
)
from openmind_core.preprocessing.blink import (
    BlinkConfig,
    DoubleBlinkDetector,
    detect_double_blinks,
)
from openmind_core.preprocessing.filters import FilterConfig, StreamFilter, filter_continuous
from openmind_core.preprocessing.jaw import (
    JawClenchDetector,
    JawConfig,
    calibrate_min_peak_db,
    detect_double_clenches,
    measure_clench_peaks,
)
from openmind_core.preprocessing.windows import (
    EPOCH_OFFSET_S,
    STEP_S,
    WINDOW_S,
    SlidingWindow,
    epochs_at,
    window_ends,
)

__all__ = [
    "BANDS",
    "EPOCH_OFFSET_S",
    "REJECT_PTP_UV",
    "STEP_S",
    "WINDOW_S",
    "BandPowerConfig",
    "BandPowerEstimator",
    "BandPowerFrame",
    "BlinkConfig",
    "DoubleBlinkDetector",
    "FilterConfig",
    "JawClenchDetector",
    "JawConfig",
    "SlidingWindow",
    "StreamFilter",
    "amplitude_mask",
    "band_power",
    "calibrate_min_peak_db",
    "channel_ok",
    "detect_double_blinks",
    "detect_double_clenches",
    "epochs_at",
    "filter_continuous",
    "measure_clench_peaks",
    "window_ends",
]
