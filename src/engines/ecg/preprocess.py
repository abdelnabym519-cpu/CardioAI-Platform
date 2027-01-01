"""ECGFounder preprocessing (independently implemented).

Verified upstream math (PKUDigitalHealth/ECGFounder, dataset.py/util.py, MIT):
- Bandpass: 50 Hz iirnotch (Q=30) via filtfilt, Butterworth order 4 at
  0.67-40 Hz via filtfilt, median-filter baseline removal (kernel int(0.4*fs)+1, odd).
- Resample: linear interpolation to 500 Hz (upstream helper; note upstream
  discards its resampled output in __getitem__ — a bug we do NOT reproduce).
- Z-score: GLOBAL over the whole (leads x samples) array:
  (x - mean(x)) / (std(x) + 1e-8). Not per-lead.

Our `cleaned_signal` stops before z-score (HRV/NeuroKit use); `model_tensor`
applies the exact upstream chain including the global z-score.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
from scipy import signal as sp_signal

LEAD_ORDER_12: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
LEAD_1: tuple[str, ...] = ("I",)
TARGET_FS_HZ = 500
WINDOW_SECONDS = 10
N_SAMPLES = TARGET_FS_HZ * WINDOW_SECONDS  # 5000
Z_EPS = 1e-8


LeadOrder = Literal["heedb_ptbxl", "mimic_iv_ecg"]


@dataclass(frozen=True)
class PreprocessConfig:
    lead_order: LeadOrder = "heedb_ptbxl"
    target_fs_hz: int = TARGET_FS_HZ
    window_seconds: int = WINDOW_SECONDS
    notch_hz: float | None = 50.0  # configurable: 60.0 (e.g. MIMIC-IV-ECG) or None=off
    notch_q: float = 30.0  # upstream iirnotch Q


@dataclass(frozen=True)
class PreprocessedECG:
    cleaned_signal: np.ndarray  # (n_leads, n_samples) @ original fs, NOT z-scored
    model_tensor: np.ndarray  # (1, n_leads, 5000) float32, global z-score applied
    sampling_rate_hz: float  # original input rate
    duration_seconds: float
    lead_names: tuple[str, ...]
    notch_hz: float | None
    warnings: tuple[str, ...] = field(default_factory=tuple)


def validate_signal(signal: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"signal must be 2D (n_leads, n_samples), got shape {arr.shape}")
    if arr.shape[0] not in (1, 12):
        raise ValueError(f"channel count must be 12 or 1, got {arr.shape[0]}")
    if arr.shape[1] < 1:
        raise ValueError("signal has no samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError("signal contains NaN or Inf values")
    if sampling_rate_hz <= 0:
        raise ValueError(f"sampling_rate_hz must be positive, got {sampling_rate_hz}")
    return arr


def lead_names_for(n_leads: int) -> tuple[str, ...]:
    return LEAD_ORDER_12 if n_leads == 12 else LEAD_1


def _bandpass_clean(x: np.ndarray, fs: float, notch_hz: float | None, notch_q: float) -> np.ndarray:
    """Upstream filter chain (notch -> Butterworth 0.67-40 Hz -> median baseline)."""
    out: np.ndarray = x.copy()
    if notch_hz is not None:
        if fs <= 2 * notch_hz:
            raise ValueError(f"sampling rate {fs} Hz too low for {notch_hz} Hz notch")
        b, a = sp_signal.iirnotch(notch_hz, notch_q, fs)
        out = np.asarray(sp_signal.filtfilt(b, a, out, axis=1), dtype=np.float64)
    hi = min(40.0, 0.45 * fs)
    lo = 0.67
    if hi <= lo:
        raise ValueError(f"sampling rate {fs} Hz too low for 0.67-40 Hz bandpass")
    sos = sp_signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    out = np.asarray(sp_signal.sosfiltfilt(sos, out, axis=1), dtype=np.float64)
    kernel = int(0.4 * fs) + 1
    if kernel % 2 == 0:
        kernel += 1
    kernel = min(kernel, out.shape[1] if out.shape[1] % 2 == 1 else out.shape[1] - 1)
    if kernel >= 3:
        baseline: np.ndarray = sp_signal.medfilt(out, kernel_size=(1, kernel))
        out = out - baseline
    return out


def _resample_to(x: np.ndarray, fs_in: float, fs_out: int, n_out: int) -> np.ndarray:
    """Linear resample to exactly n_out samples (upstream interp1d approach)."""
    if x.shape[1] == n_out and np.isclose(fs_in, fs_out):
        return x.copy()
    x_old = np.linspace(0.0, x.shape[1] / fs_in, num=x.shape[1], endpoint=True)
    x_new = np.linspace(0.0, x.shape[1] / fs_in, num=n_out, endpoint=True)
    out = np.empty((x.shape[0], n_out), dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = np.interp(x_new, x_old, x[i])
    return out


def global_zscore(x: np.ndarray) -> np.ndarray:
    """Exact upstream math: global mean/std over the whole array, eps=1e-8."""
    return cast(np.ndarray, (x - np.mean(x)) / (np.std(x) + Z_EPS))


def preprocess(
    signal: np.ndarray,
    sampling_rate_hz: float,
    config: PreprocessConfig | None = None,
) -> PreprocessedECG:
    cfg = config or PreprocessConfig()
    arr = validate_signal(signal, sampling_rate_hz)
    n_leads = arr.shape[0]
    if cfg.lead_order == "mimic_iv_ecg" and n_leads == 12:
        # MIMIC-IV-ECG stores aVF before aVL; swap channels 4/5 -> HEEDB order.
        arr = arr[[0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11], :]
    cleaned = _bandpass_clean(arr, float(sampling_rate_hz), cfg.notch_hz, cfg.notch_q)
    n_out = int(cfg.target_fs_hz * cfg.window_seconds)
    resampled = _resample_to(cleaned, float(sampling_rate_hz), cfg.target_fs_hz, n_out)
    tensor = global_zscore(resampled).astype(np.float32)[np.newaxis, :, :]
    return PreprocessedECG(
        cleaned_signal=cleaned,
        model_tensor=tensor,
        sampling_rate_hz=float(sampling_rate_hz),
        duration_seconds=arr.shape[1] / float(sampling_rate_hz),
        lead_names=lead_names_for(n_leads),
        notch_hz=cfg.notch_hz,
        warnings=(),
    )


def iter_windows(
    signal: np.ndarray,
    sampling_rate_hz: float,
    window_seconds: float = 10.0,
    step_seconds: float | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (start_index, window_view) for streaming long recordings.

    Windows are views (no copy) so a long Holter recording is never forced
    entirely into RAM by this helper beyond the caller's own array.
    """
    arr = np.asarray(signal)
    if arr.ndim != 2:
        raise ValueError(f"signal must be 2D (n_leads, n_samples), got {arr.shape}")
    win = int(window_seconds * sampling_rate_hz)
    step = int((step_seconds if step_seconds is not None else window_seconds) * sampling_rate_hz)
    if win < 1 or step < 1:
        raise ValueError("window/step must be >= 1 sample")
    n = arr.shape[1]
    start = 0
    while start + win <= n:
        yield start, arr[:, start : start + win]
        start += step
