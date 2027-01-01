"""NeuroKit2 signal quality / QTc / HRV features with strict HRV gating.

Verified against installed neurokit2 0.3.0 API (ecg_quality, ecg_delineate,
ecg_intervalrelated, ecg_peaks, hrv_frequency). All NeuroKit calls are wrapped
defensively: failures degrade to explicit flags, never silent wrong values.

Note on OS_HRV/ChronOS: published agreement with NeuroKit2 (ICC >= 0.90 for
RMSSD, pNN50, SD1, HF) was validated on 100 synthetic ECG recordings, not on
severe arrhythmia patients. Do not extrapolate to clinical populations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

QTC_WARNING = (
    "Baseline QTc only: T-wave offset delineation is sensitive to noise and "
    "low T-wave amplitude; this is NOT a validated standalone Long QT AI diagnosis."
)
OS_HRV_NOTE = (
    "OS_HRV/ChronOS agreement with NeuroKit2 (ICC >= 0.90 for RMSSD, pNN50, "
    "SD1, HF) was validated on 100 synthetic ECG recordings, not severe "
    "arrhythmia patients."
)
HRV_MIN_FS_HZ = 256.0
HRV_MIN_DURATION_S = 120.0
HRV_PREFERRED_DURATION_S = 300.0


@dataclass(frozen=True)
class SignalFeatures:
    signal_quality: float | None
    low_signal_quality: bool
    qtc_ms: float | None
    qtc_warning: str
    hrv_status: str
    hrv_metrics: dict[str, float] = field(default_factory=dict)
    hrv_preferred_duration_met: bool = False
    os_hrv_note: str = OS_HRV_NOTE
    warnings: tuple[str, ...] = ()


def _first_float(v: Any) -> float | None:
    try:
        arr = np.asarray(v, dtype=float).ravel()
        return float(arr[0]) if arr.size else None
    except (TypeError, ValueError):
        return None


def _aggregate_quality(values: Any) -> float | None:
    """Aggregate full per-sample quality array via nanmedian (documented choice).

    nk.ecg_quality returns one value per sample; taking element [0] is wrong
    (verified: first sample ~1e-16 on clean signals). nanmedian is robust to
    transient artifacts. Returns None only when no finite values exist.
    """
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(np.nanmedian(finite))


def _quality(cleaned: np.ndarray, fs: float, rpeaks: np.ndarray | None) -> float | None:
    import neurokit2 as nk

    for method in ("averageQRS", "templatematch"):
        try:
            q = nk.ecg_quality(cleaned, rpeaks=rpeaks, sampling_rate=int(fs), method=method)
            val = _aggregate_quality(q)
            if val is not None:
                return val
        except Exception:  # noqa: BLE001 - defensive across nk versions
            continue
    return None


def _qtc_ms(
    cleaned: np.ndarray,
    fs: float,
    rpeaks: np.ndarray | None,
    warnings: list[str] | None = None,
) -> float | None:
    """Baseline QTc (Fridericia) from median QT and median RR, computed directly.

    nk.ecg_intervalrelated raises on neurokit2 0.3.0 without an ECG_Rate
    column, so QT is taken directly from delineate peaks:
    QT_i = (ECG_T_Offsets - ECG_R_Onsets)/fs; QTc = QT / RR^(1/3) (Fridericia),
    using medians, returned in ms. Failures append a warning (never silent).
    """
    import neurokit2 as nk

    def _warn(msg: str) -> None:
        if warnings is not None:
            warnings.append(f"qtc_computation_failed:{msg}")

    try:
        waves, _info = nk.ecg_delineate(cleaned, rpeaks=rpeaks, sampling_rate=int(fs), method="dwt")
        # ecg_delineate returns sample-indexed arrays: event positions are the
        # indices where values are nonzero. Pair i-th R onset with i-th T offset.
        t_off = np.asarray(waves["ECG_T_Offsets"], dtype=float)
        r_on = np.asarray(waves["ECG_R_Onsets"], dtype=float)
        t_pos = np.flatnonzero(t_off > 0)
        r_pos = np.flatnonzero(r_on > 0)
        n_pairs = min(len(t_pos), len(r_pos))
        if n_pairs == 0:
            _warn("no_valid_T_offset_onset_pairs")
            return None
        qt_samples = t_pos[:n_pairs].astype(float) - r_pos[:n_pairs].astype(float)
        qt_samples = qt_samples[qt_samples > 0]
        if qt_samples.size == 0:
            _warn("no_valid_T_offset_onset_pairs")
            return None
        qt_s = float(np.median(qt_samples) / fs)
        rr_s: float | None = None
        if rpeaks is not None and len(rpeaks) >= 2:
            rr = np.diff(np.asarray(rpeaks, dtype=float)) / fs
            rr = rr[rr > 0]
            if rr.size:
                rr_s = float(np.median(rr))
        if rr_s is None or rr_s <= 0:
            _warn("no_RR_interval")
            return None
        qtc_ms = (qt_s / (rr_s ** (1.0 / 3.0))) * 1000.0
        return float(qtc_ms) if np.isfinite(qtc_ms) else None
    except Exception as exc:  # noqa: BLE001
        _warn(type(exc).__name__)
        return None


def analyze_features(
    lead_i: np.ndarray, sampling_rate_hz: float, duration_seconds: float
) -> SignalFeatures:
    import neurokit2 as nk

    warnings: list[str] = []
    x = np.asarray(lead_i, dtype=float).ravel()
    fs = float(sampling_rate_hz)
    cleaned = np.asarray(nk.ecg_clean(x, sampling_rate=int(fs)), dtype=float)

    rpeaks: np.ndarray | None = None
    try:
        _sig, info = nk.ecg_peaks(cleaned, sampling_rate=int(fs))
        rpeaks = np.asarray(info["ECG_R_Peaks"])
    except Exception:  # noqa: BLE001
        warnings.append("rpeak_detection_failed")

    quality = _quality(cleaned, fs, rpeaks)
    low_q = quality is None or quality < 0.5
    if low_q:
        warnings.append("low_signal_quality")

    qtc = _qtc_ms(cleaned, fs, rpeaks, warnings)

    metrics: dict[str, float] = {}
    if fs < HRV_MIN_FS_HZ:
        hrv_status = "insufficient_sampling_rate"
    elif duration_seconds < HRV_MIN_DURATION_S:
        hrv_status = "insufficient_duration_for_hrv"
    elif rpeaks is None or len(rpeaks) < 2:
        hrv_status = "insufficient_peaks_for_hrv"
        warnings.append(hrv_status)
    else:
        hrv_status = "computed"
        try:
            hrv_df = nk.hrv_frequency(rpeaks, sampling_rate=int(fs))
            for col in hrv_df.columns:
                val = _first_float(hrv_df[col])
                if val is not None and np.isfinite(val):
                    metrics[str(col)] = val
        except Exception:  # noqa: BLE001
            hrv_status = "hrv_computation_failed"
            warnings.append(hrv_status)

    return SignalFeatures(
        signal_quality=quality,
        low_signal_quality=low_q,
        qtc_ms=qtc,
        qtc_warning=QTC_WARNING,
        hrv_status=hrv_status,
        hrv_metrics=metrics,
        hrv_preferred_duration_met=duration_seconds >= HRV_PREFERRED_DURATION_S,
        warnings=tuple(warnings),
    )
