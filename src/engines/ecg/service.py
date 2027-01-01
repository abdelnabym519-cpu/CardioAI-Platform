"""Cardio ECG analysis service: preprocess -> ONNX -> features -> CLBBB gate.

Fail-closed labeling: sigmoid probabilities are keyed by label NAME only when
the manifest label ordering is verified; otherwise index-keyed raw scores are
returned with labels_verified=False so nothing is mislabeled.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from cardioai.runtime.session_manager import SessionManager, default_session_manager

from .clbbb_gate import apply_gate
from .features_nk_hrv import analyze_features
from .preprocess import PreprocessConfig, preprocess
from .runner_onnx import ECGFounderRunner

CLINICAL_DISCLAIMER = (
    "Clinical decision support only -- not an independent medical diagnosis. "
    "Subject to SaMD regulatory requirements (FDA January 2026 CDS guidance; "
    "EU MDR Rule 11)."
)
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "models" / "ecg" / "ecgfounder_manifest.json"
DEFAULT_MODEL_DIR = ROOT / "models" / "ecg"


class RunnerProtocol(Protocol):
    @property
    def is_loaded(self) -> bool: ...

    def predict(self, tensor: np.ndarray) -> np.ndarray: ...


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path).read_text(encoding="utf-8")))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid (no overflow for large negative logits)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


class ECGService:
    def __init__(
        self,
        runner: RunnerProtocol | None = None,
        *,
        variant: str = "12_lead",
        manifest_path: Path = DEFAULT_MANIFEST,
        model_dir: Path = DEFAULT_MODEL_DIR,
        session_manager: SessionManager | None = None,
    ) -> None:  # noqa: E501
        self._manifest_path = Path(manifest_path)
        self._model_dir = Path(model_dir)
        self._runners: dict[str, RunnerProtocol] = {}
        self._session_manager = session_manager or default_session_manager
        if runner is not None:
            self._runners[variant] = runner
            self._session_manager.register(f"ecg:{variant}", runner)

    def _get_runner(self, variant: str) -> RunnerProtocol:
        if variant not in self._runners:
            manifest = load_manifest(self._manifest_path)
            fname = manifest["variants"][variant]["onnx_file"]
            built = ECGFounderRunner(
                self._model_dir / fname,
                manifest_path=self._manifest_path,
                variant=variant,
                require_sha256=True,
            )
            self._runners[variant] = built
            self._session_manager.register(f"ecg:{variant}", built)
        return self._runners[variant]

    def loaded_count(self) -> int:
        """Number of variant runners with a live ONNX session."""
        return sum(1 for r in self._runners.values() if bool(getattr(r, "is_loaded", False)))

    def unload_all(self) -> list[str]:
        """Release every loaded ECG runner session; returns released keys."""
        loaded_keys = [
            f"ecg:{k}" for k, r in self._runners.items() if bool(getattr(r, "is_loaded", False))
        ]
        released = self._session_manager.unload_all()
        # Any service runner not tracked by the manager (defensive): unload it too.
        for key, runner in list(self._runners.items()):
            self._session_manager.unload(f"ecg:{key}")
            for hook in ("unload", "release"):
                fn = getattr(runner, hook, None)
                if callable(fn):
                    fn()
                    break
        self._runners.clear()
        return released if released else loaded_keys

    def status(self) -> dict[str, Any]:
        manifest = load_manifest(self._manifest_path)
        labels = manifest.get("label_indices", {})
        return {
            "engine": manifest.get("engine"),
            "model_name": manifest.get("model_name"),
            "model_version": manifest.get("schema_version"),
            "labels_verified": labels.get("clbbb") is not None,
            "variants": sorted(manifest.get("variants", {}).keys()),
            "runner_loaded": self.loaded_count() > 0,
            "runners_loaded_count": self.loaded_count(),
            "clinical_disclaimer": CLINICAL_DISCLAIMER,
        }

    def analyze(
        self,
        signal: np.ndarray,
        sampling_rate_hz: float,
        *,
        variant: str = "12_lead",
        ecg_age_years: float | None = None,
        qrs_duration_ms: float | None = None,
        clbbb_threshold: float = 0.3,  # calibrated PTB-XL folds 9+10 (see manifest)
        config: PreprocessConfig | None = None,
    ) -> dict[str, Any]:
        arr_in = np.asarray(signal)
        if arr_in.ndim != 2:
            raise ValueError(f"signal must be 2D (n_leads, n_samples), got shape {arr_in.shape}")
        expected_leads = 12 if variant == "12_lead" else 1
        if arr_in.shape[0] != expected_leads:
            raise ValueError(
                f"variant {variant!r} requires {expected_leads} lead(s), got {arr_in.shape[0]}"
            )
        manifest = load_manifest(self._manifest_path)
        label_block = manifest.get("label_indices", {})
        label_names = label_block.get("labels_150")
        labels_verified = (
            label_block.get("clbbb") is not None
            and isinstance(label_names, list)
            and len(label_names) == 150
        )
        pre = preprocess(signal, sampling_rate_hz, config)
        warnings: list[str] = list(pre.warnings)

        result: dict[str, Any] = {
            "status": "ok",
            "model_version": manifest.get("schema_version"),
            "labels_verified": labels_verified,
            "lead_names": list(pre.lead_names),
            "notch_hz": pre.notch_hz,
            "clinical_disclaimer": CLINICAL_DISCLAIMER,
        }

        clbbb_prob: float | None = None
        try:
            logits = np.asarray(self._get_runner(variant).predict(pre.model_tensor)).ravel()
            probs = _sigmoid(logits.astype(np.float64))
            if labels_verified:
                names = cast(list[str], label_names)
                result["probabilities"] = {
                    name: float(p) for name, p in zip(names, probs, strict=True)
                }
                clbbb_idx = int(label_block["clbbb"])
                clbbb_prob = float(probs[clbbb_idx])
            else:
                result["raw_scores"] = {str(i): float(p) for i, p in enumerate(probs)}
                result["raw_logits"] = {str(i): float(v) for i, v in enumerate(logits)}
                warnings.append("LABELS_UNVERIFIED_INDEX_KEYED_SCORES")
            if not labels_verified:
                clbbb_prob = None
        except (FileNotFoundError, RuntimeError) as exc:
            result["status"] = "model_unavailable"
            result["error"] = str(exc)
            warnings.append("MODEL_UNAVAILABLE")

        feats = analyze_features(pre.cleaned_signal[0], pre.sampling_rate_hz, pre.duration_seconds)
        result["signal_quality"] = feats.signal_quality
        result["low_signal_quality"] = feats.low_signal_quality
        result["qtc_ms"] = feats.qtc_ms
        result["qtc_warning"] = feats.qtc_warning
        result["hrv_status"] = feats.hrv_status
        result["hrv_metrics"] = feats.hrv_metrics
        result["os_hrv_note"] = feats.os_hrv_note
        warnings.extend(feats.warnings)

        gate = apply_gate(
            ecg_age_years=ecg_age_years,
            clbbb_prob=clbbb_prob,
            clbbb_threshold=clbbb_threshold,
            qrs_duration_ms=qrs_duration_ms,
            clbbb_label_index=manifest.get("label_indices", {}).get("clbbb"),
        )
        result["ecg_age_display"] = gate.ecg_age_display
        result["ecg_age_suppressed"] = gate.ecg_age_suppressed
        if gate.warning_code:
            result["gate_warning_code"] = gate.warning_code
            warnings.append(gate.warning_code)
        result["warnings"] = warnings
        return result
