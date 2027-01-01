"""Cardio CT service: slice validation -> sigmoid -> thresholded heart mask.

Registered into the shared SessionManager under "ct:cardio_ct" so the global
LRU cap spans ecg + echo + sound + ct sessions. Fail-closed when weights absent.
Weights origin: SYNTHETIC_PIPELINE_VERIFICATION_BASELINE (pipeline verification
only, not clinically validated).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from cardioai.runtime.session_manager import SessionManager, default_session_manager

from .runner import CardioCTRunner

EXPECTED_SHAPE = (1, 1, 128, 128)
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "models" / "ct" / "cardio_ct_manifest.json"
DEFAULT_MODEL_DIR = ROOT / "models" / "ct"
SESSION_KEY = "ct:cardio_ct"
USAGE_NOTICE = "SYNTHETIC_PIPELINE_VERIFICATION_BASELINE"
DEFAULT_THRESHOLD = 0.5


class RunnerProtocol(Protocol):
    @property
    def is_loaded(self) -> bool: ...

    def predict(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path).read_text(encoding="utf-8")))


def validate_ct_slice(arr: np.ndarray) -> np.ndarray:
    """Accept (1,1,128,128) | (128,128) | (1,128,128) -> (1,1,128,128)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.shape == EXPECTED_SHAPE:
        return a
    if a.shape == (128, 128):
        return a[np.newaxis, np.newaxis, :, :]
    if a.shape == (1, 128, 128):
        return a[np.newaxis, :, :, :]
    raise ValueError(
        f"invalid ct_slice shape {a.shape}; expected {EXPECTED_SHAPE}, (128,128) or (1,128,128)"
    )


def _validate_threshold(value: float) -> float:
    t = float(value)
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"threshold must be within [0, 1], got {t}")
    return t


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return cast(np.ndarray, out)


class CTService:
    def __init__(
        self,
        runner: RunnerProtocol | None = None,
        *,
        manifest_path: Path = DEFAULT_MANIFEST,
        model_dir: Path = DEFAULT_MODEL_DIR,
        session_manager: SessionManager | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self._manifest_path = Path(manifest_path)
        self._model_dir = Path(model_dir)
        self._session_manager = session_manager or default_session_manager
        self._threshold = _validate_threshold(threshold)
        self._runner: RunnerProtocol | None = None
        if runner is not None:
            self._runner = runner
            self._session_manager.register(SESSION_KEY, runner)

    def _get_runner(self) -> RunnerProtocol:
        if self._runner is None:
            manifest = load_manifest(self._manifest_path)
            fname = str(manifest["onnx_file"])
            built: RunnerProtocol = CardioCTRunner(
                self._model_dir / fname,
                manifest_path=self._manifest_path,
                require_sha256=True,
            )
            self._runner = built
            self._session_manager.register(SESSION_KEY, built)
        return self._runner

    def loaded_count(self) -> int:
        if self._runner is not None and bool(getattr(self._runner, "is_loaded", False)):
            return 1
        return 0

    def unload_all(self) -> list[str]:
        released: list[str] = []
        if self._session_manager.unload(SESSION_KEY):
            released.append(SESSION_KEY)
        if self._runner is not None:
            for hook in ("unload", "release"):
                fn = getattr(self._runner, hook, None)
                if callable(fn):
                    fn()
                    break
            if not released and bool(getattr(self._runner, "is_loaded", False)):
                released.append(SESSION_KEY)
        self._runner = None
        return released

    def status(self) -> dict[str, Any]:
        manifest = load_manifest(self._manifest_path)
        return {
            "engine": manifest.get("engine"),
            "model_name": manifest.get("model_name"),
            "weights_origin": manifest.get("weights_origin"),
            "runner_loaded": self.loaded_count() > 0,
            "session_key": SESSION_KEY,
        }

    def analyze(
        self, ct_slice: np.ndarray, threshold: float | None = None
    ) -> dict[str, Any]:
        manifest = load_manifest(self._manifest_path)
        tensor = validate_ct_slice(ct_slice)
        effective = (
            self._threshold if threshold is None else _validate_threshold(threshold)
        )
        result: dict[str, Any] = {
            "status": "ok",
            "model_version": manifest.get("schema_version"),
            "input_shape": list(tensor.shape),
            "threshold": effective,
            "usage_notice": USAGE_NOTICE,
        }
        t0 = time.perf_counter()
        try:
            outputs = self._get_runner().predict(tensor)
        except (FileNotFoundError, RuntimeError) as exc:
            result["status"] = "model_unavailable"
            result["error"] = str(exc)
            result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return result
        result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        probs = _sigmoid(outputs["mask_logits"])
        mask = probs >= effective
        heart_pixel_count = int(np.count_nonzero(mask))
        total_pixels = int(mask.size)
        result["heart_pixel_count"] = heart_pixel_count
        result["total_pixels"] = total_pixels
        result["heart_area_ratio"] = (
            heart_pixel_count / total_pixels if total_pixels else 0.0
        )
        return result
