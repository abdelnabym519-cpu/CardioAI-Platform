"""Cardio Sounds service: log-mel validation -> softmax murmur/outcome.

Registered into the shared SessionManager under "sound:circor" so the global
LRU cap spans ecg + echo + sound sessions. Fail-closed when weights absent.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from cardioai.runtime.session_manager import SessionManager, default_session_manager

from .runner import CardioSoundRunner

EXPECTED_SHAPE = (1, 1, 64, 310)
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "models" / "sound" / "circor_sound_manifest.json"
DEFAULT_MODEL_DIR = ROOT / "models" / "sound"
SESSION_KEY = "sound:circor"
MURMUR_LABELS = ("Absent", "Present", "Unknown")
OUTCOME_LABELS = ("Normal", "Abnormal")


class RunnerProtocol(Protocol):
    @property
    def is_loaded(self) -> bool: ...

    def predict(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path).read_text(encoding="utf-8")))


def validate_logmel(arr: np.ndarray) -> np.ndarray:
    """Accept (1,1,64,310) | (64,310) | (1,64,310) -> (1,1,64,310)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.shape == EXPECTED_SHAPE:
        return a
    if a.shape == (64, 310):
        return a[np.newaxis, np.newaxis, :, :]
    if a.shape == (1, 64, 310):
        return a[np.newaxis, :, :, :]
    raise ValueError(
        f"invalid logmel shape {a.shape}; expected {EXPECTED_SHAPE}, (64,310) or (1,64,310)"
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return cast(np.ndarray, e / np.sum(e, axis=-1, keepdims=True))


def _head(logits: np.ndarray, labels: tuple[str, ...]) -> dict[str, Any]:
    probs = _softmax(np.asarray(logits, dtype=np.float64).ravel())
    top = int(np.argmax(probs))
    return {
        "probabilities": {label: float(p) for label, p in zip(labels, probs, strict=True)},
        "top_class": labels[top],
        "top_probability": float(probs[top]),
    }


class SoundService:
    def __init__(
        self,
        runner: RunnerProtocol | None = None,
        *,
        manifest_path: Path = DEFAULT_MANIFEST,
        model_dir: Path = DEFAULT_MODEL_DIR,
        session_manager: SessionManager | None = None,
    ) -> None:
        self._manifest_path = Path(manifest_path)
        self._model_dir = Path(model_dir)
        self._session_manager = session_manager or default_session_manager
        self._runner: RunnerProtocol | None = None
        if runner is not None:
            self._runner = runner
            self._session_manager.register(SESSION_KEY, runner)

    def _get_runner(self) -> RunnerProtocol:
        if self._runner is None:
            manifest = load_manifest(self._manifest_path)
            fname = str(manifest["onnx_file"])
            built: RunnerProtocol = CardioSoundRunner(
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
            "dataset_doi": manifest.get("dataset", {}).get("doi"),
            "runner_loaded": self.loaded_count() > 0,
            "session_key": SESSION_KEY,
        }

    def analyze(self, logmel: np.ndarray) -> dict[str, Any]:
        manifest = load_manifest(self._manifest_path)
        tensor = validate_logmel(logmel)
        result: dict[str, Any] = {
            "status": "ok",
            "model_version": manifest.get("schema_version"),
            "input_shape": list(tensor.shape),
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
        result["murmur"] = _head(outputs["murmur_logits"], MURMUR_LABELS)
        result["outcome"] = _head(outputs["outcome_logits"], OUTCOME_LABELS)
        return result
