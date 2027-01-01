"""Cardio Echo service: shape validation -> PanEcho ONNX -> GLS sign flip.

Registered into the shared SessionManager under key "echo:panecho" so the
global LRU cap applies across ecg + echo sessions. Usage is restricted:
NON_COMMERCIAL_EDUCATIONAL_ONLY (weights CC BY-NC-SA 4.0).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from cardioai.runtime.session_manager import SessionManager, default_session_manager

from .runner import USAGE_NOTICE, PanEchoRunner

EXPECTED_SHAPE = (1, 3, 16, 224, 224)
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "models" / "echo" / "panecho_manifest.json"
DEFAULT_MODEL_DIR = ROOT / "models" / "echo"
SESSION_KEY = "echo:panecho"


class RunnerProtocol(Protocol):
    @property
    def is_loaded(self) -> bool: ...

    def predict(self, tensor: np.ndarray) -> dict[str, np.ndarray]: ...


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path).read_text(encoding="utf-8")))


def validate_video(arr: np.ndarray) -> np.ndarray:
    """Accept (1,3,16,224,224) | (3,16,224,224) | (16,224,224,3) -> batched."""
    a = np.asarray(arr, dtype=np.float32)
    if a.shape == EXPECTED_SHAPE:
        return a
    if a.shape == (3, 16, 224, 224):
        return a[np.newaxis, :, :, :, :]
    if a.shape == (16, 224, 224, 3):
        return np.ascontiguousarray(a.transpose(3, 0, 1, 2))[np.newaxis, :, :, :, :]
    raise ValueError(
        f"invalid echo video shape {a.shape}; expected {EXPECTED_SHAPE}, "
        "(3,16,224,224) or (16,224,224,3)"
    )


def _scalar(v: Any) -> Any:
    arr = np.asarray(v)
    if arr.size == 1:
        return float(arr.ravel()[0])
    return arr.tolist()


class EchoService:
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
            built: RunnerProtocol = PanEchoRunner(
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
            "num_tasks": manifest.get("num_tasks"),
            "usage_notice": USAGE_NOTICE,
            "runner_loaded": self.loaded_count() > 0,
            "session_key": SESSION_KEY,
        }

    def analyze(self, video: np.ndarray) -> dict[str, Any]:
        manifest = load_manifest(self._manifest_path)
        tensor = validate_video(video)
        gls_flip = int(manifest.get("gls_sign_flip", -1))
        result: dict[str, Any] = {
            "status": "ok",
            "model_version": manifest.get("schema_version"),
            "usage_notice": USAGE_NOTICE,
            "input_shape": list(tensor.shape),
        }
        t0 = time.perf_counter()
        try:
            outputs = self._get_runner().predict(tensor)
        except (FileNotFoundError, RuntimeError) as exc:
            result["status"] = "model_unavailable"
            result["error"] = str(exc)
            result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            result["tasks"] = {}
            return result
        result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        tasks: dict[str, Any] = {}
        for name, value in outputs.items():
            if name == "GLS":
                tasks[name] = _scalar(np.asarray(value) * gls_flip)
            else:
                tasks[name] = _scalar(value)
        result["tasks"] = tasks
        return result
