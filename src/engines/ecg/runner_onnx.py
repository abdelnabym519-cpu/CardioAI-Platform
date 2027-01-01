"""Fail-closed ONNX CPU runner for ECGFounder (lazy, thread-safe, releasable)."""

from __future__ import annotations

import gc
import hashlib
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np

SessionFactory = Callable[..., Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_sha256(manifest_path: Path, variant: str) -> str | None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return cast(str | None, data.get("variants", {}).get(variant, {}).get("sha256"))


class ECGFounderRunner:
    """Lazy ONNX Runtime CPU runner. SHA-256 verified before session creation."""

    def __init__(
        self,
        model_path: Path,
        *,
        manifest_path: Path | None = None,
        variant: str = "12_lead",
        intra_op_num_threads: int = 4,
        require_sha256: bool = True,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._manifest_path = Path(manifest_path) if manifest_path else None
        self._variant = variant
        self._intra = intra_op_num_threads
        self._require_sha256 = require_sha256
        self._session_factory = session_factory
        self._session: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_path": str(self._model_path),
            "variant": self._variant,
            "provider": "CPUExecutionProvider",
            "intra_op_num_threads": self._intra,
            "inter_op_num_threads": 1,
            "execution_mode": "ORT_SEQUENTIAL",
            "require_sha256": self._require_sha256,
            "is_loaded": self.is_loaded,
        }

    def _expected_sha256(self) -> str | None:
        if self._manifest_path is None:
            return None
        return manifest_sha256(self._manifest_path, self._variant)

    def load(self) -> None:
        if self._session is not None:
            return
        if not self._model_path.is_file():
            raise FileNotFoundError(f"model file not found: {self._model_path}")
        if self._require_sha256:
            expected = self._expected_sha256()
            if expected is None:
                raise RuntimeError(
                    "SHA-256 verification required but manifest has no sha256 "
                    f"for variant {self._variant!r}; refusing to load (fail closed)"
                )
            actual = _sha256_file(self._model_path)
            if actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch for {self._model_path}: manifest={expected} actual={actual}"
                )
        if self._session_factory is not None:
            self._session = self._session_factory(str(self._model_path))
            return
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = self._intra
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self._model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        """Run inference; returns the first output (logits) as ndarray."""
        with self._lock:
            if self._session is None:
                self.load()
            inputs = self._session.get_inputs()
            name = inputs[0].name if inputs else "input"
            outputs = self._session.run(None, {name: tensor})
            return np.asarray(outputs[0])

    def release(self) -> None:
        self._session = None
        gc.collect()

    def unload(self) -> None:
        """Drop the ONNX session and reclaim RAM (session-manager hook)."""
        self.release()
