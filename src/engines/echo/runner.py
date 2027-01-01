"""PanEcho ONNX runner: lazy, SHA-256 verified, CPU-sequential, unloadable."""
from __future__ import annotations

import gc
import hashlib
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SessionFactory = Callable[..., Any]
USAGE_NOTICE = "NON_COMMERCIAL_EDUCATIONAL_ONLY"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class PanEchoRunner:
    def __init__(
        self,
        model_path: Path,
        *,
        manifest_path: Path | None = None,
        intra_op_num_threads: int = 4,
        require_sha256: bool = True,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._manifest_path = Path(manifest_path) if manifest_path else None
        self._intra = intra_op_num_threads
        self._require_sha256 = require_sha256
        self._session_factory = session_factory
        self._session: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def _expected_sha256(self) -> str | None:
        if self._manifest_path is None:
            return None
        data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        val = data.get("sha256")
        return str(val) if val else None

    def load(self) -> None:
        if self._session is not None:
            return
        if not self._model_path.is_file():
            raise FileNotFoundError(f"model file not found: {self._model_path}")
        if self._require_sha256:
            expected = self._expected_sha256()
            if expected is None:
                raise RuntimeError(
                    "SHA-256 verification required but manifest has no sha256; refusing to load"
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

    def predict(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        """Run inference; returns {output_name: ndarray} for all graph outputs."""
        with self._lock:
            if self._session is None:
                self.load()
            inputs = self._session.get_inputs()
            name = inputs[0].name if inputs else "input"
            raw = self._session.run(None, {name: tensor})
            outputs = self._session.get_outputs()
            return {
                out.name: np.asarray(arr)
                for out, arr in zip(outputs, raw, strict=True)
            }

    def release(self) -> None:
        self._session = None
        gc.collect()

    def unload(self) -> None:
        """Drop the ONNX session and reclaim RAM (session-manager hook)."""
        self.release()
