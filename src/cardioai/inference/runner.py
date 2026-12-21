"""CPU-only ONNX Runtime runner. Fail-closed: refuses unverified/missing files.

No weights are bundled in this repo (.gitignore blocks *.onnx). A model runs
only when: (1) registered, (2) VERIFIED with known license, (3) sha256 matches.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..exceptions import InferenceError, ModelNotFoundError, ModelNotLoadedError, ProvenanceError
from ..models.schemas import ModelRecord, VerificationStatus
from .contracts import ExecutionMetadata, InferenceResult

log = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxCpuRunner:
    def __init__(
        self,
        record: ModelRecord,
        store_dir: Path,
        *,
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        intra_threads: int = 4,
        inter_threads: int = 1,
    ) -> None:
        self._record = record
        self._path = store_dir / record.artifact_path
        self._providers = providers
        self._intra, self._inter = intra_threads, inter_threads
        self._session: ort.InferenceSession | None = None

    @property
    def model_id(self) -> str:
        return self._record.model_id

    def load(self) -> None:
        r = self._record
        if r.verification is not VerificationStatus.VERIFIED:
            raise ProvenanceError(f"model {r.model_id} is not VERIFIED; refusing to load")
        if not self._path.is_file():
            raise ModelNotFoundError(f"artifact missing for {r.model_id}: {self._path}")
        if sha256_file(self._path) != r.sha256:
            raise ProvenanceError(f"sha256 mismatch for {r.model_id}; refusing to load")
        so = ort.SessionOptions()
        so.intra_op_num_threads = self._intra
        so.inter_op_num_threads = self._inter
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self._path), sess_options=so, providers=list(self._providers)
        )
        log.info("loaded model", extra={"model_id": r.model_id, "version": r.version})

    def run(self, inputs: dict[str, np.ndarray]) -> InferenceResult:
        if self._session is None:
            raise ModelNotLoadedError(f"model {self.model_id} not loaded; call load() first")
        expected = {i.name for i in self._session.get_inputs()}
        if set(inputs) != expected:
            raise InferenceError(
                f"input mismatch for {self.model_id}: "
                f"expected {sorted(expected)}, got {sorted(inputs)}"
            )
        t0 = time.perf_counter()
        try:
            raw = self._session.run(None, inputs)
        except ort.OrtError as exc:
            raise InferenceError(f"ONNX inference failed for {self.model_id}: {exc}") from exc
        latency = (time.perf_counter() - t0) * 1000.0
        outputs = {o.name: a for o, a in zip(self._session.get_outputs(), raw, strict=False)}
        first = next(iter(inputs.values()))
        return InferenceResult(
            outputs=outputs,
            metadata=ExecutionMetadata(
                model_id=self._record.model_id,
                model_version=self._record.version,
                provider=self._providers[0],
                latency_ms=round(latency, 3),
                input_shape=tuple(first.shape),
            ),
        )
