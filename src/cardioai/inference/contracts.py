"""Reusable inference contracts.

Dependency rule: inference depends on domain + models schemas only.
Products implement Preprocessor/Postprocessor; the runner stays generic,
so a new model never requires changing unrelated products.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ExecutionMetadata:
    model_id: str
    model_version: str
    provider: str
    latency_ms: float
    input_shape: tuple[int, ...]


@dataclass(frozen=True)
class InferenceResult:
    outputs: dict[str, np.ndarray]
    metadata: ExecutionMetadata
    warnings: tuple[str, ...] = field(default_factory=tuple)


@runtime_checkable
class Preprocessor(Protocol):
    """Raw input -> model-ready array. Must validate shape/dtype/range."""

    def __call__(self, raw: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Postprocessor(Protocol):
    """Model outputs -> validated, labeled result dict (no raw logits leak)."""

    def __call__(self, outputs: dict[str, np.ndarray]) -> dict[str, object]: ...


@runtime_checkable
class ModelRunner(Protocol):
    """Generic runner interface every product model must satisfy."""

    model_id: str

    def run(self, raw: np.ndarray) -> InferenceResult: ...
