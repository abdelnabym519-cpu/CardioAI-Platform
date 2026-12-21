"""Model metadata schema. Every future .onnx file MUST have a complete,
verified entry here before it may be loaded. Missing/lo unverified provenance
=> loader refuses (fail-closed). See docs/MODEL_REGISTRY_SCHEMA.md."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class LicenseClass(StrEnum):
    PERMISSIVE = "permissive-oss"  # e.g. MIT/Apache-2.0 (verify per-model)
    ACADEMIC = "academic-only"
    UNKNOWN = "unknown"  # loader refuses UNKNOWN


class VerificationStatus(StrEnum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"  # license+provenance+checksum checked by a human


class IOSpec(BaseModel):
    name: str
    shape: tuple[int | str, ...]
    dtype: str


class ModelRecord(BaseModel):
    """One registered ONNX artifact. Immutable once VERIFIED."""

    model_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    product: str
    target_function_ids: list[str] = Field(default_factory=list)
    artifact_path: str = Field(description="Relative path under model store, .onnx only")
    sha256: str
    source: str = Field(
        description="Upstream origin (URL/repo/release) — recorded, never auto-fetched"
    )
    license_name: str
    license_class: LicenseClass
    license_url: str | None = None
    input_spec: IOSpec
    output_spec: IOSpec
    preprocessing: str = Field(description="Preprocessing contract id implemented in this repo")
    labels: list[str] = Field(default_factory=list)
    limitations: str = Field(default="")
    verified_by: str | None = None
    verified_on: date | None = None
    verification: VerificationStatus = VerificationStatus.UNVERIFIED

    @field_validator("sha256")
    @classmethod
    def _sha(cls, v: str) -> str:
        if not _SHA256.match(v):
            raise ValueError("sha256 must be 64 lowercase hex chars")
        return v

    @field_validator("artifact_path")
    @classmethod
    def _path(cls, v: str) -> str:
        p = Path(v)
        if p.is_absolute() or ".." in p.parts or p.suffix != ".onnx":
            raise ValueError("artifact_path must be a relative .onnx path inside the model store")
        return v

    @model_validator(mode="after")
    def _verified_requires_evidence(self) -> ModelRecord:
        if self.verification is VerificationStatus.VERIFIED:
            if not self.verified_by or not self.verified_on:
                raise ValueError("VERIFIED records require verified_by and verified_on")
            if self.license_class is LicenseClass.UNKNOWN:
                raise ValueError("UNKNOWN license can never be VERIFIED")
        return self


class ModelRegistry(BaseModel):
    schema_version: int = 1
    models: list[ModelRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> ModelRegistry:
        ids = [m.model_id for m in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate model_id in registry")
        return self
