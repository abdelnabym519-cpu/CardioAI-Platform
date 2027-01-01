from pathlib import Path

import pytest
from pydantic import ValidationError

from cardioai.exceptions import ProvenanceError
from cardioai.inference.runner import OnnxCpuRunner
from cardioai.models.registry import load_registry
from cardioai.models.schemas import IOSpec, ModelRecord

ROOT = Path(__file__).resolve().parents[1]


def _record(**kw):
    base = dict(
        model_id="demo-model",
        version="1.0.0",
        product="cardio-ecg",
        artifact_path="ecg/demo.onnx",
        sha256="a" * 64,
        source="manual-test-fixture",
        license_name="MIT",
        license_class="permissive-oss",
        input_spec=IOSpec(name="x", shape=(1, 12), dtype="float32"),
        output_spec=IOSpec(name="y", shape=(1, 2), dtype="float32"),
        preprocessing="none",
    )
    base.update(kw)
    return ModelRecord(**base)


def test_shipped_registry_is_empty_and_valid():
    # Intentional registration (Step 2/PR #4): ECGFounder 12-lead + 1-lead ONNX
    # metadata registered with verified sha256/MIT; weight files themselves
    # remain gitignored and absent from the repo.
    reg = load_registry(ROOT / "models/registry.json")
    assert {m.model_id for m in reg.models} == {"ecgfounder_12lead", "ecgfounder_1lead"}
    for m in reg.models:
        assert m.verification.value == "verified"
        assert m.license_name == "MIT"
        assert len(m.labels) == 150


def test_bad_sha256_rejected():
    with pytest.raises(ValidationError):
        _record(sha256="not-hex")


def test_verified_requires_evidence():
    with pytest.raises(ValidationError):
        _record(verification="verified")


def test_unverified_model_refused():
    runner = OnnxCpuRunner(_record(), ROOT / "models/artifacts")
    with pytest.raises(ProvenanceError):
        runner.load()
