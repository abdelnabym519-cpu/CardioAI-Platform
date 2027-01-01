"""Step 1 scaffold tests: ECGFounder manifest + requirements hygiene."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "ecg" / "ecgfounder_manifest.json"


def _load() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_parses_as_json():
    assert isinstance(_load(), dict)


def test_manifest_required_top_level_keys():
    m = _load()
    for key in ("license_audit", "variants", "label_indices", "safety_rules"):
        assert key in m, key


def test_manifest_variants_present():
    assert {"12_lead", "1_lead"} <= set(_load()["variants"])


def test_manifest_safety_rules():
    s = _load()["safety_rules"]
    assert s["clbbb_gate_enabled"] is True
    assert s["hrv_min_sampling_rate_hz"] >= 256
    assert s["hrv_min_duration_seconds"] >= 120


def test_requirements_no_dl_frameworks():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    active = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    for ln in active:
        name = re.split(r"[<>=!~\s]", ln)[0].lower()
        assert name not in {"torch", "torchvision", "tensorflow"}, ln


def test_no_weight_files_committed():
    offenders = [
        p
        for p in (ROOT / "models").rglob("*")
        if p.suffix in {".onnx", ".pt", ".pth", ".ckpt", ".bin"}
    ]
    assert offenders == []
