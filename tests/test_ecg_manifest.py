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



def _tracked_weight_offenders(root) -> list[str]:
    import subprocess

    suffixes = {".onnx", ".pt", ".pth", ".ckpt", ".bin"}
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=root, capture_output=True, text=True, timeout=30
        )
        if out.returncode == 0 and out.stdout.strip():
            return [f for f in out.stdout.splitlines() if Path(f).suffix.lower() in suffixes]
    except Exception:  # noqa: BLE001 - git unavailable: fall back to disk scan
        pass
    return [
        str(f.relative_to(root))
        for f in root.rglob("*")
        if f.is_file()
        and f.suffix.lower() in suffixes
        and ".git" not in f.parts
        and ".venv" not in f.parts
    ]

def test_no_weight_files_committed():
    # Git-tracked files only: gitignored local weights must not fail local pytest.
    assert _tracked_weight_offenders(ROOT) == []


def test_manifest_ptbxl_validation_block():
    m = _load()
    v = m["validation_ptbxl"]
    assert v["dataset"] == "PTB-XL v1.0.3"
    assert v["strat_fold"] == [9, 10] and v["n"] == 4381
    assert v["per_class"]["AFIB"]["filt_auroc"] == 0.9863
    assert v["per_class"]["CLBBB"]["diff_ci95"] == [-0.0047, -0.0005]
    assert v["per_class"]["3AVB"]["anecdotal_only"] is True
    cal = v["clbbb_gate_calibration"]
    assert cal["deployed_default_threshold"] == 0.3
    assert cal["folds9_10_at_0.3"]["sens"] == 0.9722
    assert any("MOBITZ II" in s for s in v["known_limitations"])
    assert any("65.6%" in s for s in v["known_limitations"])
