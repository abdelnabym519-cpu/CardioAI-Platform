"""Stage 3 Cardio CT tests: mocked ONNX sessions, zero weights required."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from engines.ct.runner import CardioCTRunner
from engines.ct.service import CTService, validate_ct_slice

MANIFEST = "models/ct/cardio_ct_manifest.json"
SHA256 = "4d492538ebabe4d15d970c32d34a008fdc125c25c5619c02e8eaa61e66e6b622"


def test_manifest_license_and_metadata():
    m = json.loads(Path(MANIFEST).read_text(encoding="utf-8"))
    assert m["sha256"] == SHA256
    assert m["license"] == {"code": "MIT"}
    assert m["weights_origin"] == "SYNTHETIC_PIPELINE_VERIFICATION_BASELINE"
    assert "TotalSegmentator" in m["reference_audit"]
    assert "Apache-2.0" in m["reference_audit"]
    assert m["input_name"] == "ct_slice"
    assert m["output_name"] == "mask_logits"
    assert m["input_shape"] == [1, 1, 128, 128]
    assert m["output_shape"] == [1, 1, 128, 128]
    assert m["window_level"] == 40 and m["window_width"] == 400
    assert m["classes"] == ["background", "heart"]
    assert m["val_dice_synthetic"] == 1.0


def _mask_logits() -> np.ndarray:
    """Logits whose sigmoid>0.5 region is exactly the top-left 64x64 quadrant."""
    mask = np.full((1, 1, 128, 128), -10.0, dtype=np.float32)
    mask[0, 0, :64, :64] = 10.0
    return mask


class _Node:
    def __init__(self, name):
        self.name = name


class _FakeSession:
    def get_inputs(self):
        return [_Node("ct_slice")]

    def get_outputs(self):
        return [_Node("mask_logits")]

    def run(self, _outs, _inputs):
        return [_mask_logits()]


def _runner(tmp_path, sha="good"):
    model = tmp_path / "cardio_ct.onnx"
    model.write_bytes(b"fake-weights")
    actual = hashlib.sha256(b"fake-weights").hexdigest()
    manifest = tmp_path / "cardio_ct_manifest.json"
    manifest.write_text(json.dumps(
        {"sha256": actual if sha == "good" else sha, "onnx_file": model.name}))
    return CardioCTRunner(
        model, manifest_path=manifest, session_factory=lambda _p: _FakeSession())


def test_runner_lazy_load(tmp_path):
    r = _runner(tmp_path)
    assert r.is_loaded is False
    out = r.predict(np.zeros((1, 1, 128, 128), dtype=np.float32))
    assert r.is_loaded is True and set(out) == {"mask_logits"}


def test_runner_sha_mismatch_fails_closed(tmp_path):
    r = _runner(tmp_path, sha="0" * 64)
    with pytest.raises(RuntimeError):
        r.predict(np.zeros((1, 1, 128, 128), dtype=np.float32))


def test_runner_unload(tmp_path):
    r = _runner(tmp_path)
    r.predict(np.zeros((1, 1, 128, 128), dtype=np.float32))
    r.unload()
    assert r.is_loaded is False


class _FakeCTRunner:
    is_loaded = True

    def predict(self, tensor):
        return {"mask_logits": _mask_logits()}


class _ZeroLogitRunner:
    is_loaded = True

    def predict(self, tensor):
        return {"mask_logits": np.zeros((1, 1, 128, 128), dtype=np.float32)}


def test_service_sigmoid_threshold_math():
    svc = CTService(runner=_FakeCTRunner())
    out = svc.analyze(np.zeros((128, 128), dtype=np.float32))
    assert out["status"] == "ok"
    assert out["heart_pixel_count"] == 4096
    assert out["total_pixels"] == 16384
    assert out["heart_area_ratio"] == pytest.approx(0.25)
    assert out["threshold"] == 0.5
    assert out["usage_notice"] == "SYNTHETIC_PIPELINE_VERIFICATION_BASELINE"
    assert "inference_ms" in out


def test_service_configurable_threshold():
    svc = CTService(runner=_ZeroLogitRunner())
    at_default = svc.analyze(np.zeros((128, 128), dtype=np.float32))
    # sigmoid(0) == 0.5, counted at threshold 0.5 via >=
    assert at_default["heart_pixel_count"] == 16384
    assert at_default["heart_area_ratio"] == pytest.approx(1.0)
    stricter = svc.analyze(np.zeros((128, 128), dtype=np.float32), threshold=0.6)
    assert stricter["heart_pixel_count"] == 0
    assert stricter["threshold"] == 0.6
    with pytest.raises(ValueError):
        svc.analyze(np.zeros((128, 128), dtype=np.float32), threshold=1.5)


def test_validate_ct_slice_shapes():
    assert validate_ct_slice(np.zeros((1, 1, 128, 128))).shape == (1, 1, 128, 128)
    assert validate_ct_slice(np.zeros((128, 128))).shape == (1, 1, 128, 128)
    assert validate_ct_slice(np.zeros((1, 128, 128))).shape == (1, 1, 128, 128)
    with pytest.raises(ValueError):
        validate_ct_slice(np.zeros((1, 1, 64, 64)))


def test_api_ct_analyze_valid_and_invalid(monkeypatch):
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod

    monkeypatch.setattr(
        appmod, "get_ct_service", lambda: CTService(runner=_FakeCTRunner())
    )
    client = TestClient(appmod.create_app())
    ok = client.post("/ct/analyze", json={"ct_slice": np.zeros((128, 128)).tolist()})
    assert ok.status_code == 200
    body = ok.json()
    assert body["heart_pixel_count"] == 4096
    assert body["heart_area_ratio"] == pytest.approx(0.25)
    assert body["usage_notice"] == "SYNTHETIC_PIPELINE_VERIFICATION_BASELINE"
    bad = client.post("/ct/analyze", json={"ct_slice": [[[1.0]]]})
    assert bad.status_code == 422
    missing = client.post("/ct/analyze", json={})
    assert missing.status_code == 422
    bad_threshold = client.post(
        "/ct/analyze",
        json={"ct_slice": np.zeros((128, 128)).tolist(), "threshold": 2.0},
    )
    assert bad_threshold.status_code == 422


def test_shared_manager_eviction_and_unload_releases_ct(monkeypatch):
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod
    from cardioai.runtime.session_manager import SessionManager
    from engines.ecg.service import ECGService

    manager = SessionManager(max_loaded_sessions=1)

    class LiveFake:
        def __init__(self):
            self._loaded = False
            self.unloaded = False

        @property
        def is_loaded(self):
            return self._loaded

        def predict(self, tensor):
            self._loaded = True
            return {"mask_logits": np.zeros((1, 1, 128, 128)),
                    "logits": np.zeros((1, 150))}

        def unload(self):
            self.unloaded = True
            self._loaded = False

    ecg_fake = LiveFake()
    ecg_svc = ECGService(session_manager=manager)
    ecg_svc._runners["12_lead"] = ecg_fake
    manager.register("ecg:12_lead", ecg_fake)
    ecg_fake.predict(np.zeros((1, 12, 5000), dtype=np.float32))

    ct_fake = LiveFake()
    ct_svc = CTService(runner=ct_fake, session_manager=manager)
    ct_fake.predict(np.zeros((1, 1, 128, 128), dtype=np.float32))

    assert ecg_fake.unloaded is True  # evicted by ct at cap=1
    assert manager.loaded_keys() == ["ct:cardio_ct"]

    stub = lambda: type("S", (), {  # noqa: E731
        "loaded_count": lambda self: 0, "unload_all": lambda self: []})()
    monkeypatch.setattr(appmod, "get_ecg_service", lambda: ecg_svc)
    monkeypatch.setattr(appmod, "get_echo_service", stub)
    monkeypatch.setattr(appmod, "get_sound_service", stub)
    monkeypatch.setattr(appmod, "get_ct_service", lambda: ct_svc)
    client = TestClient(appmod.create_app())
    r = client.post("/runtime/unload")
    assert r.status_code == 200
    assert "ct:cardio_ct" in r.json()["released"]
    assert ct_fake.unloaded is True
    assert r.json()["models_loaded"] == 0
