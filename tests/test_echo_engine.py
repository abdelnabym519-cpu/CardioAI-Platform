"""Stage 1 PanEcho tests: mocked ONNX sessions, zero weights required."""
import hashlib
import json

import numpy as np
import pytest

from engines.echo.runner import PanEchoRunner
from engines.echo.service import EchoService, validate_video

MANIFEST = "models/echo/panecho_manifest.json"


def _load_manifest():
    return json.loads(open(MANIFEST, encoding="utf-8").read())


def test_manifest_validation_and_restriction():
    m = _load_manifest()
    assert m["num_tasks"] == 40
    assert m["input_shape"] == [1, 3, 16, 224, 224]
    assert m["normalization"] == "imagenet"
    assert m["gls_sign_flip"] == -1
    assert m["sha256"] == "31acaaa20d95f6e8b13101c9681b6db2f919a5def1e52e38dc7b2842075b8c78"
    assert m["usage_restriction"] == "NON_COMMERCIAL_EDUCATIONAL_ONLY"
    assert m["license"]["weights"] == "CC BY-NC-SA 4.0"
    assert "AGPLv3" in m["license"]["upstream_code"]
    assert m["tasks_file"] == "panecho_tasks.json"


class _Node:
    def __init__(self, name):
        self.name = name


class _FakeSession:
    def get_inputs(self):
        return [_Node("input")]

    def get_outputs(self):
        return [_Node("GLS"), _Node("EF")]

    def run(self, _outs, _inputs):
        return [np.array([[2.5]], dtype=np.float32), np.array([[55.0]], dtype=np.float32)]


def _runner(tmp_path, sha="good"):
    model = tmp_path / "panecho_single.onnx"
    model.write_bytes(b"fake-weights")
    actual = hashlib.sha256(b"fake-weights").hexdigest()
    manifest = tmp_path / "panecho_manifest.json"
    manifest.write_text(json.dumps(
        {"sha256": actual if sha == "good" else sha, "onnx_file": model.name}))
    return PanEchoRunner(
        model, manifest_path=manifest, session_factory=lambda _p: _FakeSession())


def test_runner_lazy_load(tmp_path):
    r = _runner(tmp_path)
    assert r.is_loaded is False
    out = r.predict(np.zeros((1, 3, 16, 224, 224), dtype=np.float32))
    assert r.is_loaded is True and set(out) == {"GLS", "EF"}


def test_runner_sha_mismatch_fails_closed(tmp_path):
    r = _runner(tmp_path, sha="0" * 64)
    with pytest.raises(RuntimeError):
        r.predict(np.zeros((1, 3, 16, 224, 224), dtype=np.float32))


def test_runner_unload(tmp_path):
    r = _runner(tmp_path)
    r.predict(np.zeros((1, 3, 16, 224, 224), dtype=np.float32))
    r.unload()
    assert r.is_loaded is False


class _FakeEchoRunner:
    is_loaded = True

    def predict(self, tensor):
        return {"GLS": np.array([[-18.0]], dtype=np.float32),
                "EF": np.array([[60.0]], dtype=np.float32)}


def test_service_gls_sign_flip():
    svc = EchoService(runner=_FakeEchoRunner())
    out = svc.analyze(np.zeros((1, 3, 16, 224, 224), dtype=np.float32))
    assert out["status"] == "ok"
    assert out["tasks"]["GLS"] == 18.0  # -1 * (-18.0)
    assert out["tasks"]["EF"] == 60.0
    assert out["usage_notice"] == "NON_COMMERCIAL_EDUCATIONAL_ONLY"
    assert "inference_ms" in out


def test_validate_video_shapes():
    assert validate_video(np.zeros((1, 3, 16, 224, 224))).shape == (1, 3, 16, 224, 224)
    assert validate_video(np.zeros((3, 16, 224, 224))).shape == (1, 3, 16, 224, 224)
    assert validate_video(np.zeros((16, 224, 224, 3))).shape == (1, 3, 16, 224, 224)
    with pytest.raises(ValueError):
        validate_video(np.zeros((1, 3, 8, 224, 224)))


def test_api_echo_analyze_valid_and_invalid(monkeypatch):
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod

    monkeypatch.setattr(
        appmod, "get_echo_service", lambda: EchoService(runner=_FakeEchoRunner())
    )
    client = TestClient(appmod.create_app())
    ok = client.post("/echo/analyze", json={
        "video": np.zeros((3, 16, 224, 224)).tolist()})
    assert ok.status_code == 200
    assert ok.json()["tasks"]["GLS"] == 18.0
    bad = client.post("/echo/analyze", json={"video": [[[1.0]]]})
    assert bad.status_code == 422
    missing = client.post("/echo/analyze", json={})
    assert missing.status_code == 422


def test_shared_manager_eviction_ecg_echo_and_unload(monkeypatch):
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
            return {"GLS": np.array([[1.0]]), "logits": np.zeros((1, 150))}

        def unload(self):
            self.unloaded = True
            self._loaded = False

    ecg_fake = LiveFake()
    ecg_svc = ECGService(session_manager=manager)
    ecg_svc._runners["12_lead"] = ecg_fake
    manager.register("ecg:12_lead", ecg_fake)
    ecg_fake.predict(np.zeros((1, 12, 5000), dtype=np.float32))

    echo_fake = LiveFake()
    echo_svc = EchoService(runner=echo_fake, session_manager=manager)
    echo_fake.predict(np.zeros((1, 3, 16, 224, 224), dtype=np.float32))

    # Registering echo at cap=1 evicted ecg.
    assert ecg_fake.unloaded is True
    assert manager.loaded_keys() == ["echo:panecho"]

    monkeypatch.setattr(appmod, "get_ecg_service", lambda: ecg_svc)
    monkeypatch.setattr(appmod, "get_echo_service", lambda: echo_svc)
    client = TestClient(appmod.create_app())
    r = client.post("/runtime/unload")
    assert r.status_code == 200
    assert "echo:panecho" in r.json()["released"]
    assert echo_fake.unloaded is True
    assert r.json()["models_loaded"] == 0
