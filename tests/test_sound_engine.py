"""Stage 2 CirCor sound tests: mocked ONNX sessions, zero weights required."""
import hashlib
import json

import numpy as np
import pytest

from engines.sound.runner import CardioSoundRunner
from engines.sound.service import SoundService, validate_logmel

MANIFEST = "models/sound/circor_sound_manifest.json"


def test_manifest_license_and_metadata():
    from pathlib import Path

    m = json.loads(Path(MANIFEST).read_text(encoding="utf-8"))
    assert m["sha256"] == "f1a380a3474aa89ef50817626aaec9ae03b1f8a0c8dca8308b796e426e857517"
    assert m["dataset"] == {"name": "CirCor DigiScope v1.0.3", "doi": "10.13026/tshs-mw03"}
    assert m["license"] == {"data": "ODC-By v1.0", "code": "MIT"}
    assert m["input_shape"] == [1, 1, 64, 310]
    assert m["sample_rate_hz"] == 4000 and m["duration_sec"] == 10
    assert m["stft"] == {"n_fft": 512, "hop_length": 128, "n_mels": 64}
    assert m["outputs"]["murmur_logits"]["labels"] == ["Absent", "Present", "Unknown"]
    assert m["outputs"]["outcome_logits"]["labels"] == ["Normal", "Abnormal"]
    vb = m["validation_baseline"]
    assert vb == {"murmur_acc": 0.8, "murmur_f1_macro": 0.4608,
                  "outcome_acc": 0.6016, "outcome_auroc": 0.6691}


class _Node:
    def __init__(self, name):
        self.name = name


class _FakeSession:
    def get_inputs(self):
        return [_Node("input")]

    def get_outputs(self):
        return [_Node("murmur_logits"), _Node("outcome_logits")]

    def run(self, _outs, _inputs):
        return [np.array([[2.0, 0.5, -1.0]], dtype=np.float32),
                np.array([[0.2, 1.5]], dtype=np.float32)]


def _runner(tmp_path, sha="good"):
    model = tmp_path / "circor_sound.onnx"
    model.write_bytes(b"fake-weights")
    actual = hashlib.sha256(b"fake-weights").hexdigest()
    manifest = tmp_path / "circor_sound_manifest.json"
    manifest.write_text(json.dumps(
        {"sha256": actual if sha == "good" else sha, "onnx_file": model.name}))
    return CardioSoundRunner(
        model, manifest_path=manifest, session_factory=lambda _p: _FakeSession())


def test_runner_lazy_load(tmp_path):
    r = _runner(tmp_path)
    assert r.is_loaded is False
    out = r.predict(np.zeros((1, 1, 64, 310), dtype=np.float32))
    assert r.is_loaded is True and set(out) == {"murmur_logits", "outcome_logits"}


def test_runner_sha_mismatch_fails_closed(tmp_path):
    r = _runner(tmp_path, sha="0" * 64)
    with pytest.raises(RuntimeError):
        r.predict(np.zeros((1, 1, 64, 310), dtype=np.float32))


def test_runner_unload(tmp_path):
    r = _runner(tmp_path)
    r.predict(np.zeros((1, 1, 64, 310), dtype=np.float32))
    r.unload()
    assert r.is_loaded is False


class _FakeSoundRunner:
    is_loaded = True

    def predict(self, tensor):
        return {
            "murmur_logits": np.array([[2.0, 0.5, -1.0]], dtype=np.float32),
            "outcome_logits": np.array([[0.2, 1.5]], dtype=np.float32),
        }


def test_service_softmax_and_top_class():
    svc = SoundService(runner=_FakeSoundRunner())
    out = svc.analyze(np.zeros((64, 310), dtype=np.float32))
    assert out["status"] == "ok"
    murmur = out["murmur"]
    assert murmur["top_class"] == "Absent"
    assert sum(murmur["probabilities"].values()) == pytest.approx(1.0)
    assert murmur["probabilities"]["Absent"] == pytest.approx(0.7856, abs=1e-3)
    outcome = out["outcome"]
    assert outcome["top_class"] == "Abnormal"
    assert outcome["probabilities"]["Abnormal"] == pytest.approx(0.7858, abs=1e-3)
    assert "inference_ms" in out


def test_validate_logmel_shapes():
    assert validate_logmel(np.zeros((1, 1, 64, 310))).shape == (1, 1, 64, 310)
    assert validate_logmel(np.zeros((64, 310))).shape == (1, 1, 64, 310)
    assert validate_logmel(np.zeros((1, 64, 310))).shape == (1, 1, 64, 310)
    with pytest.raises(ValueError):
        validate_logmel(np.zeros((1, 1, 32, 310)))


def test_api_sound_analyze_valid_and_invalid(monkeypatch):
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod

    monkeypatch.setattr(
        appmod, "get_sound_service", lambda: SoundService(runner=_FakeSoundRunner())
    )
    client = TestClient(appmod.create_app())
    ok = client.post("/sound/analyze", json={"logmel": np.zeros((64, 310)).tolist()})
    assert ok.status_code == 200
    assert ok.json()["murmur"]["top_class"] == "Absent"
    assert ok.json()["outcome"]["top_class"] == "Abnormal"
    bad = client.post("/sound/analyze", json={"logmel": [[[1.0]]]})
    assert bad.status_code == 422
    missing = client.post("/sound/analyze", json={})
    assert missing.status_code == 422


def test_shared_manager_eviction_and_unload_releases_sound(monkeypatch):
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
            return {"murmur_logits": np.zeros((1, 3)), "logits": np.zeros((1, 150))}

        def unload(self):
            self.unloaded = True
            self._loaded = False

    ecg_fake = LiveFake()
    ecg_svc = ECGService(session_manager=manager)
    ecg_svc._runners["12_lead"] = ecg_fake
    manager.register("ecg:12_lead", ecg_fake)
    ecg_fake.predict(np.zeros((1, 12, 5000), dtype=np.float32))

    sound_fake = LiveFake()
    sound_svc = SoundService(runner=sound_fake, session_manager=manager)
    sound_fake.predict(np.zeros((1, 1, 64, 310), dtype=np.float32))

    assert ecg_fake.unloaded is True  # evicted by sound at cap=1
    assert manager.loaded_keys() == ["sound:circor"]

    monkeypatch.setattr(appmod, "get_ecg_service", lambda: ecg_svc)
    monkeypatch.setattr(appmod, "get_echo_service", lambda: type("E", (), {
        "loaded_count": lambda self: 0, "unload_all": lambda self: []})())
    monkeypatch.setattr(appmod, "get_sound_service", lambda: sound_svc)
    client = TestClient(appmod.create_app())
    r = client.post("/runtime/unload")
    assert r.status_code == 200
    assert "sound:circor" in r.json()["released"]
    assert sound_fake.unloaded is True
    assert r.json()["models_loaded"] == 0
