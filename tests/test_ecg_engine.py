"""Step 2 mock-based ECG engine tests. Zero weights, zero PyTorch required."""

import json

import numpy as np
import pytest

from engines.ecg.clbbb_gate import apply_gate
from engines.ecg.features_nk_hrv import analyze_features
from engines.ecg.preprocess import PreprocessConfig, iter_windows, preprocess
from engines.ecg.runner_onnx import ECGFounderRunner
from engines.ecg.service import ECGService

pytest.importorskip("neurokit2")


def _sig(n_leads=12, seconds=10.0, fs=500.0):
    t = np.arange(int(seconds * fs)) / fs
    base = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 5 * t)
    return np.tile(base, (n_leads, 1)).astype(np.float64)


# ---------- preprocess ----------
def test_model_tensor_shapes():
    assert preprocess(_sig(12), 500.0).model_tensor.shape == (1, 12, 5000)
    assert preprocess(_sig(1), 500.0).model_tensor.shape == (1, 1, 5000)


def test_wrong_lead_count_rejected():
    with pytest.raises(ValueError):
        preprocess(_sig(6), 500.0)


def test_nan_inf_rejected():
    x = _sig(12)
    x[0, 10] = np.nan
    with pytest.raises(ValueError):
        preprocess(x, 500.0)
    x = _sig(12)
    x[0, 10] = np.inf
    with pytest.raises(ValueError):
        preprocess(x, 500.0)


def test_notch_switch_50_60_none():
    x = _sig(12)
    for cfg in (50.0, 60.0, None):
        out = preprocess(x, 500.0, PreprocessConfig(notch_hz=cfg))
        assert out.model_tensor.shape == (1, 12, 5000)
        assert out.notch_hz == cfg


def test_cleaned_not_zscored_model_tensor_zscored():
    x = _sig(12) * 1000.0 + 500.0  # large offset/scale: z-score would change stats
    out = preprocess(x, 500.0)
    assert out.model_tensor.dtype == np.float32
    assert abs(float(out.model_tensor.mean())) < 1e-3  # global z-score => ~0 mean
    assert abs(float(out.model_tensor.std()) - 1.0) < 1e-2
    # cleaned keeps original amplitude scale (offset removed by filters, not z)
    assert float(np.std(out.cleaned_signal)) > 10.0


def test_iter_windows_views_no_copy():
    x = _sig(1, seconds=25.0, fs=500.0)
    wins = list(iter_windows(x, 500.0, window_seconds=10.0))
    assert len(wins) == 2
    start, view = wins[0]
    assert start == 0 and view.shape == (1, 5000)
    assert np.shares_memory(view, x)


# ---------- runner ----------
class _FakeNode:
    name = "logits"


class _FakeSession:
    def __init__(self):
        self.calls = 0

    def get_inputs(self):
        return [_FakeNode()]

    def get_outputs(self):
        return [_FakeNode()]

    def run(self, _outs, _inputs):
        self.calls += 1
        return [np.zeros((1, 150), dtype=np.float32)]


def _runner(tmp_path, sha="0" * 64, require=True):
    model = tmp_path / "ecgfounder_12lead.onnx"
    model.write_bytes(b"fake")
    import hashlib

    actual = hashlib.sha256(b"fake").hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"variants": {"12_lead": {"sha256": sha if sha != "good" else actual}}})
    )
    return ECGFounderRunner(
        model,
        manifest_path=manifest,
        variant="12_lead",
        require_sha256=require,
        session_factory=lambda _p: _FakeSession(),
    )


def test_runner_lazy_loading(tmp_path):
    r = _runner(tmp_path, sha="good")
    assert r.is_loaded is False
    r.predict(np.zeros((1, 12, 5000), dtype=np.float32))
    assert r.is_loaded is True


def test_runner_sha_mismatch_raises(tmp_path):
    r = _runner(tmp_path, sha="0" * 64)
    with pytest.raises(RuntimeError):
        r.predict(np.zeros((1, 12, 5000), dtype=np.float32))


def test_runner_release(tmp_path):
    r = _runner(tmp_path, sha="good")
    r.predict(np.zeros((1, 12, 5000), dtype=np.float32))
    r.release()
    assert r.is_loaded is False


# ---------- features / HRV gating ----------
def test_hrv_skipped_short_window():
    import neurokit2 as nk

    x = nk.ecg_simulate(duration=10, sampling_rate=500, random_state=1)
    f = analyze_features(np.asarray(x, dtype=float), 500.0, 10.0)
    assert f.hrv_status == "insufficient_duration_for_hrv"
    assert "Long QT" in f.qtc_warning or "NOT a validated" in f.qtc_warning


def test_hrv_low_sampling_rate():
    import neurokit2 as nk

    x = nk.ecg_simulate(duration=180, sampling_rate=128, random_state=1)
    f = analyze_features(np.asarray(x, dtype=float), 128.0, 180.0)
    assert f.hrv_status == "insufficient_sampling_rate"


# ---------- CLBBB gate ----------
def test_gate_fail_closed_unverified():
    g = apply_gate(ecg_age_years=40.0, clbbb_prob=None, clbbb_label_index=None)
    assert g.warning_code == "CLBBB_INDEX_UNVERIFIED"
    assert g.ecg_age_display is None and g.ecg_age_suppressed is True


def test_gate_clbbb_lock():
    g = apply_gate(ecg_age_years=40.0, clbbb_prob=0.9, clbbb_label_key="CLBBB")
    assert g.warning_code == "CLBBB_AGE_BIAS_LOCK"
    assert g.ecg_age_display is None


def test_gate_wide_qrs_warning():
    g = apply_gate(
        ecg_age_years=40.0, clbbb_prob=0.1, qrs_duration_ms=130.0, clbbb_label_key="CLBBB"
    )
    assert g.warning_code == "WIDE_QRS_REVIEW_REQUIRED"
    assert g.ecg_age_display == 40.0


def test_gate_normal_passthrough():
    g = apply_gate(
        ecg_age_years=40.0, clbbb_prob=0.1, qrs_duration_ms=90.0, clbbb_label_key="CLBBB"
    )
    assert g.warning_code is None and g.ecg_age_display == 40.0


# ---------- service + API ----------
class _FakeRunner:
    is_loaded = True

    def predict(self, tensor):
        return np.zeros((1, 150), dtype=np.float32)


def test_service_end_to_end_mock():
    import neurokit2 as nk

    svc = ECGService(runner=_FakeRunner())
    x = nk.ecg_simulate(duration=10, sampling_rate=500, random_state=1)
    sig = np.tile(np.asarray(x, dtype=float), (12, 1))
    out = svc.analyze(sig, 500.0, ecg_age_years=50.0)
    assert out["labels_verified"] is False
    assert "raw_scores" in out and len(out["raw_scores"]) == 150
    assert "Clinical decision support only" in out["clinical_disclaimer"]
    assert out["ecg_age_display"] is None  # fail-closed (index unverified)
    assert "CLBBB_INDEX_UNVERIFIED" in out["warnings"]
    assert out["hrv_status"] == "insufficient_duration_for_hrv"


def test_api_ecg_endpoints(monkeypatch):
    import neurokit2 as nk
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod

    monkeypatch.setattr(appmod, "get_ecg_service", lambda: ECGService(runner=_FakeRunner()))
    client = TestClient(appmod.create_app())
    x = nk.ecg_simulate(duration=10, sampling_rate=500, random_state=1)
    sig = np.tile(np.asarray(x, dtype=float), (12, 1)).tolist()
    r = client.post(
        "/ecg/analyze",
        json={"signal": sig, "sampling_rate_hz": 500, "variant": "12_lead", "ecg_age_years": 50.0},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["labels_verified"] is False
    assert "clinical_disclaimer" in body
    s = client.get("/ecg/status")
    assert s.status_code == 200 and s.json()["labels_verified"] is False
    # backward compatibility
    assert client.get("/health").status_code == 200
    assert client.get("/catalog").status_code == 200


def test_hrv_computed_long_high_rate():
    import neurokit2 as nk

    x = nk.ecg_simulate(duration=130, sampling_rate=500, random_state=1)
    f = analyze_features(np.asarray(x, dtype=float), 500.0, 130.0)
    assert f.hrv_status == "computed"
    assert f.low_signal_quality in (True, False)  # flag present either way
