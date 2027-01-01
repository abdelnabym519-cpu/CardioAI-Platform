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
    # Labels now verified vs upstream tasks.txt: named probabilities, and the
    # mock runner's 0.5 CLBBB probability trips the >=0.5 lock threshold.
    assert out["labels_verified"] is True
    assert len(out["probabilities"]) == 150
    assert "LEFT BUNDLE BRANCH BLOCK" in out["probabilities"]
    assert "Clinical decision support only" in out["clinical_disclaimer"]
    assert out["ecg_age_display"] is None
    assert "CLBBB_AGE_BIAS_LOCK" in out["warnings"]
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
    assert body["labels_verified"] is True
    assert "clinical_disclaimer" in body
    s = client.get("/ecg/status")
    assert s.status_code == 200 and s.json()["labels_verified"] is True
    # backward compatibility
    assert client.get("/health").status_code == 200
    assert client.get("/catalog").status_code == 200


def test_hrv_computed_long_high_rate():
    import neurokit2 as nk

    x = nk.ecg_simulate(duration=130, sampling_rate=500, random_state=1)
    f = analyze_features(np.asarray(x, dtype=float), 500.0, 130.0)
    assert f.hrv_status == "computed"
    assert f.low_signal_quality in (True, False)  # flag present either way


# ---------- PR #4 regression tests ----------
def test_quality_aggregates_full_array():
    from engines.ecg.features_nk_hrv import _aggregate_quality

    arr = np.array([1.11022e-16] + [0.9] * 99)
    # element [0] would be ~0 (the old bug); median over array is 0.9
    assert _aggregate_quality(arr) == 0.9
    assert _aggregate_quality(np.array([np.nan, np.inf])) is None


def test_qtc_computed_on_neurokit_03():
    import neurokit2 as nk

    x = nk.ecg_simulate(duration=10, sampling_rate=500, random_state=1)
    f = analyze_features(np.asarray(x, dtype=float), 500.0, 10.0)
    assert f.qtc_ms is not None and 200.0 < f.qtc_ms < 700.0
    assert not any(w.startswith("qtc_computation_failed") for w in f.warnings)


def test_sigmoid_stable_extremes():
    from engines.ecg.service import _sigmoid

    out = _sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert out[0] == 0.0 and out[1] == 0.5 and out[2] == 1.0
    assert np.all(np.isfinite(out))


def test_service_variant_lead_mismatch():
    svc = ECGService(runner=_FakeRunner())
    with pytest.raises(ValueError):
        svc.analyze(_sig(1), 500.0, variant="12_lead")
    with pytest.raises(ValueError):
        svc.analyze(_sig(12), 500.0, variant="1_lead")


def test_service_per_variant_cache():
    calls = []

    class R:
        is_loaded = True

        def __init__(self, tag):
            self.tag = tag

        def predict(self, tensor):
            calls.append(self.tag)
            return np.zeros((1, 150), dtype=np.float32)

    svc = ECGService()
    svc._runners["12_lead"] = R("12")
    svc._runners["1_lead"] = R("1")
    svc.analyze(_sig(12), 500.0, variant="12_lead")
    svc.analyze(_sig(1), 500.0, variant="1_lead")
    assert calls == ["12", "1"]


def test_api_analyze_validation_errors(monkeypatch):
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod

    monkeypatch.setattr(appmod, "get_ecg_service", lambda: ECGService(runner=_FakeRunner()))
    client = TestClient(appmod.create_app(), raise_server_exceptions=False)
    r = client.post("/ecg/analyze", json={"sampling_rate_hz": 500})
    assert r.status_code == 422
    r = client.post("/ecg/analyze", json={"signal": [0.0] * 5000, "sampling_rate_hz": 500})
    assert r.status_code == 422  # 1D input rejected, not 500
    r = client.post(
        "/ecg/analyze",
        json={"signal": [[0.0] * 5000], "sampling_rate_hz": 500, "variant": "12_lead"},
    )
    assert r.status_code == 422  # 1 lead vs 12_lead variant


def test_mimic_iv_lead_swap():
    tsec = np.arange(5000) / 500.0
    x = np.zeros((12, 5000))
    x[4, :] = np.sin(2 * np.pi * 5 * tsec)  # aVL slot (HEEDB order), amp 1
    x[5, :] = 3.0 * np.sin(2 * np.pi * 5 * tsec)  # aVF slot, amp 3
    out = preprocess(x, 500.0, PreprocessConfig(lead_order="mimic_iv_ecg"))
    # after swap, channel 4 carries former channel-5 content (larger amplitude)
    amp4 = float(np.max(np.abs(out.cleaned_signal[4][500:4500])))
    amp5 = float(np.max(np.abs(out.cleaned_signal[5][500:4500])))
    assert amp4 > 2.0 * amp5


def test_medfilt_short_and_even_signals():
    for n in (101, 100, 250):
        out = preprocess(_sig(1, seconds=n / 500.0, fs=500.0), 500.0)
        assert out.model_tensor.shape == (1, 1, 5000)


def test_resample_isclose_fs():
    from engines.ecg.preprocess import _resample_to

    x = _sig(2)
    out = _resample_to(x, 500.000001, 500, 5000)
    assert out.shape == (2, 5000)


def test_export_script_constants():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "export_ecgfounder_onnx", "scripts/export_ecgfounder_onnx.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c = mod.NET1D_CONSTANTS
    assert c == {
        "base_filters": 64,
        "ratio": 1,
        "filter_list": [64, 160, 160, 400, 400, 1024, 1024],
        "m_blocks_list": [2, 2, 2, 3, 3, 4, 4],
        "kernel_size": 16,
        "stride": 2,
        "groups_width": 16,
        "n_classes": 150,
    }
    from pathlib import Path as _P
    src = _P("scripts/export_ecgfounder_onnx.py").read_text(encoding="utf-8")
    assert "dynamo=False" in src and "weights_only=True" in src


# ---------- PR #5 threshold calibration ----------
def test_clbbb_threshold_default_03_lock_at_035():
    import inspect

    from engines.ecg.clbbb_gate import apply_gate as gate_fn
    from engines.ecg.service import ECGService as svc_cls

    assert inspect.signature(gate_fn).parameters["clbbb_threshold"].default == 0.3
    assert inspect.signature(svc_cls.analyze).parameters["clbbb_threshold"].default == 0.3
    g = apply_gate(ecg_age_years=40.0, clbbb_prob=0.35, clbbb_label_index=20)
    assert g.warning_code == "CLBBB_AGE_BIAS_LOCK" and g.ecg_age_display is None


def test_clbbb_threshold_025_not_locked_normal_qrs():
    g = apply_gate(ecg_age_years=40.0, clbbb_prob=0.25, qrs_duration_ms=90.0,
                   clbbb_label_index=20)
    assert g.warning_code is None and g.ecg_age_display == 40.0


def test_clbbb_threshold_custom_override_05():
    g = apply_gate(ecg_age_years=40.0, clbbb_prob=0.35, clbbb_threshold=0.5,
                   clbbb_label_index=20)
    assert g.warning_code is None and g.ecg_age_display == 40.0


# ---------- PR #6 beat-alignment regressions ----------
def _mock_delineate(monkeypatch, r_on, t_off):
    import neurokit2 as nk

    def fake(cleaned, rpeaks=None, sampling_rate=1000, method="dwt", **kw):
        return {}, {
            "ECG_R_Onsets": np.asarray(r_on, dtype=float),
            "ECG_T_Offsets": np.asarray(t_off, dtype=float),
        }

    monkeypatch.setattr(nk, "ecg_delineate", fake)


def test_qtc_beat_aligned_with_nan_gaps(monkeypatch):
    from engines.ecg.features_nk_hrv import _qtc_ms

    fs = 500.0
    rpeaks = np.arange(250, 250 + 8 * 500, 500)  # RR = 1.0 s
    r_on = rpeaks - 25.0
    t_off = r_on + 200.0  # QT = 400 ms exactly
    r_on_gap = r_on.copy()
    t_off_gap = t_off.copy()
    r_on_gap[1] = np.nan
    t_off_gap[3] = np.nan
    r_on_gap[4] = np.nan
    t_off_gap[4] = np.nan
    _mock_delineate(monkeypatch, r_on_gap, t_off_gap)
    warns: list[str] = []
    qtc = _qtc_ms(np.zeros(5000), fs, rpeaks, warns)
    # Old flatnonzero pairing would shift by whole cycles -> multi-second QTc.
    assert qtc == pytest.approx(400.0, abs=1.0)
    assert warns == []


def test_qtc_insufficient_valid_beats(monkeypatch):
    from engines.ecg.features_nk_hrv import _qtc_ms

    rpeaks = np.arange(250, 250 + 4 * 500, 500)
    r_on = rpeaks - 25.0
    t_off = r_on + 200.0
    r_on[1:] = np.nan  # only 1 valid beat remains
    _mock_delineate(monkeypatch, r_on, t_off)
    warns: list[str] = []
    assert _qtc_ms(np.zeros(5000), 500.0, rpeaks, warns) is None
    assert "qtc_computation_failed:insufficient_valid_beats" in warns


def test_qtc_out_of_physiological_range(monkeypatch):
    from engines.ecg.features_nk_hrv import _qtc_ms

    # QT 680 ms with RR 0.72 s -> QTcFridericia ~759 ms: out of [250,700],
    # while still respecting t_off < next rpeak ordering.
    rpeaks = np.arange(250, 250 + 6 * 360, 360)
    r_on = rpeaks - 25.0
    t_off = r_on + 340.0  # 680 ms at 500 Hz
    _mock_delineate(monkeypatch, r_on, t_off)
    warns: list[str] = []
    assert _qtc_ms(np.zeros(5000), 500.0, rpeaks, warns) is None
    assert "qtc_computation_failed:out_of_physiological_range" in warns
