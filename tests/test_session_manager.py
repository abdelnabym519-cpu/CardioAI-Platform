"""PR #7 tests: shared session manager + platform endpoints."""

import threading

from cardioai.runtime.session_manager import SessionManager


class FakeRunner:
    def __init__(self, name):
        self.name = name
        self.unloaded = False
        self._loaded = True

    @property
    def is_loaded(self):
        return self._loaded

    def unload(self):
        self.unloaded = True
        self._loaded = False


def test_lru_eviction_max_1():
    m = SessionManager(max_loaded_sessions=1)
    a, b = FakeRunner("a"), FakeRunner("b")
    m.register("a", a)
    m.register("b", b)
    assert a.unloaded is True and b.unloaded is False
    assert m.loaded_keys() == ["b"] and m.loaded_count() == 1


def test_lru_eviction_max_2_and_touch():
    m = SessionManager(max_loaded_sessions=2)
    a, b, c = FakeRunner("a"), FakeRunner("b"), FakeRunner("c")
    m.register("a", a)
    m.register("b", b)
    m.get("a")  # touch a -> b becomes LRU
    m.register("c", c)
    assert b.unloaded is True and a.unloaded is False
    assert set(m.loaded_keys()) == {"a", "c"}


def test_unload_all_invokes_hooks():
    m = SessionManager(max_loaded_sessions=2)
    a, b = FakeRunner("a"), FakeRunner("b")
    m.register("a", a)
    m.register("b", b)
    released = m.unload_all()
    assert set(released) == {"a", "b"}
    assert a.unloaded and b.unloaded and m.loaded_count() == 0


def test_thread_safe_concurrent_register():
    m = SessionManager(max_loaded_sessions=50)
    errors = []

    def worker(n):
        try:
            for i in range(20):
                m.register(f"k{n}-{i}", FakeRunner(f"{n}-{i}"))
                m.loaded_count()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    assert m.loaded_count() == 50


def test_platform_products_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod
    from engines.ecg.service import ECGService

    monkeypatch.setattr(appmod, "get_ecg_service", lambda: ECGService())
    client = TestClient(appmod.create_app())
    r = client.get("/platform/products")
    assert r.status_code == 200
    products = r.json()["products"]
    assert [p["id"] for p in products] == [
        "ecg",
        "echo",
        "sound",
        "ct",
        "mri",
        "valve",
        "structure",
        "monitor",
    ]
    active = [p["id"] for p in products if p["status"] == "active"]
    assert active == ["ecg", "echo", "sound", "ct"]  # echo PR#9, sound PR#10, ct PR#11
    valve = next(p for p in products if p["id"] == "valve")
    assert valve["depends_on"] == ["echo"]
    assert all("loaded_sessions" in p for p in products)


def test_runtime_unload_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod
    from engines.ecg.service import ECGService

    fake = FakeRunner("ecg")
    svc = ECGService(runner=fake, session_manager=SessionManager(max_loaded_sessions=2))
    monkeypatch.setattr(appmod, "get_ecg_service", lambda: svc)
    client = TestClient(appmod.create_app())
    r = client.post("/runtime/unload")
    assert r.status_code == 200
    body = r.json()
    assert body["models_loaded"] == 0
    assert fake.unloaded is True
    h = client.get("/health").json()
    assert h["models_registered"] == 2 and h["max_loaded_sessions"] >= 1


def test_ecg_service_eviction_under_max_1_via_api(monkeypatch):
    """Regression: max=1 must evict 12_lead when 1_lead loads; unload reports keys."""
    import numpy as np
    from fastapi.testclient import TestClient

    import cardioai.api.app as appmod
    from engines.ecg.service import ECGService

    monkeypatch.setenv("CARDIOAI_MAX_LOADED_SESSIONS", "1")
    manager = SessionManager()  # reads env -> max 1
    assert manager.max_loaded_sessions == 1

    class LiveFake(FakeRunner):
        def predict(self, tensor):
            self._loaded = True
            return np.zeros((1, 150), dtype=np.float32)

    svc = ECGService(session_manager=manager)
    fake12 = LiveFake("12")
    svc._runners["12_lead"] = fake12
    manager.register("ecg:12_lead", fake12)
    monkeypatch.setattr(appmod, "get_ecg_service", lambda: svc)
    client = TestClient(appmod.create_app())

    import neurokit2 as nk

    base = np.asarray(nk.ecg_simulate(duration=10, sampling_rate=500, random_state=1), dtype=float)
    sig12 = np.tile(base, (12, 1))
    sig1 = np.tile(base, (1, 1))

    r = client.post("/ecg/analyze", json={
        "signal": sig12.tolist(), "sampling_rate_hz": 500, "variant": "12_lead"})
    assert r.status_code == 200
    assert client.get("/health").json()["models_loaded"] == 1

    fake1 = LiveFake("1")
    svc._runners["1_lead"] = fake1
    manager.register("ecg:1_lead", fake1)  # what _get_runner does for built runners
    r = client.post("/ecg/analyze", json={
        "signal": sig1.tolist(), "sampling_rate_hz": 500, "variant": "1_lead"})
    assert r.status_code == 200
    health = client.get("/health").json()
    assert health["models_loaded"] == 1 and health["max_loaded_sessions"] == 1
    assert fake12.unloaded is True  # evicted -> unload() hook fired

    r = client.post("/runtime/unload")
    body = r.json()
    assert body["models_loaded"] == 0
    assert body["released"], "released must be non-empty after a load"
    assert "ecg:1_lead" in body["released"]
