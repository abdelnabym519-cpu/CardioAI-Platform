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
    assert active == ["ecg"]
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
