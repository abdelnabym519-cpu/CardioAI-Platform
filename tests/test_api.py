from fastapi.testclient import TestClient

from cardioai.api.app import create_app

client = TestClient(create_app())


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["models_loaded"] == 0


def test_catalog_reports_48_targets_not_implemented():
    r = client.get("/catalog")
    assert r.status_code == 200
    body = r.json()
    assert body["total_target_functions"] == 48
    assert "not implemented" in body["status"]
