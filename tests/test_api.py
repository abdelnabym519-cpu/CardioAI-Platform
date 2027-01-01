from fastapi.testclient import TestClient

from cardioai.api.app import create_app

client = TestClient(create_app())


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["models_loaded"] == 0  # no runner loaded at startup (contract kept)
    assert body["models_registered"] == 2  # ECGFounder 12-lead + 1-lead registered


def test_index_serves_html_ui():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "ECG Workbench" in r.text


def test_catalog_reports_48_targets_not_implemented():
    r = client.get("/catalog")
    assert r.status_code == 200
    body = r.json()
    assert body["total_target_functions"] == 48
    assert "not implemented" in body["status"]
