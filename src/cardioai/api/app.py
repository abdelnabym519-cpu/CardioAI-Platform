"""Application factory.

Phase 00: /health + /catalog. Step 2 adds Cardio ECG endpoints
(GET /ecg/status, POST /ecg/analyze) backed by the engines.ecg service,
lazily imported so app startup stays light and fail-closed (no weights
=> model_unavailable payload, never a fabricated result).
"""

from __future__ import annotations

from typing import Any, cast

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from .. import __version__
from ..domain.catalog import CATALOG, PLATFORM_PRODUCTS, catalog_summary
from ..exceptions import CardioAIError
from ..logging_config import configure_logging

_ecg_service: Any = None
_echo_service: Any = None
_sound_service: Any = None
_ct_service: Any = None


def get_ecg_service() -> Any:
    """Lazily build the ECG service (overridable in tests via monkeypatch)."""
    global _ecg_service
    if _ecg_service is None:
        from engines.ecg.service import ECGService

        _ecg_service = ECGService()
    return _ecg_service

def get_echo_service() -> Any:
    """Lazily build the Echo service (overridable in tests via monkeypatch)."""
    global _echo_service
    if _echo_service is None:
        from engines.echo.service import EchoService

        _echo_service = EchoService()
    return _echo_service


def get_sound_service() -> Any:
    """Lazily build the Sound service (overridable in tests via monkeypatch)."""
    global _sound_service
    if _sound_service is None:
        from engines.sound.service import SoundService

        _sound_service = SoundService()
    return _sound_service


def get_ct_service() -> Any:
    """Lazily build the CT service (overridable in tests via monkeypatch)."""
    global _ct_service
    if _ct_service is None:
        from engines.ct.service import CTService

        _ct_service = CTService()
    return _ct_service


def _models_registered_count() -> int:
    import json as _json
    from pathlib import Path as _Path

    registry = _Path(__file__).resolve().parents[3] / "models" / "registry.json"
    try:
        data = _json.loads(registry.read_text(encoding="utf-8"))
        return len(data.get("models", []))
    except Exception:  # noqa: BLE001 - health must never 500 on registry issues
        return 0


def _index_html() -> str:
    from pathlib import Path as _Path

    path = _Path(__file__).resolve().parent / "static" / "index.html"
    return path.read_text(encoding="utf-8")


def create_app() -> FastAPI:
    configure_logging("INFO")
    app = FastAPI(
        title="CardioAI Platform",
        version=__version__,
        description="Academic foundation (Phase 00). No clinical use. No bundled models.",
    )

    @app.exception_handler(CardioAIError)
    async def _cardioai_error(_req, exc: CardioAIError):  # type: ignore[no-untyped-def]
        return JSONResponse(
            status_code=exc.http_status, content={"error": exc.code, "message": str(exc)}
        )

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(content=_index_html())

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "models_registered": _models_registered_count(),
            "models_loaded": get_ecg_service().loaded_count()
            + get_echo_service().loaded_count()
            + get_sound_service().loaded_count()
            + get_ct_service().loaded_count(),
            "max_loaded_sessions": get_ecg_service()._session_manager.max_loaded_sessions,
            "note": "Registered = entries in models/registry.json; loaded = live ONNX sessions",
        }

    @app.get("/catalog")
    def catalog() -> dict[str, object]:
        return {
            "products": catalog_summary(),
            "total_target_functions": sum(len(v) for v in CATALOG.values()),
            "status": "target-only — not implemented, not clinically validated",
            "functions": {p.value: list(fns) for p, fns in CATALOG.items()},
        }

    @app.get("/platform/products")
    def platform_products() -> dict[str, Any]:
        svc = get_ecg_service()
        products = []
        for prod in PLATFORM_PRODUCTS:
            item = dict(prod)
            if prod["id"] == "ecg":
                item["loaded_sessions"] = svc.loaded_count()
            elif prod["id"] == "echo":
                item["loaded_sessions"] = get_echo_service().loaded_count()
            elif prod["id"] == "sound":
                item["loaded_sessions"] = get_sound_service().loaded_count()
            elif prod["id"] == "ct":
                item["loaded_sessions"] = get_ct_service().loaded_count()
            else:
                item["loaded_sessions"] = 0
            products.append(item)
        return {"products": products}

    @app.post("/runtime/unload")
    def runtime_unload() -> dict[str, Any]:
        svc = get_ecg_service()
        released = list(svc.unload_all())
        for key in get_echo_service().unload_all():
            if key not in released:
                released.append(key)
        for key in get_sound_service().unload_all():
            if key not in released:
                released.append(key)
        for key in get_ct_service().unload_all():
            if key not in released:
                released.append(key)
        return {
            "released": released,
            "models_loaded": svc.loaded_count()
            + get_echo_service().loaded_count()
            + get_sound_service().loaded_count()
            + get_ct_service().loaded_count(),
            "max_loaded_sessions": svc._session_manager.max_loaded_sessions,
        }

    @app.post("/echo/analyze")
    def echo_analyze(payload: dict[str, Any]) -> JSONResponse:
        import numpy as np

        if "video" not in payload:
            return JSONResponse(
                status_code=422,
                content={
                    "error": "VALIDATION_ERROR",
                    "message": "payload requires 'video'",
                },
            )
        try:
            video = np.asarray(payload["video"], dtype=float)
            result = get_echo_service().analyze(video)
        except (TypeError, ValueError) as exc:
            return JSONResponse(
                status_code=422,
                content={"error": "VALIDATION_ERROR", "message": str(exc)},
            )
        return JSONResponse(status_code=200, content=result)

    @app.post("/sound/analyze")
    def sound_analyze(payload: dict[str, Any]) -> JSONResponse:
        import numpy as np

        if "logmel" not in payload:
            return JSONResponse(
                status_code=422,
                content={
                    "error": "VALIDATION_ERROR",
                    "message": "payload requires 'logmel'",
                },
            )
        try:
            logmel = np.asarray(payload["logmel"], dtype=float)
            result = get_sound_service().analyze(logmel)
        except (TypeError, ValueError) as exc:
            return JSONResponse(
                status_code=422,
                content={"error": "VALIDATION_ERROR", "message": str(exc)},
            )
        return JSONResponse(status_code=200, content=result)

    @app.post("/ct/analyze")
    def ct_analyze(payload: dict[str, Any]) -> JSONResponse:
        import numpy as np

        if "ct_slice" not in payload:
            return JSONResponse(
                status_code=422,
                content={
                    "error": "VALIDATION_ERROR",
                    "message": "payload requires 'ct_slice'",
                },
            )
        try:
            ct_slice = np.asarray(payload["ct_slice"], dtype=float)
            threshold = (
                float(payload["threshold"]) if "threshold" in payload else None
            )
            result = get_ct_service().analyze(ct_slice, threshold=threshold)
        except (TypeError, ValueError) as exc:
            return JSONResponse(
                status_code=422,
                content={"error": "VALIDATION_ERROR", "message": str(exc)},
            )
        return JSONResponse(status_code=200, content=result)

    @app.get("/ecg/status")
    def ecg_status() -> dict[str, Any]:
        return cast(dict[str, Any], get_ecg_service().status())

    @app.post("/ecg/analyze")
    def ecg_analyze(payload: dict[str, Any]) -> JSONResponse:
        import numpy as np

        if "signal" not in payload or "sampling_rate_hz" not in payload:
            return JSONResponse(
                status_code=422,
                content={
                    "error": "VALIDATION_ERROR",
                    "message": "payload requires 'signal' and 'sampling_rate_hz'",
                },
            )
        try:
            signal = np.asarray(payload["signal"], dtype=float)
            result = get_ecg_service().analyze(
                signal,
                float(payload["sampling_rate_hz"]),
                variant=str(payload.get("variant", "12_lead")),
                ecg_age_years=payload.get("ecg_age_years"),
                qrs_duration_ms=payload.get("qrs_duration_ms"),
                clbbb_threshold=float(payload.get("clbbb_threshold", 0.3)),
            )
        except (TypeError, ValueError) as exc:
            return JSONResponse(
                status_code=422,
                content={"error": "VALIDATION_ERROR", "message": str(exc)},
            )
        return JSONResponse(status_code=200, content=result)

    return app


app = create_app()
