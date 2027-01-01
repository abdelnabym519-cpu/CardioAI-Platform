"""Application factory.

Phase 00: /health + /catalog. Step 2 adds Cardio ECG endpoints
(GET /ecg/status, POST /ecg/analyze) backed by the engines.ecg service,
lazily imported so app startup stays light and fail-closed (no weights
=> model_unavailable payload, never a fabricated result).
"""

from __future__ import annotations

from typing import Any, cast

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .. import __version__
from ..domain.catalog import CATALOG, catalog_summary
from ..exceptions import CardioAIError
from ..logging_config import configure_logging

_ecg_service: Any = None


def get_ecg_service() -> Any:
    """Lazily build the ECG service (overridable in tests via monkeypatch)."""
    global _ecg_service
    if _ecg_service is None:
        from engines.ecg.service import ECGService

        _ecg_service = ECGService()
    return _ecg_service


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

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "models_loaded": 0,
            "note": "Phase 00: no model weights registered or loaded",
        }

    @app.get("/catalog")
    def catalog() -> dict[str, object]:
        return {
            "products": catalog_summary(),
            "total_target_functions": sum(len(v) for v in CATALOG.values()),
            "status": "target-only — not implemented, not clinically validated",
            "functions": {p.value: list(fns) for p, fns in CATALOG.items()},
        }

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
            )
        except (TypeError, ValueError) as exc:
            return JSONResponse(
                status_code=422,
                content={"error": "VALIDATION_ERROR", "message": str(exc)},
            )
        return JSONResponse(status_code=200, content=result)

    return app


app = create_app()
