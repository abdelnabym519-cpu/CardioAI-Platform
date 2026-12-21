"""Application factory. Phase 00 exposes health + catalog introspection only.

No inference endpoint exists yet because no verified model exists yet.
Adding one later = register model + product preprocessor, not rewriting the API.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .. import __version__
from ..domain.catalog import CATALOG, catalog_summary
from ..exceptions import CardioAIError
from ..logging_config import configure_logging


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

    return app


app = create_app()
