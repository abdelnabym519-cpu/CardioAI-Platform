# CardioAI Platform

Independent cardiovascular AI platform: **8 products, 48 target functions** (see
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)). Academic, non-commercial graduation project.
**Not a medical device. No clinical validation. No model weights are included.**

## Phase 00 status — engineering foundation only
Modular monolith (Python 3.11) with: product/function catalog, model-registry schema with
fail-closed provenance gates, product-agnostic ONNX CPU inference contracts, structured JSON
logging, FastAPI health/catalog endpoints, tests + CI. **Zero models registered, zero inference.**

## Quickstart (Windows 10/11, Intel CPU, 16 GB RAM — CPU only, no CUDA)
```powershell
py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest            # catalog/registry/API/architecture tests
cardioai health   # {"status": "ok", "models_loaded": 0}
uvicorn cardioai.api.app:app --host 127.0.0.1 --port 8000   # /health, /catalog
```

## Layout
`src/cardioai/{domain,models,inference,products,api}` · `models/registry.json` (empty by design) ·
`docs/` (architecture, governance, schema, roadmap) · `tests/`

## Definition of Done (Phase 00)
- [x] Documented architecture with dependency rules
- [x] 8 products / 48 target functions represented as targets (not claimed implemented)
- [x] Shared inference interfaces defined (`inference/contracts.py`)
- [x] Model registration + provenance rules (`docs/MODEL_GOVERNANCE.md`, schema-enforced)
- [x] ONNX CPU execution architecture (fail-closed `OnnxCpuRunner`)
- [x] No model weights added; no fake `.onnx` files
- [x] Automated tests + static checks (ruff/mypy) + CI
- [ ] Evidence-based final report (test outputs, audit) — recorded at phase close in the PR
