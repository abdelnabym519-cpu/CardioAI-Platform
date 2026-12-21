# Contributing

1. Branch from `main`; one concern per PR. 2. `pip install -e ".[dev]"`, then `ruff check src tests`, `mypy src`, `pytest` — all must pass.
3. Respect layer boundaries (`docs/ARCHITECTURE.md`); `test_architecture.py` will reject violations.
4. **Model changes follow `docs/MODEL_GOVERNANCE.md`** — provenance + license + sha256 before any code.
   Never commit `.onnx` weights (CI enforces). 5. Update docs in the same PR as code.
