"""Registry loading. Phase 00 ships an EMPTY registry (zero models)."""

from __future__ import annotations

import json
from pathlib import Path

from ..exceptions import RegistryError
from .schemas import ModelRegistry


def load_registry(path: Path) -> ModelRegistry:
    if not path.exists():
        raise RegistryError(f"registry file not found: {path}")
    try:
        return ModelRegistry.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except Exception as exc:
        raise RegistryError(f"invalid registry {path}: {exc}") from exc
