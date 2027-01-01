"""Central configuration (12-factor style, env-prefixed CARDIOAI_)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CARDIOAI_", env_file=".env", extra="ignore")
    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")
    model_store_dir: Path = Field(default=Path("models/artifacts"))
    model_registry_path: Path = Field(default=Path("models/registry.yaml"))
    onnx_providers: tuple[str, ...] = Field(default=("CPUExecutionProvider",))
    onnx_intra_threads: int = Field(default=4, ge=1, le=32)
    onnx_inter_threads: int = Field(default=1, ge=1, le=8)
    request_timeout_s: float = Field(default=60.0, gt=0)
    max_loaded_sessions: int = Field(default=2, ge=1, le=16)  # env CARDIOAI_MAX_LOADED_SESSIONS


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
