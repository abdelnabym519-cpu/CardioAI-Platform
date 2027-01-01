"""Shared CPU memory/session manager for ONNX runners (16 GB target).

Thread-safe registry with LRU eviction: at most `max_loaded_sessions`
runners stay loaded (env CARDIOAI_MAX_LOADED_SESSIONS, default 2 so both
ECG variants can coexist on CPU). Evicted runners get .unload()/.close()
called and gc.collect() runs so RAM is actually reclaimed.
"""

from __future__ import annotations

import gc
import os
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

DEFAULT_MAX_LOADED_SESSIONS = 2


def _env_max_loaded() -> int:
    raw = os.environ.get("CARDIOAI_MAX_LOADED_SESSIONS", "")
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_LOADED_SESSIONS
    return value if value >= 1 else DEFAULT_MAX_LOADED_SESSIONS


def _unload_runner(runner: Any) -> None:
    for hook in ("unload", "close", "release"):
        fn = getattr(runner, hook, None)
        if callable(fn):
            fn()
            break
    gc.collect()


class SessionManager:
    """LRU-capped, thread-safe registry of loaded model runners."""

    def __init__(self, max_loaded_sessions: int | None = None) -> None:
        self._max = max_loaded_sessions if max_loaded_sessions is not None else _env_max_loaded()
        if self._max < 1:
            raise ValueError("max_loaded_sessions must be >= 1")
        self._runners: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()
        self._execution_lock = threading.Lock()

    @property
    def max_loaded_sessions(self) -> int:
        return self._max

    @contextmanager
    def inference_lock(self) -> Iterator[None]:
        """Sequential-execution lock: one model's inference at a time (CPU)."""
        with self._execution_lock:
            yield

    def register(self, key: str, runner: Any) -> None:
        with self._lock:
            self._runners[key] = runner
            self._runners.move_to_end(key)
            while len(self._runners) > self._max:
                old_key, old_runner = self._runners.popitem(last=False)
                _unload_runner(old_runner)

    def get(self, key: str) -> Any | None:
        with self._lock:
            runner = self._runners.get(key)
            if runner is not None:
                self._runners.move_to_end(key)
            return runner

    def loaded_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._runners.values() if bool(getattr(r, "is_loaded", True)))

    def loaded_keys(self) -> list[str]:
        with self._lock:
            return list(self._runners.keys())

    def unload(self, key: str) -> bool:
        with self._lock:
            runner = self._runners.pop(key, None)
            if runner is None:
                return False
            _unload_runner(runner)
            return True

    def unload_all(self) -> list[str]:
        with self._lock:
            keys = list(self._runners.keys())
            runners = list(self._runners.values())
            self._runners.clear()
            for runner in runners:
                _unload_runner(runner)
            return keys


# Process-wide shared manager (default cap from env, 2).
default_session_manager = SessionManager()
