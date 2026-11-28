"""
Persistent State Store — crash-safe JSON key/value storage.

Used for runtime safety state that must survive restarts (day-start equity,
peak equity, circuit-breaker timers, trailing-stop bookkeeping, ...).

Writes are atomic (temp file + os.replace) so a crash mid-write can never
leave a half-written/corrupt state file behind.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from loguru import logger


class StateStore:
    """Thread-safe, atomically persisted JSON dictionary."""

    def __init__(self, path: Path | str | None):
        """``path=None`` gives a purely in-memory store (used by tests)."""
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path is None:
            return {}
        try:
            if self.path.exists():
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
                logger.warning(f"State file {self.path.name} is not a JSON object — starting fresh")
        except Exception as e:
            logger.warning(f"Could not read state file {self.path.name} ({e}) — starting fresh")
        return {}

    def _flush(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, default=str)
            os.replace(tmp, self.path)
        except Exception as e:
            logger.error(f"Failed to persist state file {self.path.name}: {e}")

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._flush()

    def update(self, values: dict[str, Any]) -> None:
        with self._lock:
            self._data.update(values)
            self._flush()

    def delete(self, key: str) -> None:
        with self._lock:
            if key in self._data:
                del self._data[key]
                self._flush()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data, default=str))
