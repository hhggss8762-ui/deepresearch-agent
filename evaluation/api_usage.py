"""Record API attempts before sending them and enforce cumulative request limits."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import Lock


class RequestBudgetExceeded(RuntimeError):
    pass


@contextmanager
def exclusive_run(path: Path):
    """Keep the same batch from being executed concurrently in two processes."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another process is using {path.parent}") from exc
        else:
            import fcntl

            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"Another process is using {path.parent}") from exc
        yield


class ApiUsage:
    def __init__(self, path: Path, limits: dict[str, int] | None = None):
        self.path = path
        self.limits = limits or {}
        self.blocked: str | None = None
        self.item: str | None = None
        self._lock = Lock()
        self.attempts: Counter[str] = Counter()
        if path.exists():
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            for index, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if index < len(lines) - 1 or text.endswith("\n"):
                        raise
                    lines.pop()
                    break
                if event["event"] == "attempt":
                    self.attempts[event["provider"]] += 1
            if text and not text.endswith("\n"):
                repaired = path.with_suffix(".tmp")
                repaired.write_text("\n".join(lines) + "\n", encoding="utf-8")
                repaired.replace(path)

    def _append(self, row: dict) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            stream.write(json.dumps({"timestamp": timestamp, "item": self.item, **row}, ensure_ascii=False) + "\n")

    def reserve(self, provider: str, stage: str) -> int:
        with self._lock:
            if self.blocked is not None:
                raise RequestBudgetExceeded(f"{self.blocked} request limit reached")
            limit = self.limits.get(provider)
            if limit is not None and self.attempts[provider] >= limit:
                self.blocked = provider
                raise RequestBudgetExceeded(f"{provider} request limit reached ({limit})")
            number = self.attempts[provider] + 1
            self._append({"event": "attempt", "provider": provider, "stage": stage, "request": number})
            self.attempts[provider] = number
            return number

    def record(self, provider: str, request: int, **fields) -> None:
        with self._lock:
            self._append({"event": "result", "provider": provider, "request": request, **fields})

    def stop(self, reason: str) -> None:
        with self._lock:
            if self.blocked is None:
                self.blocked = reason
