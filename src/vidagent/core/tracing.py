"""JSONL tracing: every stage and model call gets one line with timing and outcome."""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

log = logging.getLogger("vidagent")


class Tracer:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.stats: dict[str, int] = {}

    def set_path(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, name: str, **attrs: Any) -> None:
        self.stats[f"{kind}:{name}"] = self.stats.get(f"{kind}:{name}", 0) + 1
        if self.path is None:
            return
        rec = {"ts": round(time.time(), 3), "kind": kind, "name": name, **attrs}
        with self.path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    @contextmanager
    def span(self, kind: str, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        extra: dict[str, Any] = {}
        t0 = time.perf_counter()
        if kind == "stage":
            log.info("▶ %s", name)
        try:
            yield extra
        except Exception as e:
            self.event(kind, name, dur_ms=int((time.perf_counter() - t0) * 1000), ok=False,
                       error=f"{type(e).__name__}: {e}", **attrs, **extra)
            raise
        self.event(kind, name, dur_ms=int((time.perf_counter() - t0) * 1000), ok=True, **attrs, **extra)
