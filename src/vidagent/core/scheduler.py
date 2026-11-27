"""Unified-memory scheduler.

48GB is not enough to keep an LLM, a VLM, an image model and a video model
resident at once. Every backend declares `mem_gb`; before a backend is used the
scheduler evicts least-recently-used residents until it fits the budget.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from vidagent.backends.base import Backend
    from vidagent.core.tracing import Tracer

log = logging.getLogger("vidagent")


class MemoryScheduler:
    def __init__(self, budget_gb: float, tracer: Tracer):
        self.budget_gb = budget_gb
        self.tracer = tracer
        self.resident: OrderedDict[str, Backend] = OrderedDict()

    def used_gb(self) -> float:
        return sum(b.mem_gb for b in self.resident.values())

    def _key(self, b: Backend) -> str:
        # backends that share a server and memory pool (e.g. one ComfyUI) share a key
        return b.memory_key()

    @contextmanager
    def use(self, backend: Backend) -> Iterator[Backend]:
        key = self._key(backend)
        if key in self.resident:
            self.resident.move_to_end(key)
        else:
            if backend.mem_gb > self.budget_gb:
                log.warning("%s needs %.0fGB > budget %.0fGB", backend.name, backend.mem_gb, self.budget_gb)
            while self.resident and self.used_gb() + backend.mem_gb > self.budget_gb:
                ek, evicted = self.resident.popitem(last=False)
                log.info("  ⇣ unload %s (%.0fGB)", evicted.name, evicted.mem_gb)
                self.tracer.event("scheduler", "unload", backend=ek)
                evicted.unload()
            backend.load()
            self.resident[key] = backend
            self.tracer.event("scheduler", "load", backend=key, used_gb=self.used_gb())
        yield backend

    def release_all(self) -> None:
        while self.resident:
            _, b = self.resident.popitem(last=False)
            b.unload()
