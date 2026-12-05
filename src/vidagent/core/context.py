"""Run context shared by all agents and stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidagent.core.cache import Cache
from vidagent.core.config import REQUIRED_ROLES, Config, build_backends
from vidagent.core.scheduler import MemoryScheduler
from vidagent.core.store import ProjectStore
from vidagent.core.tracing import Tracer


@dataclass
class Context:
    config: Config
    backends: dict[str, Any]
    scheduler: MemoryScheduler
    cache: Cache
    tracer: Tracer
    store: ProjectStore

    @classmethod
    def from_config(cls, config: Config, root: Path | None = None,
                    required_roles: tuple[str, ...] = REQUIRED_ROLES) -> "Context":
        root = root or Path(config.project_root)
        tracer = Tracer()
        return cls(
            config=config,
            backends=build_backends(config, required_roles),
            scheduler=MemoryScheduler(config.memory_budget_gb, tracer),
            cache=Cache(root / ".cache", enabled=config.cache),
            tracer=tracer,
            store=ProjectStore(root),
        )

    def backend_for(self, role: str) -> Any:
        return self.backends[self.config.roles[role]]

    @property
    def p(self):
        return self.config.pipeline
