"""Project directory layout and atomic state persistence."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from vidagent.schemas import Project


class ProjectStore:
    """runs/<project_id>/
         project.json   full state, rewritten after every step (resumable)
         trace.jsonl    per-call trace
         assets/{portraits,keyframes,videos,frames,edit}/
    """

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_id() -> str:
        return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]

    def dir(self, project: Project) -> Path:
        return self.root / project.id

    def asset_dir(self, project: Project, kind: str) -> Path:
        d = self.dir(project) / "assets" / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, project: Project) -> Path:
        d = self.dir(project)
        d.mkdir(parents=True, exist_ok=True)
        p = d / "project.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(project.model_dump_json(indent=2))
        tmp.replace(p)
        return p

    @staticmethod
    def load(project_dir: Path) -> Project:
        return Project.model_validate_json((project_dir / "project.json").read_text())
