"""Web UI backend: create projects, follow progress, edit shots, re-run only what changed.

  uv run vidagent ui            # http://127.0.0.1:7860

One pipeline runs at a time (a global lock), since models share unified memory.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from vidagent.core.config import Config
from vidagent.core.context import Context
from vidagent.core.env import load_dotenv, missing_keys
from vidagent.core.store import ProjectStore
from vidagent.pipelines.idea2video import STAGES, Idea2Video
from vidagent.schemas import Project

log = logging.getLogger("vidagent")
WEB = Path(__file__).parent / "web"

SHOT_FIELDS = {"shot_size", "camera", "duration_s", "action", "dialogue", "sound", "image_prompt", "video_prompt",
               "negative_prompt"}
CHAR_FIELDS = {"name", "appearance", "personality"}


@dataclass
class Job:
    project_id: str
    config: str
    until: str | None
    state: str = "queued"  # queued | running | paused | done | error
    stage: str | None = None
    done_stages: list[str] = field(default_factory=list)
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None


class Runner:
    def __init__(self, home: Path):
        self.home = home
        self.root = home / "runs"
        self.store = ProjectStore(self.root)
        self.jobs: dict[str, Job] = {}
        self.run_lock = threading.Lock()

    def busy(self, pid: str) -> bool:
        j = self.jobs.get(pid)
        return bool(j and j.state in ("queued", "running"))

    def start(self, pr: Project, config: str, until: str | None) -> Job:
        if self.busy(pr.id):
            raise HTTPException(409, "该项目正在运行")
        job = Job(project_id=pr.id, config=config, until=until)
        self.jobs[pr.id] = job
        threading.Thread(target=self._work, args=(job,), daemon=True).start()
        return job

    def _work(self, job: Job) -> None:
        with self.run_lock:
            job.state = "running"
            try:
                pr = self.store.load(self.root / job.project_id)
                pipe = Idea2Video(Context.from_config(Config.load(job.config), self.root))

                def on_stage(stage: str, ev: str) -> None:
                    job.stage = stage
                    if ev == "done" and stage not in job.done_stages:
                        job.done_stages.append(stage)

                pipe.run(pr, until=job.until, on_stage=on_stage)
                job.state = "paused" if job.until and job.until != STAGES[-1] else "done"
            except Exception as e:  # surface to the UI instead of dying silently
                log.error("job %s failed:\n%s", job.project_id, traceback.format_exc())
                job.state, job.error = "error", f"{type(e).__name__}: {e}"
            finally:
                job.finished = time.time()

    def load(self, pid: str) -> Project:
        pdir = self.root / pid
        if not (pdir / "project.json").exists():
            raise HTTPException(404, "项目不存在")
        return self.store.load(pdir)

    def guard_idle(self, pid: str) -> None:
        if self.busy(pid):
            raise HTTPException(409, "运行中，请等待完成后再修改")


class NewProject(BaseModel):
    idea: str
    config: str = "demo"
    until: str | None = None


class Resume(BaseModel):
    until: str | None = None


def create_app(home: Path) -> FastAPI:
    load_dotenv(home / ".env")
    runner = Runner(home)
    app = FastAPI(title="vidagent")

    def config_path(name: str) -> Path:
        p = (home / "configs" / f"{name}.yaml").resolve()
        if p.parent != (home / "configs").resolve() or not p.exists():
            raise HTTPException(400, f"未知配置: {name}")
        return p

    @app.get("/api/configs")
    def configs() -> list[dict[str, Any]]:
        out = []
        for p in sorted((home / "configs").glob("*.yaml")):
            first = next((ln.lstrip("# ").strip() for ln in p.read_text().splitlines() if ln.startswith("#")), "")
            load_dotenv(home / ".env")  # pick up keys added while the server runs
            out.append({"name": p.stem, "description": first, "missing_keys": missing_keys(p)})
        return out

    @app.get("/api/projects")
    def projects() -> list[dict[str, Any]]:
        out = []
        for d in sorted(runner.root.glob("*/project.json"), reverse=True):
            try:
                pr = ProjectStore.load(d.parent)
            except Exception:
                continue
            job = runner.jobs.get(pr.id)
            out.append({"id": pr.id, "title": pr.style.title if pr.style else pr.idea[:24], "idea": pr.idea,
                        "shots": len(pr.shots), "final": pr.final_video,
                        "state": job.state if job else ("done" if pr.final_video else "idle")})
        return out

    @app.post("/api/projects")
    def create(body: NewProject) -> dict[str, Any]:
        if not body.idea.strip():
            raise HTTPException(400, "请输入创意")
        if body.until and body.until not in STAGES:
            raise HTTPException(400, "until 无效")
        cfg = config_path(body.config)
        load_dotenv(home / ".env")
        if miss := missing_keys(cfg):
            raise HTTPException(400, f"缺少 API 密钥：{', '.join(miss)}。写到 {home / '.env'} 后重试")
        pr = Project(id=runner.store.new_id(), idea=body.idea.strip(), config_path=str(cfg))
        runner.store.save(pr)
        runner.start(pr, str(cfg), body.until)
        return {"id": pr.id}

    @app.get("/api/projects/{pid}")
    def get(pid: str) -> dict[str, Any]:
        pr = runner.load(pid)
        job = runner.jobs.get(pid)
        return {"project": pr.model_dump(mode="json"), "job": asdict(job) if job else None, "stages": STAGES,
                "config": Path(pr.config_path).stem}

    @app.post("/api/projects/{pid}/resume")
    def resume(pid: str, body: Resume) -> dict[str, Any]:
        pr = runner.load(pid)
        job = runner.start(pr, pr.config_path, body.until)
        return asdict(job)

    @app.patch("/api/projects/{pid}/shots/{sid}")
    def edit_shot(pid: str, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        runner.guard_idle(pid)
        pr = runner.load(pid)
        shot = next((s for s in pr.shots if s.id == sid), None)
        if not shot:
            raise HTTPException(404, "镜头不存在")
        changes = {k: v for k, v in body.items() if k in SHOT_FIELDS and getattr(shot, k) != v}
        for k, v in changes.items():
            setattr(shot, k, float(v) if k == "duration_s" else v)
        if changes.keys() & {"video_prompt", "image_prompt", "negative_prompt"}:
            shot.attempts = 0
            shot.feedback.append("人工修改了提示词")
        runner.store.save(pr)
        return {"changed": sorted(changes)}

    @app.post("/api/projects/{pid}/shots/{sid}/reroll")
    def reroll(pid: str, sid: str) -> dict[str, Any]:
        runner.guard_idle(pid)
        pr = runner.load(pid)
        shot = next((s for s in pr.shots if s.id == sid), None)
        if not shot:
            raise HTTPException(404, "镜头不存在")
        shot.reroll += 1
        shot.attempts = 0
        runner.store.save(pr)
        return asdict(runner.start(pr, pr.config_path, None))

    @app.patch("/api/projects/{pid}/characters/{cid}")
    def edit_char(pid: str, cid: str, body: dict[str, Any]) -> dict[str, Any]:
        runner.guard_idle(pid)
        pr = runner.load(pid)
        c = pr.character(cid)
        if not c:
            raise HTTPException(404, "角色不存在")
        changes = {k: v for k, v in body.items() if k in CHAR_FIELDS and getattr(c, k) != v}
        for k, v in changes.items():
            setattr(c, k, v)
        runner.store.save(pr)
        return {"changed": sorted(changes)}

    @app.get("/api/projects/{pid}/trace")
    def trace(pid: str, limit: int = 300) -> list[dict[str, Any]]:
        import json

        p = runner.root / pid / "trace.jsonl"
        if not p.exists():
            return []
        lines = p.read_text().splitlines()[-limit:]
        return [json.loads(ln) for ln in lines if ln.strip()]

    @app.get("/files/{pid}/{path:path}")
    def files(pid: str, path: str) -> FileResponse:
        base = (runner.root / pid).resolve()
        target = (base / path).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(404)
        return FileResponse(target, headers={"Cache-Control": "no-cache"})

    @app.get("/")
    def index() -> HTMLResponse:
        # cache-bust static assets by mtime so a reload always picks up frontend edits
        html = (WEB / "index.html").read_text()
        for name in ("app.js", "app.css"):
            html = html.replace(f"/static/{name}", f"/static/{name}?v={int((WEB / name).stat().st_mtime)}")
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def serve(home: Path, host: str = "127.0.0.1", port: int = 7860) -> None:
    import os

    import uvicorn

    os.chdir(home)  # relative paths in configs (workflows/, runs/) resolve against the project home
    print(f"vidagent UI → http://{host}:{port}")
    uvicorn.run(create_app(home), host=host, port=port, log_level="warning")
