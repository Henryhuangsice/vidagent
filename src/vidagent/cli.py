"""vidagent CLI.

  vidagent run "一个女孩在雨后的街道找回走失的橘猫" -c configs/mock.yaml
  vidagent run "..." -c configs/local.yaml --until storyboard   # pause to edit the storyboard
  vidagent resume runs/<id>                                      # continue / redo only what changed
  vidagent status runs/<id>
  vidagent lvqa run -c configs/lvqa_mlx.yaml -m blind uniform-32 agent   # long-video QA benchmark
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vidagent.core.config import Config
from vidagent.core.context import Context
from vidagent.core.store import ProjectStore
from vidagent.pipelines.idea2video import STAGES, Idea2Video


def _pipeline(config_path: str, root: str | None) -> Idea2Video:
    from vidagent.core.env import missing_keys

    if miss := missing_keys(Path(config_path)):
        raise SystemExit(f"缺少 API 密钥：{', '.join(miss)}（写到 .env，参考 .env.example）")
    cfg = Config.load(config_path)
    return Idea2Video(Context.from_config(cfg, Path(root) if root else None))


def cmd_run(a) -> int:
    pipe = _pipeline(a.config, a.root)
    pr = pipe.new_project(a.idea, str(Path(a.config).resolve()))
    print(f"project: {pipe.ctx.store.dir(pr)}")
    pipe.run(pr, until=a.until)
    return 0


def cmd_resume(a) -> int:
    pdir = Path(a.project)
    pr = ProjectStore.load(pdir)
    pipe = _pipeline(a.config or pr.config_path, a.root or str(pdir.parent))
    pipe.run(pr, until=a.until)
    return 0


def cmd_status(a) -> int:
    pr = ProjectStore.load(Path(a.project))
    print(f"{pr.id}  {pr.style.title if pr.style else '(no script yet)'}")
    print(f"idea: {pr.idea}")
    for c in pr.characters:
        print(f"  [char] {c.id:8} {c.name}  portrait={'✓' if c.portrait else '-'}")
    for s in pr.shots:
        score = f"{s.score:.1f}" if s.score is not None else "-"
        print(f"  [shot] {s.id} {s.status.value:12} score={score:4} tries={s.attempts} {s.shot_size}/{s.camera}: {s.action[:60]}")
    print(f"final: {pr.final_video or '-'}")
    return 0


def cmd_ui(a) -> int:
    from vidagent.server import serve

    serve(Path(a.home).resolve(), a.host, a.port)
    return 0


def cmd_lvqa(a) -> int:
    from vidagent.longvideo import evaluate

    if a.action == "report":
        print(evaluate.report(Path(a.target or "runs/lvqa")))
        return 0
    runner = evaluate.Runner(a.config, Path(a.out) if a.out else None)
    if a.n_videos:
        runner.cfg.lvqa["n_videos"] = a.n_videos
    if a.action == "fetch":
        from vidagent.longvideo.data import HF
        import httpx

        root = runner.data.root
        for name, rel in (("test.parquet", "videomme/test-00000-of-00001.parquet"), ("subtitle.zip", "subtitle.zip")):
            if not (root / name).exists():
                (root / name).write_bytes(httpx.get(f"{HF}/{rel}", follow_redirects=True, timeout=600).content)
        for v in dict.fromkeys(q.video for q in runner.subset()):
            print(v, runner.data.fetch(v))
        return 0
    runner.run(a.methods, limit_videos=a.limit, offset=a.offset)
    print(evaluate.report(runner.out))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vidagent")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="start a new project from an idea")
    r.add_argument("idea")
    r.add_argument("-c", "--config", default="configs/mock.yaml")
    r.add_argument("--root", help="projects root (default: config.project_root)")
    r.add_argument("--until", choices=STAGES)
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("resume", help="continue a project; only changed items are regenerated")
    s.add_argument("project")
    s.add_argument("-c", "--config")
    s.add_argument("--root")
    s.add_argument("--until", choices=STAGES)
    s.set_defaults(fn=cmd_resume)

    t = sub.add_parser("status", help="show project state")
    t.add_argument("project")
    t.set_defaults(fn=cmd_status)

    u = sub.add_parser("ui", help="start the web UI")
    u.add_argument("--home", default=".", help="project home containing configs/ and runs/")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=7860)
    u.set_defaults(fn=cmd_ui)

    q = sub.add_parser("lvqa", help="long-video QA benchmark (Video-MME): fetch | run | report")
    q.add_argument("action", choices=["fetch", "run", "report"])
    q.add_argument("target", nargs="?", help="report: results dir (default runs/lvqa)")
    q.add_argument("-c", "--config", default="configs/lvqa_mlx.yaml")
    q.add_argument("-m", "--methods", nargs="+", default=["blind", "uniform-16", "uniform-32", "agent"])
    q.add_argument("--limit", type=int, help="only the first N videos of the subset")
    q.add_argument("--offset", type=int, default=0, help="skip the videos of the N-video subset (held-out split: --n-videos 30 --offset 20)")
    q.add_argument("--n-videos", type=int, help="override lvqa.n_videos")
    q.add_argument("--out", help="results dir (default lvqa.out_dir)")
    q.set_defaults(fn=cmd_lvqa)

    a = ap.parse_args(argv)
    from vidagent.core.env import load_dotenv

    load_dotenv(Path(getattr(a, "home", ".")).resolve() / ".env")
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(message)s",
                        stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
