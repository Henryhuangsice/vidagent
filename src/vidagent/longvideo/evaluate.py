"""Benchmark runner: methods x questions -> resumable JSONL, then a statistics report.

Methods (same VLM, same Answerer prompt; they differ only in what the model gets to see):
  blind         no frames: measures how much the question/options alone give away
  uniform-N     N evenly spaced frames, the standard long-video protocol
  agent         LangGraph agent; sees overview + rounds * per-round frames (32 by default),
                so uniform-32 is the equal-budget control
  *+subs        same, with BM25 subtitle excerpts added (Video-MME "w/ subs" setting)

Accuracy comes with 95% bootstrap CIs; agent-vs-baseline differences are paired (same
questions) with a paired bootstrap CI and an exact McNemar test on the discordant pairs.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vidagent.core.config import Config
from vidagent.core.context import Context
from vidagent.longvideo import tools
from vidagent.longvideo.agents import Answerer
from vidagent.longvideo.data import Question, VideoMME
from vidagent.longvideo.graph import AgentParams, LongVideoQA
from vidagent.longvideo.index import SiglipEmbedder, VideoIndex

log = logging.getLogger("vidagent")
ROLES = ("planner", "grounder", "answerer")


def _usage(ctx: Context) -> dict[str, int]:
    tot: dict[str, int] = defaultdict(int)
    for b in {id(b): b for b in ctx.backends.values()}.values():
        for k, v in getattr(b, "usage", {}).items():
            tot[k] += v
    return dict(tot)


class Runner:
    def __init__(self, config_path: str | Path, out_dir: Path | None = None):
        self.cfg = Config.load(config_path)
        lv = self.cfg.lvqa
        self.data = VideoMME.load(Path(lv.get("data_root", "data/videomme")).expanduser(), lv.get("mirror", "hf"))
        self.out = Path(out_dir or lv.get("out_dir", "runs/lvqa"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.ctx = Context.from_config(self.cfg, self.out, required_roles=ROLES)
        self.ctx.tracer.set_path(self.out / "trace.jsonl")
        self.embedder = SiglipEmbedder(lv.get("embedder", "google/siglip2-so400m-patch14-384"))
        self.cache_dir = Path(lv.get("index_dir", self.data.root / "index")).expanduser()
        self.params = AgentParams(**lv.get("agent", {}))
        self.answerer = Answerer(self.ctx)
        self._agents: dict[tuple[str, bool], LongVideoQA] = {}

    def subset(self) -> list[Question]:
        lv = self.cfg.lvqa
        return self.data.subset(lv.get("duration", "long"), lv.get("n_videos", 30), lv.get("seed", 0))

    def index(self, video: str) -> VideoIndex:
        path = self.data.fetch(video)
        with self.ctx.tracer.span("index", video):
            return VideoIndex.build(video, path, self.cache_dir, self.embedder)

    V2 = {"trust_sufficiency": False, "answer_notes": "observations"}

    def agent(self, subs: bool, version: str = "agent") -> LongVideoQA:
        key = (version, subs)
        if key not in self._agents:
            over = self.V2 if version == "agent-v2" else {}
            p = AgentParams(**{**asdict(self.params), **over, "use_subtitles": subs})
            self._agents[key] = LongVideoQA(self.ctx, self.embedder, self.out / "work", p)
        return self._agents[key]

    def _subtitle_context(self, q: Question) -> str:
        hits = tools.subtitle_search(self.data.subtitles(q.video), q.question + " " + " ".join(q.options), k=6)
        return "\n".join(f"[{h['start']:.0f}s-{h['end']:.0f}s] {h['text']}" for h in hits)

    def run_one(self, method: str, q: Question, ix: VideoIndex | None) -> dict[str, Any]:
        base, _, flag = method.partition("+")
        subs = flag == "subs"
        u0, t0 = _usage(self.ctx), time.perf_counter()
        extra: dict[str, Any] = {}
        if base == "blind":
            a = self.answerer.run(q, [], [], None)
            pred, frames = a.answer, 0
            extra = {"confidence": a.confidence, "rationale": a.rationale}
        elif base.startswith("uniform-"):
            n = int(base.split("-")[1])
            times = tools.uniform(ix, n)
            imgs = tools.render(ix, times, self.out / "work" / ix.video / "frames")
            a = self.answerer.run(q, times, imgs, ix.duration, subtitles=self._subtitle_context(q) if subs else "")
            pred, frames = a.answer, n
            extra = {"confidence": a.confidence, "rationale": a.rationale, "evidence_times": a.evidence_times}
        elif base in ("agent", "agent-v2"):
            r = self.agent(subs, base).run(q, ix, self.data.subtitles(q.video) if subs else None)
            pred, frames = r.pop("pred"), r.pop("frames_seen")
            extra = r
        else:
            raise ValueError(f"unknown method {method}")
        u1 = _usage(self.ctx)
        return {"qid": q.qid, "video": q.video, "task_type": q.task_type, "domain": q.domain,
                "answer": q.answer, "pred": pred, "correct": pred == q.answer, "frames": frames,
                "vlm_calls": u1.get("calls", 0) - u0.get("calls", 0),
                "prompt_tokens": u1.get("prompt_tokens", 0) - u0.get("prompt_tokens", 0),
                "latency_s": round(time.perf_counter() - t0, 1), **extra}

    def run(self, methods: list[str], limit_videos: int | None = None, offset: int = 0) -> None:
        qs = self.subset()
        by_video: dict[str, list[Question]] = defaultdict(list)
        for q in qs:
            by_video[q.video].append(q)
        videos = list(by_video)
        if offset:
            # Held-out = the first `offset` videos' complement. subset() lists videos grouped by
            # domain, so n=20 is contained in n=30 but is not its first 20 entries: slicing the
            # list would mix dev videos into the held-out split.
            lv = self.cfg.lvqa
            dev = {q.video for q in self.data.subset(lv.get("duration", "long"), offset, lv.get("seed", 0))}
            videos = [v for v in videos if v not in dev]
        videos = videos[:limit_videos] if limit_videos else videos
        done = {m: {json.loads(l)["qid"] for l in (self.out / f"{m}.jsonl").open()}
                if (self.out / f"{m}.jsonl").exists() else set() for m in methods}
        for vi, v in enumerate(videos):
            todo = [(m, q) for m in methods for q in by_video[v] if q.qid not in done[m]]
            if not todo:
                continue
            ix = self.index(v) if any(not m.startswith("blind") for m, _ in todo) else None
            log.info("[%d/%d] %s (%s, %d shots)", vi + 1, len(videos), v,
                     f"{ix.duration / 60:.0f} min" if ix else "-", len(ix.shots) if ix else 0)
            for m, q in todo:
                try:
                    rec = self.run_one(m, q, ix)
                except Exception as e:  # keep the run going; failures are scored as wrong
                    log.exception("  %s %s failed", m, q.qid)
                    rec = {"qid": q.qid, "video": q.video, "task_type": q.task_type, "domain": q.domain,
                           "answer": q.answer, "pred": None, "correct": False, "error": f"{type(e).__name__}: {e}"}
                with (self.out / f"{m}.jsonl").open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.info("  %-14s %s pred=%s gold=%s %s %.0fs", m, q.qid, rec["pred"], q.answer,
                         "✓" if rec["correct"] else "✗", rec.get("latency_s", 0))


# ------------------------------------------------------------------ statistics


def bootstrap_ci(xs: list[float], iters: int = 5000, seed: int = 0) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value; b, c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_results(out: Path) -> dict[str, dict[str, dict]]:
    res = {}
    for p in sorted(out.glob("*.jsonl")):
        if p.name == "trace.jsonl":
            continue
        recs = {}
        for line in p.open():
            r = json.loads(line)
            recs[r["qid"]] = r
        res[p.stem] = recs
    return res


def report(out: Path, reference: str = "agent") -> str:
    res = load_results(out)
    common = set.intersection(*(set(r) for r in res.values())) if res else set()
    order = sorted(res, key=lambda m: (m.split("+")[0] != "blind", not m.startswith("uniform"), "+" in m, m))
    lines = [f"Questions scored by every method: **{len(common)}**\n",
             "| Method | Acc | 95% CI | Frames/q | VLM calls/q | Prompt tokens/q | Latency/q (s) |",
             "|---|---|---|---|---|---|---|"]
    metrics: dict[str, Any] = {"n": len(common), "methods": {}}
    for m in order:
        rs = [res[m][q] for q in sorted(common)]
        acc = [float(r["correct"]) for r in rs]
        lo, hi = bootstrap_ci(acc)
        mean = lambda k: sum(r.get(k, 0) or 0 for r in rs) / max(1, len(rs))  # noqa: E731
        metrics["methods"][m] = {"acc": sum(acc) / len(acc), "ci": [lo, hi], "frames": mean("frames"),
                                 "vlm_calls": mean("vlm_calls"), "prompt_tokens": mean("prompt_tokens"),
                                 "latency_s": mean("latency_s"), "errors": sum(1 for r in rs if r.get("error"))}
        mm = metrics["methods"][m]
        lines.append(f"| {m} | {mm['acc']:.1%} | {lo:.1%}–{hi:.1%} | {mm['frames']:.0f} | {mm['vlm_calls']:.1f} | "
                     f"{mm['prompt_tokens']:.0f} | {mm['latency_s']:.0f} |")
    for ref in [m for m in order if m.split("+")[0].startswith(reference)]:
        flag = ref.partition("+")[2]
        lines += ["", f"Paired comparison, `{ref}` minus baseline (same questions):", "",
                  "| Baseline | Δ acc | 95% CI (paired bootstrap) | ref✓ base✗ | ref✗ base✓ | McNemar p |",
                  "|---|---|---|---|---|---|"]
        for m in order:
            if m == ref or m.partition("+")[2] != flag:
                continue
            d = [float(res[ref][q]["correct"]) - float(res[m][q]["correct"]) for q in sorted(common)]
            b = sum(1 for x in d if x > 0)
            c = sum(1 for x in d if x < 0)
            lo, hi = bootstrap_ci(d)
            p = mcnemar_exact(b, c)
            metrics.setdefault("paired", {})[f"{ref} vs {m}"] = {"delta": sum(d) / len(d), "ci": [lo, hi],
                                                                  "b": b, "c": c, "p": p}
            lines.append(f"| {m} | {sum(d) / len(d):+.1%} | {lo:+.1%} – {hi:+.1%} | {b} | {c} | {p:.3f} |")
    # per task type
    types = sorted({res[order[0]][q]["task_type"] for q in common}) if order else []
    lines += ["", "Accuracy by task type (n = questions; small n, read as indicative):", "",
              "| Task type | n | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for t in types:
        qs = [q for q in common if res[order[0]][q]["task_type"] == t]
        cells = [f"{sum(res[m][q]['correct'] for q in qs) / len(qs):.0%}" for m in order]
        lines.append(f"| {t} | {len(qs)} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return text
