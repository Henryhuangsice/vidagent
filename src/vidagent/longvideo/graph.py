"""The long-video QA agent as a LangGraph state machine.

    plan ──► overview ──► search ──► ground ──┬──► answer ──► END
                                   ▲          │
                                   └─ refine ◄┘   (not sufficient and rounds left)

plan      Planner turns the question into visual search queries and a question kind.
overview  N uniform frames give the VLM a coarse map of the whole video (global questions
          are often answerable here; local ones get candidate time windows).
search    SigLIP text->frame retrieval with temporal NMS over unseen frames; inside the
          Grounder's focus window when it asked for one; hi-res frames for on-screen text;
          BM25 subtitle hits when subtitles are enabled.
ground    Grounder reads the new frames, logs timestamped observations, decides whether
          the evidence is sufficient and what to look for next.
answer    Answerer sees the frames that carried evidence (plus the best retrieved ones)
          and the observation log, and returns a letter with cited timestamps.

The frame budget is fixed (overview + rounds * per-round) so the agent can be compared
with a uniform-sampling baseline that sees the same number of frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from vidagent.core.context import Context
from vidagent.longvideo.agents import Answerer, Grounder, Plan, Planner, parse_hms
from vidagent.longvideo.data import Question, Subtitle, hms
from vidagent.longvideo.index import SiglipEmbedder, VideoIndex
from vidagent.longvideo import tools


@dataclass
class AgentParams:
    overview_frames: int = 16
    frames_per_round: int = 8
    max_rounds: int = 2           # search/ground rounds after the overview
    answer_frames: int = 12
    use_subtitles: bool = False
    min_gap_s: float = 8.0
    # v2 (from the bad-case analysis of v1): the 8B model said "sufficient" after the
    # overview on 70% of questions and was right about half the time, so its
    # self-assessment no longer ends the search; and overview summaries written before
    # retrieval anchored the Answerer against later evidence, so it gets observations only.
    trust_sufficiency: bool = True
    answer_notes: str = "all"   # all | observations


class QAState(TypedDict, total=False):
    q: Question
    ix: VideoIndex
    subs: list[Subtitle]
    plan: Plan
    queries: list[str]
    focus: tuple[float, float] | None
    current: list[float]          # timestamps shown in this round
    seen: list[float]
    scores: dict[float, float]    # retrieval score of each retrieved timestamp
    evidence: list[dict]          # {t, what, supports, round}
    summaries: list[str]
    sub_text: str
    rounds: int
    sufficient: bool
    hires: bool
    result: dict
    steps: list[dict]


class LongVideoQA:
    def __init__(self, ctx: Context, embedder: SiglipEmbedder, work_dir: Path,
                 params: AgentParams | None = None):
        self.ctx = ctx
        self.embedder = embedder
        self.work_dir = work_dir
        self.p = params or AgentParams()
        self.planner, self.grounder, self.answerer = Planner(ctx), Grounder(ctx), Answerer(ctx)
        self.graph = self._build()

    # ------------------------------------------------------------- helpers

    def _frames(self, s: QAState, times: list[float], hires: bool = False) -> list[Path]:
        return tools.render(s["ix"], times, self.work_dir / s["ix"].video / "frames", hires=hires)

    def _notes(self, s: QAState, summaries: bool = True) -> str:
        lines = [f"[{hms(e['t'])}] {e['what']}" + (f" (supports {e['supports']})" if e["supports"] else "")
                 for e in sorted(s.get("evidence", []), key=lambda e: e["t"])]
        if summaries:
            lines += [f"Overall: {x}" for x in s.get("summaries", [])]
        return "\n".join(lines)

    @staticmethod
    def _step(s: QAState, node: str, **kw: Any) -> list[dict]:
        return [*s.get("steps", []), {"node": node, **kw}]

    # --------------------------------------------------------------- nodes

    def plan(self, s: QAState) -> QAState:
        p = self.planner.run(s["q"])
        return {"plan": p, "queries": p.queries[:6], "focus": None, "seen": [], "evidence": [], "summaries": [],
                "scores": {}, "rounds": 0, "hires": p.needs_text, "sub_text": "",
                "steps": self._step(s, "plan", kind=p.kind, queries=p.queries, needs_text=p.needs_text)}

    def overview(self, s: QAState) -> QAState:
        times = tools.uniform(s["ix"], self.p.overview_frames)
        sub_text = ""
        if self.p.use_subtitles and s.get("subs"):
            hits = []
            for kw in [s["q"].question, *s["plan"].keywords[:3]]:
                hits += tools.subtitle_search(s["subs"], kw, k=2)
            lines, starts = [], set()
            for h in sorted(hits, key=lambda h: h["start"]):
                if h["start"] not in starts:
                    starts.add(h["start"])
                    lines.append(f"[{hms(h['start'])}-{hms(h['end'])}] {h['text']}")
            sub_text = "\n".join(lines)
        return {"current": times, "sub_text": sub_text,
                "steps": self._step(s, "overview", times=times, subtitle_windows=sub_text.count("\n") + bool(sub_text))}

    def search(self, s: QAState) -> QAState:
        k = self.p.frames_per_round
        focus = s.get("focus")
        hits = tools.retrieve(s["ix"], self.embedder, s["queries"], k=k, exclude=s["seen"], window=focus,
                              min_gap=3.0 if focus else self.p.min_gap_s)
        if len(hits) < k and focus:  # small window: fill from the whole video
            hits += tools.retrieve(s["ix"], self.embedder, s["queries"], k=k - len(hits),
                                   exclude=s["seen"] + [h["t"] for h in hits], min_gap=self.p.min_gap_s)
        times = sorted(h["t"] for h in hits)
        scores = {**s.get("scores", {}), **{h["t"]: h["score"] for h in hits}}
        return {"current": times, "scores": scores,
                "steps": self._step(s, "search", queries=s["queries"], focus=focus, times=times,
                                    top_score=max((h["score"] for h in hits), default=None))}

    def ground(self, s: QAState) -> QAState:
        times = s["current"]
        if not times:
            return {"sufficient": True, "steps": self._step(s, "ground", skipped="no new frames")}
        imgs = self._frames(s, times, hires=s.get("hires", False) and s.get("rounds", 0) > 0)
        g = self.grounder.run(s["q"], times, imgs, s["ix"].duration, self._notes(s), s.get("sub_text", ""))
        rnd = s.get("rounds", 0)
        new_ev = []
        for o in g.observations[:8]:
            t = parse_hms(o.time)
            if t is None:
                continue
            t = min(times, key=lambda u: abs(u - t))  # snap to a frame actually shown
            new_ev.append({"t": t, "what": o.what, "supports": o.supports.strip()[:1].upper(), "round": rnd})
        fs, fe = parse_hms(g.focus_start or ""), parse_hms(g.focus_end or "")
        focus = (max(0.0, fs - 5), fe + 5) if fs is not None and fe is not None and fe > fs else None
        queries = [x for x in g.next_queries if x.strip()][:4] or s["queries"]
        return {"seen": [*s["seen"], *times], "evidence": [*s["evidence"], *new_ev],
                "summaries": [*s["summaries"], g.summary], "sufficient": g.sufficient,
                "queries": queries, "focus": focus, "rounds": rnd + 1,
                "steps": self._step(s, "ground", round=rnd, n_obs=len(new_ev), sufficient=g.sufficient,
                                    next_queries=g.next_queries, focus=focus)}

    def route(self, s: QAState) -> str:
        searched = s["rounds"] - 1  # round 0 is the overview
        if searched >= self.p.max_rounds:
            return "answer"
        if not self.p.trust_sufficiency:
            return "search"
        if s["sufficient"] and (searched >= 1 or s["plan"].kind == "global"):
            return "answer"
        return "search"

    def answer(self, s: QAState) -> QAState:
        n = self.p.answer_frames
        ev_times = list(dict.fromkeys(e["t"] for e in sorted(s["evidence"], key=lambda e: -e["round"])))
        ranked = sorted(s.get("scores", {}), key=lambda t: -s["scores"][t])
        pick = list(dict.fromkeys(ev_times + ranked))[:n]
        if len(pick) < n:  # top up with overview frames for global context
            pick += [t for t in s["seen"] if t not in pick][: n - len(pick)]
        pick = sorted(pick)
        imgs = self._frames(s, pick, hires=s.get("hires", False))
        obs_only = self.p.answer_notes == "observations"
        a = self.answerer.run(s["q"], pick, imgs, s["ix"].duration, self._notes(s, summaries=not obs_only),
                              s.get("sub_text", ""), frames_first=obs_only)
        return {"result": {"pred": a.answer, "confidence": a.confidence, "evidence_times": a.evidence_times,
                           "rationale": a.rationale, "answer_frames": pick},
                "steps": self._step(s, "answer", pred=a.answer, confidence=a.confidence)}

    # --------------------------------------------------------------- graph

    def _build(self):
        g = StateGraph(QAState)
        for name in ("plan", "overview", "search", "ground", "answer"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "plan")
        g.add_edge("plan", "overview")
        g.add_edge("overview", "ground")
        g.add_edge("search", "ground")
        g.add_conditional_edges("ground", self.route, {"search": "search", "answer": "answer"})
        g.add_edge("answer", END)
        return g.compile()

    def run(self, q: Question, ix: VideoIndex, subs: list[Subtitle] | None = None) -> dict:
        t0 = time.perf_counter()
        with self.ctx.tracer.span("qa", "agent", qid=q.qid):
            out = self.graph.invoke({"q": q, "ix": ix, "subs": subs or [], "steps": []},
                                    {"recursion_limit": 4 + 2 * self.p.max_rounds + 4})
        return {**out["result"], "frames_seen": len(set(out["seen"])), "rounds": out["rounds"] - 1,
                "evidence": [{**e, "t": hms(e["t"])} for e in out["evidence"]],
                "steps": out["steps"], "latency_s": round(time.perf_counter() - t0, 1)}
