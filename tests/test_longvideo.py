"""Long-video QA: data, index, tools, statistics and the LangGraph agent with a fake VLM."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("langgraph")

from vidagent.backends.base import ChatBackend  # noqa: E402
from vidagent.core.cache import Cache  # noqa: E402
from vidagent.core.config import Config  # noqa: E402
from vidagent.core.context import Context  # noqa: E402
from vidagent.core.scheduler import MemoryScheduler  # noqa: E402
from vidagent.core.store import ProjectStore  # noqa: E402
from vidagent.core.tracing import Tracer  # noqa: E402
from vidagent.longvideo import remote_zip, tools  # noqa: E402
from vidagent.longvideo.agents import Answer, parse_hms  # noqa: E402
from vidagent.longvideo.data import Question, Subtitle, VideoMME, hms, parse_srt  # noqa: E402
from vidagent.longvideo.evaluate import bootstrap_ci, mcnemar_exact  # noqa: E402
from vidagent.longvideo.graph import AgentParams, LongVideoQA  # noqa: E402
from vidagent.longvideo.index import VideoIndex, segment_shots  # noqa: E402

# ------------------------------------------------------------------ data


def test_parse_srt_and_hms():
    srt = "1\n00:00:01,500 --> 00:00:03,000\n<i>hello</i> there\n\n2\n00:01:02,000 --> 00:01:04,250\nsecond line\n"
    subs = parse_srt(srt)
    assert [(s.start, s.end, s.text) for s in subs] == [(1.5, 3.0, "hello there"), (62.0, 64.25, "second line")]
    assert hms(3725.4) == "01:02:05" and parse_hms("01:02:05") == 3725 and parse_hms("bad") is None


def _bench(n_per_domain: dict[str, int]) -> VideoMME:
    qs = []
    for d, n in n_per_domain.items():
        for i in range(n):
            for k in range(3):
                qs.append(Question(f"{d}{i}-{k}", f"{d}{i}", "long", d, "Object Reasoning", "q?",
                                   ["A. a", "B. b", "C. c", "D. d"], "A"))
    return VideoMME(root=Path("."), questions=qs)


def test_subset_is_stratified_and_nested():
    b = _bench({"K": 90, "L": 70, "S": 50, "F": 40, "A": 40, "M": 10})
    small = b.subset("long", 20, seed=0)
    big = b.subset("long", 30, seed=0)
    vs, vb = {q.video for q in small}, {q.video for q in big}
    assert len(vs) == 20 and len(vb) == 30 and vs <= vb
    assert len(small) == 60  # all three questions per video
    assert sum(v.startswith("K") for v in vb) == 9
    # the list is grouped by domain, so the dev set is NOT the first 20 entries of the big list
    order = list(dict.fromkeys(q.video for q in big))
    assert set(order[:20]) != vs


def test_heldout_split_excludes_dev_videos(tmp_path, monkeypatch):
    from vidagent.longvideo import evaluate

    b = _bench({"K": 90, "L": 70, "S": 50, "F": 40, "A": 40, "M": 10})
    seen = []
    r = evaluate.Runner.__new__(evaluate.Runner)
    r.cfg = Config(backends={}, roles={}, lvqa={"duration": "long", "n_videos": 30, "seed": 0})
    r.data, r.out = b, tmp_path
    monkeypatch.setattr(r, "subset", lambda: b.subset("long", 30, 0), raising=False)
    monkeypatch.setattr(r, "index", lambda v: seen.append(v), raising=False)
    monkeypatch.setattr(r, "run_one", lambda m, q, ix: {"qid": q.qid, "pred": "A", "correct": True}, raising=False)
    r.run(["uniform-32"], offset=20)
    dev = {q.video for q in b.subset("long", 20, 0)}
    assert len(seen) == 10 and not set(seen) & dev


# ------------------------------------------------------------------ remote zip


def test_remote_zip_range_reads(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/a.mp4", b"x" * 3_000_000)
        z.writestr("data/b.mp4", bytes(range(256)) * 5000)
    blob = buf.getvalue()
    import httpx

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(blob))})
        lo, hi = map(int, req.headers["range"].removeprefix("bytes=").split("-"))
        return httpx.Response(206, content=blob[lo: hi + 1])

    real_client = httpx.Client
    monkeypatch.setattr(remote_zip.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    assert [m.filename for m in remote_zip.list_members("http://x/z.zip")] == ["data/a.mp4", "data/b.mp4"]
    out = remote_zip.extract_member("http://x/z.zip", "data/b.mp4", tmp_path / "b.mp4")
    assert out.read_bytes() == bytes(range(256)) * 5000


# ------------------------------------------------------------------ index & tools


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_segment_shots_finds_cuts_and_caps_length():
    rng = np.random.default_rng(0)
    base = _unit(rng.normal(size=(3, 16)))
    emb = np.concatenate([np.repeat(base[i: i + 1], n, 0) for i, n in enumerate([10, 50, 6])])
    emb = _unit(emb + rng.normal(scale=0.01, size=emb.shape))
    shots = segment_shots(emb, max_len=30)
    assert shots[0] == (0, 10) and shots[-1] == (60, 66)
    assert all(e - s <= 30 for s, e in shots) and shots[1][0] == 10


class FakeEmbedder:
    model_id = "fake"

    def __init__(self, vocab):
        self.vocab = vocab  # text -> vector

    def texts(self, texts):
        return _unit([self.vocab[t] for t in texts])


def _index(tmp_path: Path, n: int = 120) -> VideoIndex:
    from PIL import Image

    frames = []
    d = tmp_path / "frames"
    d.mkdir()
    for i in range(n):
        p = d / f"f_{i:06d}.jpg"
        Image.new("RGB", (64, 36), (i * 2 % 255, 80, 120)).save(p)
        frames.append(p)
    emb = np.zeros((n, 4), np.float32)
    emb[:, 0] = 1
    emb[40:44] = [0, 1, 0, 0]   # "red car" around t=40..43 s
    emb[90:92] = [0, 0, 1, 0]   # "trophy" around t=90..91 s
    emb = _unit(emb + 0.01)
    shots = segment_shots(emb)
    return VideoIndex("vid", tmp_path / "v.mp4", float(n), np.arange(n) + 0.5, frames, emb, shots, 1.0)


def test_retrieve_uses_shots_and_temporal_nms(tmp_path):
    ix = _index(tmp_path)
    emb = FakeEmbedder({"red car": [0, 1, 0, 0], "trophy": [0, 0, 1, 0]})
    hits = tools.retrieve(ix, emb, ["red car", "trophy"], k=2)
    assert [round(h["t"]) for h in hits] in ([40, 90], [41, 90], [42, 90], [43, 90], [40, 91], [41, 91],
                                              [42, 91], [43, 91])
    again = tools.retrieve(ix, emb, ["red car"], k=1, exclude=[h["t"] for h in hits])
    assert all(abs(again[0]["t"] - h["t"]) >= 8 for h in hits)
    inside = tools.retrieve(ix, emb, ["trophy"], k=1, window=(0, 30))
    assert inside and inside[0]["t"] <= 30
    assert tools.uniform(ix, 4) == [15.0, 45.0, 75.0, 105.0]


def test_render_burns_timestamp(tmp_path):
    ix = _index(tmp_path)
    [p] = tools.render(ix, [61.0], tmp_path / "out")
    assert p.exists() and "000061.00" in p.name


def test_subtitle_search_ranks_matching_window():
    subs = [Subtitle(i * 5, i * 5 + 5, "filler talk about weather") for i in range(40)]
    subs[25] = Subtitle(125, 130, "the referee shows a yellow card to the goalkeeper")
    hits = tools.subtitle_search(subs, "Why did the goalkeeper get a yellow card?", k=1)
    assert hits and hits[0]["start"] <= 125 <= hits[0]["end"]


# ------------------------------------------------------------------ statistics


def test_stats():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
    assert lo < 0.5 < hi and hi - lo < 0.25


def test_answer_letter_is_coerced():
    assert Answer.model_validate({"answer": "C. Berries", "confidence": 0.5, "rationale": "r"}).answer == "C"
    assert Answer.model_validate({"answer": "(b)", "confidence": 0.5, "rationale": "r"}).answer == "B"


# ------------------------------------------------------------------ the agent graph


class FakeVLM(ChatBackend):
    """Plans with fixed queries, grounds by reporting the frames it was shown, answers B."""

    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def chat(self, messages, *, images=None, json_schema=None, temperature=0.0) -> str:
        system, user = messages[0]["content"], messages[-1]["content"]
        self.calls.append((system[:20], len(images or [])))
        if system.startswith("You plan"):
            return json.dumps({"kind": "local", "queries": ["red car", "trophy"], "keywords": [], "needs_text": False})
        if system.startswith("You inspect"):
            first = user.split("Image 1: ")[1][:8]
            return json.dumps({"observations": [{"time": first, "what": "a red car", "supports": "B"}],
                               "summary": "street scenes", "sufficient": False,
                               "next_queries": ["trophy"], "focus_start": "", "focus_end": ""})
        return json.dumps({"answer": "B", "confidence": 0.8, "evidence_times": ["00:00:40"], "rationale": "car"})


def _ctx(tmp_path, vlm) -> Context:
    cfg = Config(backends={}, roles={"planner": "v", "grounder": "v", "answerer": "v"})
    tracer = Tracer()
    vlm.name = "v"
    return Context(config=cfg, backends={"v": vlm}, scheduler=MemoryScheduler(30, tracer),
                   cache=Cache(tmp_path / ".cache"), tracer=tracer, store=ProjectStore(tmp_path))


def test_agent_graph_runs_full_budget(tmp_path):
    vlm = FakeVLM()
    ix = _index(tmp_path, n=600)
    emb = FakeEmbedder({"red car": [0, 1, 0, 0], "trophy": [0, 0, 1, 0]})
    qa = LongVideoQA(_ctx(tmp_path, vlm), emb, tmp_path / "work",
                     AgentParams(overview_frames=6, frames_per_round=3, max_rounds=2, answer_frames=5))
    q = Question("x-1", "vid", "long", "K", "Object Reasoning", "What vehicle appears?",
                 ["A. bus", "B. car", "C. bike", "D. boat"], "B")
    r = qa.run(q, ix)
    assert r["pred"] == "B" and r["rounds"] == 2
    assert r["frames_seen"] == 6 + 3 + 3          # overview + 2 rounds, no frame shown twice
    nodes = [s["node"] for s in r["steps"]]
    assert nodes == ["plan", "overview", "ground", "search", "ground", "search", "ground", "answer"]
    assert [c[1] for c in vlm.calls] == [0, 6, 3, 3, 5]
    assert all(e["t"].count(":") == 2 for e in r["evidence"])


class EagerVLM(FakeVLM):
    """Says the overview is already sufficient and labels the question global."""

    def chat(self, messages, *, images=None, json_schema=None, temperature=0.0) -> str:
        out = json.loads(super().chat(messages, images=images, json_schema=json_schema, temperature=temperature))
        if "sufficient" in out:
            out["sufficient"] = True
        if "kind" in out:
            out["kind"] = "global"
        return json.dumps(out)


def test_v1_stops_early_on_self_reported_sufficiency_v2_does_not(tmp_path):
    ix = _index(tmp_path, n=600)
    emb = FakeEmbedder({"red car": [0, 1, 0, 0], "trophy": [0, 0, 1, 0]})
    q = Question("x-1", "vid", "long", "K", "Object Reasoning", "Q?", ["A. a", "B. b", "C. c", "D. d"], "B")
    small = dict(overview_frames=6, frames_per_round=3, max_rounds=2, answer_frames=5)
    v1 = LongVideoQA(_ctx(tmp_path / "a", EagerVLM()), emb, tmp_path / "w1", AgentParams(**small)).run(q, ix)
    v2 = LongVideoQA(_ctx(tmp_path / "b", EagerVLM()), emb, tmp_path / "w2",
                     AgentParams(**small, trust_sufficiency=False, answer_notes="observations")).run(q, ix)
    assert v1["rounds"] == 0 and v1["frames_seen"] == 6      # global + sufficient: answered from the overview
    assert v2["rounds"] == 2 and v2["frames_seen"] == 12     # full budget regardless


def test_parse_retries_raise_temperature(tmp_path):
    from pydantic import BaseModel

    from vidagent.agents.base import Agent

    temps = []

    class Flaky(ChatBackend):
        def chat(self, messages, *, images=None, json_schema=None, temperature=0.0):
            temps.append(temperature)
            return '{"x": 1}' if len(temps) == 3 else '{"x": "broken'

    class M(BaseModel):
        x: int

    class A(Agent):
        role = "planner"
        temperature = 0.0

    assert A(_ctx(tmp_path, Flaky())).ask(M, "hi").x == 1
    assert temps == [0.0, 0.3, 0.6]


def test_repair_truncated_json():
    from vidagent.core.util import repair_truncated_json as rep

    cut = '{\n "answer": "B",\n "confidence": 0.95,\n "evidence_times": ["00:02:33", "00:04:16"],\n "rationale": "The score at 00:16:12 is LIT 26, HUN 16. The score at'
    assert rep(cut) == {"answer": "B", "confidence": 0.95, "evidence_times": ["00:02:33", "00:04:16"],
                        "rationale": "The score at 00:16:12 is LIT 26, HUN 16. The score at"}
    assert rep('{"a": 1, "xs": ["p", "q", "r') == {"a": 1, "xs": ["p", "q", "r"]}
    assert rep('{"a": 1, "b"') == {"a": 1}                       # dangling key dropped
    assert rep('{"a": 1, "b": ') == {"a": 1}
    assert rep('{"a": {"x": [1, 2, {"y": 3') == {"a": {"x": [1, 2, {"y": 3}]}}
    assert rep('```json\n{"a": "q\\"x') == {"a": 'q"x'}
    with pytest.raises(ValueError):
        rep("no json here")


def test_truncated_reply_is_salvaged_or_retried_without_echo(tmp_path):
    from pydantic import BaseModel

    from vidagent.agents.base import Agent

    seen = []

    class Looping(ChatBackend):
        def chat(self, messages, *, images=None, json_schema=None, temperature=0.0):
            seen.append(messages)
            if len(seen) == 1:  # required field missing from the cut-off prefix: cannot salvage
                return '{"items": ["a", "a", "a", "a'
            return '{"items": ["a"], "summary": "ok"}'

    class M(BaseModel):
        items: list[str]
        summary: str

    class A(Agent):
        role = "planner"
        temperature = 0.0

    assert A(_ctx(tmp_path, Looping())).ask(M, "hi").summary == "ok"
    retry = seen[1]
    assert len(retry) == 2 and all(m["role"] != "assistant" for m in retry)   # broken reply not echoed
    assert "cut off" in retry[-1]["content"]

    class Answerish(ChatBackend):
        def chat(self, messages, *, images=None, json_schema=None, temperature=0.0):
            seen.append(1)
            return '{"items": ["a"], "summary": "the score at 00:01 is 3, the score at'

    seen.clear()
    assert A(_ctx(tmp_path / "b", Answerish())).ask(M, "hi").summary.startswith("the score")
    assert len(seen) == 1                                                        # salvaged, no retry
