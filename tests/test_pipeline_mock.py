import json
from pathlib import Path

import pytest

from vidagent.backends.comfyui import fill_template
from vidagent.core.config import Config
from vidagent.core.context import Context
from vidagent.core.scheduler import MemoryScheduler
from vidagent.core.store import ProjectStore
from vidagent.core.tracing import Tracer
from vidagent.core.util import extract_json, probe_duration
from vidagent.pipelines.idea2video import Idea2Video
from vidagent.schemas import ShotStatus

ROOT = Path(__file__).resolve().parents[1]


def make_pipe(tmp_path: Path) -> Idea2Video:
    cfg = Config.load(ROOT / "configs" / "mock.yaml")
    return Idea2Video(Context.from_config(cfg, tmp_path))


def test_full_run_and_incremental_resume(tmp_path):
    pipe = make_pipe(tmp_path)
    pr = pipe.run(pipe.new_project("一个女孩在雨后的街道找回走失的橘猫"))
    pdir = pipe.ctx.store.dir(pr)

    final = pdir / pr.final_video
    assert final.exists()
    assert probe_duration(final) == pytest.approx(sum(s.duration_s for s in pr.shots), abs=0.5)
    assert len(pr.shots) == 3
    assert all(s.status == ShotStatus.approved for s in pr.shots)
    # mock critic fails the first review once -> exactly one retry
    assert sum(s.attempts for s in pr.shots) == 1
    assert all(c.portrait for c in pr.characters)
    assert (pdir / "trace.jsonl").exists()
    first_video_calls = pipe.video_be.calls
    assert first_video_calls == 4

    # resume with nothing changed -> no regeneration at all
    pipe2 = make_pipe(tmp_path)
    pipe2.run(ProjectStore.load(pdir))
    assert pipe2.video_be.calls == 0 and pipe2.keyframe_be.calls == 0

    # edit one shot's action by hand -> only that shot is redone
    pr3 = ProjectStore.load(pdir)
    before = {s.id: (s.video, s.keyframe) for s in pr3.shots}
    pr3.shots[1].action = "she crouches and looks under a parked car"
    pipe3 = make_pipe(tmp_path)
    pr3 = pipe3.run(pr3)
    after = {s.id: (s.video, s.keyframe) for s in pr3.shots}
    assert after["s01"] == before["s01"] and after["s03"] == before["s03"]
    assert after["s02"] != before["s02"]
    # (a fresh MockChat fails its first critique again, so s02 may get one retry)
    assert 1 <= pipe3.video_be.calls <= 2
    # portrait + keyframe share one image backend: only the new candidates were drawn, no portraits
    assert pipe3.portrait_be is pipe3.keyframe_be
    assert pipe3.keyframe_be.calls == pipe3.p.keyframe_candidates


def test_until_pauses(tmp_path):
    pipe = make_pipe(tmp_path)
    pr = pipe.run(pipe.new_project("测试"), until="storyboard")
    assert pr.shots and not pr.shots[0].video_prompt and pr.final_video is None


def test_extract_json_handles_think_and_fences():
    raw = '<think>hmm {not json}</think>Sure!\n```json\n{"a": [1, 2]}\n```'
    assert extract_json(raw) == {"a": [1, 2]}
    assert extract_json('prefix {"b": 1} suffix') == {"b": 1}


def test_fill_template_typed_and_inline():
    wf = {"3": {"inputs": {"seed": "{{seed}}", "text": "style: {{prompt}}", "w": "{{width}}"}}}
    out = fill_template(wf, {"seed": 7, "prompt": "cat", "width": 512})
    assert out == {"3": {"inputs": {"seed": 7, "text": "style: cat", "w": 512}}}


class FakeBackend:
    def __init__(self, name, mem):
        self.name, self.mem_gb, self.unloaded = name, mem, 0

    def memory_key(self):
        return self.name

    def load(self):
        pass

    def unload(self):
        self.unloaded += 1


def test_scheduler_evicts_lru():
    s = MemoryScheduler(30, Tracer())
    llm, vlm, vid = FakeBackend("llm", 20), FakeBackend("vlm", 8), FakeBackend("vid", 20)
    with s.use(llm):
        pass
    with s.use(vlm):
        pass
    assert llm.unloaded == 0
    with s.use(vid):
        pass
    assert llm.unloaded == 1 and vlm.unloaded == 0
    assert set(s.resident) == {"vlm", "vid"}
