"""Zhipu image/video backends tested offline with mocked HTTP."""

import json

import httpx
import pytest

from vidagent.backends import zhipu as zhipu_mod
from vidagent.backends.zhipu import ZhipuImage, ZhipuVideo, closest_size

REAL_CLIENT = httpx.Client


def _mock(monkeypatch, *, polls=("PROCESSING", "SUCCESS"), seen=None):
    seen = [] if seen is None else seen
    states = iter(polls)

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        path = req.url.path
        if path.endswith("/images/generations"):
            return httpx.Response(200, json={"data": [{"url": "https://cdn.test/a.png?sig=1"}]})
        if path.endswith("/videos/generations"):
            return httpx.Response(200, json={"id": "t1", "task_status": "PROCESSING"})
        if "/async-result/" in path:
            st = next(states)
            res = {"task_status": st}
            if st == "SUCCESS":
                res["video_result"] = [{"url": "https://cdn.test/v.mp4?sig=1"}]
            return httpx.Response(200, json=res)
        if req.url.host == "cdn.test":
            return httpx.Response(200, content=b"MEDIA")
        return httpx.Response(404)

    monkeypatch.setattr(zhipu_mod.httpx, "Client",
                        lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(zhipu_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("ZHIPU_API_KEY", "test-key")
    return seen


def test_closest_size_matches_aspect():
    assert closest_size(1280, 720, zhipu_mod.COGVIEW_SIZES) == "1344x768"
    assert closest_size(1280, 720, zhipu_mod.COGVIDEO_SIZES) == "1920x1080"
    assert closest_size(720, 1280, zhipu_mod.COGVIDEO_SIZES) == "1080x1920"


def test_image_flow(monkeypatch, tmp_path):
    seen = _mock(monkeypatch)
    out = ZhipuImage(model="cogview-3-flash").generate("a cat", out=tmp_path / "i" / "k.png",
                                                       width=1280, height=720)
    assert out.read_bytes() == b"MEDIA" and out.suffix == ".png"
    body = json.loads(seen[0].content)
    assert body == {"model": "cogview-3-flash", "prompt": "a cat", "size": "1344x768"}
    assert seen[0].headers["authorization"] == "Bearer test-key"


def test_video_flow_with_first_frame(monkeypatch, tmp_path):
    seen = _mock(monkeypatch)
    kf = tmp_path / "kf.png"
    kf.write_bytes(b"png")
    out = ZhipuVideo(model="cogvideox-flash").generate("x" * 600, out=tmp_path / "v" / "s01.mp4",
                                                       first_frame=kf, fps=24)
    assert out.read_bytes() == b"MEDIA" and out.suffix == ".mp4"
    body = json.loads(seen[0].content)
    assert len(body["prompt"]) == 512 and body["fps"] == 30 and "size" not in body
    assert body["image_url"].startswith("data:image/png;base64,")
    assert [r.url.path for r in seen[1:3]] == ["/api/paas/v4/async-result/t1"] * 2


def test_video_failure_and_missing_key(monkeypatch, tmp_path):
    _mock(monkeypatch, polls=("FAIL",))
    with pytest.raises(RuntimeError, match="failed"):
        ZhipuVideo(model="cogvideox-flash").generate("a cat", out=tmp_path / "v.mp4")
    monkeypatch.delenv("ZHIPU_API_KEY")
    with pytest.raises(RuntimeError, match="ZHIPU_API_KEY"):
        ZhipuImage(model="cogview-3-flash").generate("a cat", out=tmp_path / "i.png")


def test_rate_limit_is_retried(monkeypatch, tmp_path):
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": "busy"})
        if req.url.host == "cdn.test":
            return httpx.Response(200, content=b"MEDIA")
        return httpx.Response(200, json={"data": [{"url": "https://cdn.test/a.png"}]})

    monkeypatch.setattr(zhipu_mod.httpx, "Client",
                        lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(zhipu_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("ZHIPU_API_KEY", "k")
    out = ZhipuImage(model="cogview-3-flash").generate("a cat", out=tmp_path / "i.png")
    assert out.read_bytes() == b"MEDIA" and len(calls) == 3


def test_chat_falls_back_when_model_stays_rate_limited(monkeypatch):
    from vidagent.backends import openai_compat as oc

    models = []

    def fake_post(url, json, headers, timeout):
        models.append(json["model"])
        if json["model"] == "busy":
            return httpx.Response(429, json={"error": {"code": "1305"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(oc.httpx, "post", fake_post)
    monkeypatch.setattr("time.sleep", lambda s: None)
    chat = oc.OpenAICompatChat(base_url="https://x", model="busy", fallback_models=["spare"], retries=2)
    assert chat.chat([{"role": "user", "content": "hi"}]) == "{}"
    assert models == ["busy", "busy", "spare"]


def test_json_skeleton_and_schema_echo_detection():
    from vidagent.core.util import json_skeleton, looks_like_schema
    from vidagent.schemas import Critique, Selection

    sk, notes = json_skeleton(Critique.model_json_schema())
    assert sk == {"score": "<number >= 0 <= 10>", "issues": ["<string>"], "revised_video_prompt": "<string>"}
    assert notes and notes[0].startswith("revised_video_prompt:")
    assert looks_like_schema(Selection.model_json_schema())
    assert not looks_like_schema({"best_index": 1, "reason": "sharp"})
