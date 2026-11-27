"""Cloud backends tested offline: fake SDK client for Claude, mocked HTTP for fal."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from vidagent.backends import fal as fal_mod
from vidagent.backends.anthropic_chat import AnthropicChat, to_strict_schema
from vidagent.backends.fal import FalImage, FalVideo
from vidagent.core.env import load_dotenv, missing_keys
from vidagent.schemas import Critique, Script
from vidagent.server import create_app

ROOT = Path(__file__).resolve().parents[1]
REAL_CLIENT = httpx.Client


# ------------------------------------------------------------------ Claude


def _all_objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _all_objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _all_objects(v)


def test_strict_schema_inlines_refs_and_closes_objects():
    s = to_strict_schema(Script.model_json_schema())
    assert "$ref" not in json.dumps(s) and "$defs" not in s
    objs = list(_all_objects(s))
    assert len(objs) >= 4  # Script, StyleBible, CharacterSpec, SceneSpec
    for o in objs:
        assert o["additionalProperties"] is False
        assert set(o["required"]) == set(o["properties"])
    assert "maximum" not in json.dumps(to_strict_schema(Critique.model_json_schema()))


class FakeMessages:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def create(self, **kw):
        self.calls.append(kw)
        return self.reply


def _fake(backend, text="{}", stop="end_turn", details=None):
    msgs = FakeMessages(SimpleNamespace(stop_reason=stop, stop_details=details,
                                        content=[SimpleNamespace(type="text", text=text)]))
    backend._client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    return msgs


def test_anthropic_request_shape(tmp_path):
    img = tmp_path / "f.png"
    img.write_bytes(b"\x89PNG fake")
    b = AnthropicChat(model="claude-opus-5-5", effort="low")
    msgs = _fake(b, text='{"score": 8, "issues": [], "revised_video_prompt": ""}')
    out = b.chat([{"role": "system", "content": "SYS"}, {"role": "user", "content": "judge"}],
                 images=[img], json_schema=Critique.model_json_schema(), temperature=0.3)
    assert json.loads(out)["score"] == 8
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "SYS"
    assert "temperature" not in kw  # sampling params are rejected by current models
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    content = kw["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/png"
    assert content[-1] == {"type": "text", "text": "judge"}


def test_anthropic_refusal_raises():
    b = AnthropicChat()
    _fake(b, stop="refusal", details=SimpleNamespace(category="cyber"))
    with pytest.raises(RuntimeError, match="declined"):
        b.chat([{"role": "user", "content": "x"}])


# --------------------------------------------------------------------- fal


def _mock_fal(monkeypatch, *, fail=False, seen=None):
    seen = seen if seen is not None else []
    polls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        u = str(req.url)
        if req.method == "POST":
            assert req.headers["authorization"] == "Key test-key"
            return httpx.Response(200, json={"request_id": "r1",
                                             "status_url": "https://queue.fal.run/x/requests/r1/status",
                                             "response_url": "https://queue.fal.run/x/requests/r1"})
        if u.endswith("/status"):
            polls["n"] += 1
            if polls["n"] < 2:
                return httpx.Response(200, json={"status": "IN_PROGRESS"})
            body = {"status": "COMPLETED"}
            if fail:
                body.update(error="NSFW content detected", error_type="content_policy")
            return httpx.Response(200, json=body)
        if u.endswith("/requests/r1"):
            return httpx.Response(200, json={"video": {"url": "https://v3.fal.media/files/out.mp4"},
                                             "images": [{"url": "https://v3.fal.media/files/out.png"}]})
        if "fal.media" in u:
            return httpx.Response(200, content=b"MEDIA")
        return httpx.Response(404)

    monkeypatch.setattr(fal_mod.httpx, "Client",
                        lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("FAL_KEY", "test-key")
    return seen


def test_fal_video_flow(monkeypatch, tmp_path):
    seen = _mock_fal(monkeypatch)
    kf = tmp_path / "kf.png"
    kf.write_bytes(b"png")
    v = FalVideo(model="fal-ai/ltx-2/image-to-video/fast", poll_s=0,
                 arguments={"prompt": "{{prompt}}", "image_url": "{{first_frame}}", "duration": "{{duration}}"},
                 output="video.url", duration_choices=[6, 8, 10])
    out = v.generate("a cat", out=tmp_path / "v" / "s01.mp4", first_frame=kf, duration_s=3)
    assert out.read_bytes() == b"MEDIA" and out.suffix == ".mp4"
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://queue.fal.run/fal-ai/ltx-2/image-to-video/fast"
    assert body["duration"] == 6 and body["prompt"] == "a cat"
    assert body["image_url"].startswith("data:image/png;base64,")


def test_fal_image_and_error(monkeypatch, tmp_path):
    _mock_fal(monkeypatch)
    im = FalImage(model="fal-ai/flux/schnell", poll_s=0, output="images.0.url",
                  arguments={"prompt": "{{prompt}}", "image_size": {"width": "{{width}}", "height": "{{height}}"}})
    assert im.generate("p", out=tmp_path / "a.png").read_bytes() == b"MEDIA"

    _mock_fal(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="content_policy"):
        im.generate("p", out=tmp_path / "b.png")


def test_fal_missing_key(monkeypatch, tmp_path):
    monkeypatch.delenv("FAL_KEY", raising=False)
    im = FalImage(model="m", arguments={}, output="images.0.url")
    with pytest.raises(RuntimeError, match="FAL_KEY"):
        im.generate("p", out=tmp_path / "a.png")


# ------------------------------------------------------------- keys + API


def test_missing_keys_and_dotenv(monkeypatch, tmp_path):
    for k in ("FAL_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no `ant auth` profile
    assert missing_keys(ROOT / "configs" / "demo.yaml") == []
    assert missing_keys(ROOT / "configs" / "hybrid.yaml") == ["FAL_KEY"]
    assert missing_keys(ROOT / "configs" / "cloud.yaml") == ["ANTHROPIC_API_KEY", "FAL_KEY"]

    env = tmp_path / ".env"
    env.write_text("# comment\nexport FAL_KEY='abc'\nEMPTY=\n")
    assert load_dotenv(env) == ["FAL_KEY"]
    assert missing_keys(ROOT / "configs" / "hybrid.yaml") == []


def test_server_blocks_run_without_keys(monkeypatch, tmp_path):
    monkeypatch.delenv("FAL_KEY", raising=False)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    c = TestClient(create_app(tmp_path))
    cfgs = {x["name"]: x for x in c.get("/api/configs").json()}
    assert cfgs["hybrid"]["missing_keys"] == ["FAL_KEY"]
    r = c.post("/api/projects", json={"idea": "x", "config": "hybrid"})
    assert r.status_code == 400 and "FAL_KEY" in r.json()["detail"]
