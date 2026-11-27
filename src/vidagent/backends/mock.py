"""Deterministic offline backends so the whole pipeline runs with no models.

MockChat answers by schema title; MockImage/MockVideo make real media files
with ffmpeg (colors and hues derived from the prompt) so the editor,
frame extraction and caching paths are exercised for real.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from vidagent.backends.base import ChatBackend, ImageBackend, VideoBackend
from vidagent.core.util import run


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def _last_user(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
    return ""


class MockChat(ChatBackend):
    def __init__(self, fail_first_critiques: int = 0, num_shots: int = 3, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.fail_first_critiques = fail_first_critiques
        self.num_shots = num_shots
        self.calls = 0
        self._critiques = 0

    def chat(self, messages, *, images=None, json_schema=None, temperature=0.7) -> str:
        self.calls += 1
        time.sleep(self.delay_s)
        title = (json_schema or {}).get("title", "")
        user = _last_user(messages)
        fn = getattr(self, f"_{title.lower()}", None)
        if fn is None:
            return "ok"
        return json.dumps(fn(user, images or []), ensure_ascii=False)

    def _script(self, user: str, images) -> dict:
        idea = user.split("IDEA:", 1)[-1].strip().splitlines()[0][:40]
        return {
            "style": {"title": idea or "Untitled", "logline": idea, "genre": "drama",
                      "visual_style": "cinematic, soft film grain, warm dusk light", "color_palette": "amber, teal"},
            "characters": [
                {"id": "lin", "name": "林", "appearance": "young woman, 25, short black bob hair, red raincoat, white sneakers"},
                {"id": "cat", "name": "橘猫", "appearance": "fat orange tabby cat with a green collar"},
            ],
            "scenes": [{"id": "street", "name": "雨后街道", "description": "narrow wet city street at dusk, neon reflections"}],
            "beats": ["林在雨后的街道上寻找走失的猫", "听见猫叫", "在纸箱里找到橘猫并抱起"],
        }

    def _storyboardplan(self, user: str, images) -> dict:
        actions = [
            ("wide", "slow push in", ["lin"], "the woman walks down the wet street, looking around", "咪咪，你在哪？"),
            ("medium", "pan left", ["lin"], "she stops and turns toward a sound", ""),
            ("close-up", "static", ["lin", "cat"], "she lifts the orange cat out of a cardboard box and smiles", "找到你了。"),
        ]
        shots = [
            {"scene_id": "street", "character_ids": c, "duration_s": 3, "shot_size": s, "camera": cam,
             "action": a, "dialogue": d, "sound": "light rain"}
            for s, cam, c, a, d in (actions * 4)[: self.num_shots]
        ]
        return {"shots": shots}

    def _shotprompts(self, user: str, images) -> dict:
        body = user.split("SHOT:", 1)[-1].strip()[:300]
        return {"image_prompt": f"keyframe, {body}", "video_prompt": f"video, {body}",
                "negative_prompt": "blurry, distorted hands, text, watermark"}

    def _selection(self, user: str, images) -> dict:
        return {"best_index": 0, "reason": "mock: first candidate"}

    def _critique(self, user: str, images) -> dict:
        self._critiques += 1
        if self._critiques <= self.fail_first_critiques:
            return {"score": 4, "issues": ["character outfit color drifts"],
                    "revised_video_prompt": "video, keep the red raincoat consistent, " + user[-120:]}
        return {"score": 8.5, "issues": [], "revised_video_prompt": ""}


_PALETTES = [("0xff7a59", "0x2b1055"), ("0xf9c74f", "0x1d3557"), ("0x43aa8b", "0x10002b"),
             ("0xef476f", "0x073b4c"), ("0x90e0ef", "0x3a0ca3"), ("0xffb4a2", "0x22223b")]


class MockImage(ImageBackend):
    """Gradient stills (palette from the prompt) so a demo UI looks alive."""

    def __init__(self, mem_gb: float = 0, delay_s: float = 0.0):
        self.mem_gb = mem_gb
        self.delay_s = delay_s
        self.calls = 0

    def generate(self, prompt, *, out, negative="", refs=None, width=832, height=480, seed=0) -> Path:
        self.calls += 1
        time.sleep(self.delay_s)
        k = _h(prompt + str(seed))
        c0, c1 = _PALETTES[k % len(_PALETTES)]
        kind = ["linear", "radial", "circular"][(k >> 4) % 3]
        x0, y0 = (k >> 8) % width, (k >> 12) % height
        out.parent.mkdir(parents=True, exist_ok=True)
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", f"gradients=s={width}x{height}:c0={c0}:c1={c1}:x0={x0}:y0={y0}:x1={width - x0}:y1={height - y0}"
                   f":nb_colors=2:type={kind}:speed=0:seed={k % 1000}",
             "-vf", "noise=alls=6:allf=t,vignette=PI/5", "-frames:v", "1", str(out)])
        return out


class MockVideo(VideoBackend):
    produces_audio = True

    def __init__(self, mem_gb: float = 0, delay_s: float = 0.0):
        self.mem_gb = mem_gb
        self.delay_s = delay_s
        self.calls = 0

    def generate(self, prompt, *, out, first_frame=None, negative="", width=832, height=480,
                 fps=24, duration_s=4.0, seed=0) -> Path:
        self.calls += 1
        time.sleep(self.delay_s)
        out.parent.mkdir(parents=True, exist_ok=True)
        hue = _h(prompt + str(seed)) % 40 - 20
        freq = 200 + _h(prompt) % 600
        src = ["-loop", "1", "-i", str(first_frame)] if first_frame else \
              ["-f", "lavfi", "-i", f"color=c=gray:s={width}x{height}"]
        run(["ffmpeg", "-y", "-v", "error", *src,
             "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={duration_s}",
             "-t", str(duration_s),
             # fake camera move: slow drift across a 1.15x crop + slight hue shift
             "-vf", f"scale={int(width * 1.15) // 2 * 2}:{int(height * 1.15) // 2 * 2},"
                    f"crop={width}:{height}:x='(iw-ow)*t/{duration_s}':y='(ih-oh)/2',"
                    f"hue=h={hue},fps={fps},format=yuv420p",
             "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(out)])
        return out
