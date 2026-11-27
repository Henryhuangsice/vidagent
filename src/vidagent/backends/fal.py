"""fal.ai queue API: one key (FAL_KEY) for many hosted image/video models
(LTX-2.x, FLUX, Kling, Veo, Seedance ...).

Each model names its inputs differently, so the request body is a template
in YAML (same placeholder rules as the ComfyUI backend):

  class_path: vidagent.backends.fal.FalVideo
  init_args:
    model: fal-ai/ltx-2/image-to-video/fast
    arguments: {prompt: "{{prompt}}", image_url: "{{first_frame}}", duration: "{{duration}}"}
    output: video.url
    duration_choices: [6, 8, 10]

Placeholders: {{prompt}} {{negative}} {{seed}} {{width}} {{height}} {{aspect_ratio}}
{{duration}} {{fps}} {{first_frame}} {{ref_0}} {{ref_1}} ...
Local images are sent inline as base64 data URIs — check the model page says
"URL or data URI"; otherwise host the files and adapt `_file_ref`.

Flow (fal docs): POST queue.fal.run/<model> -> poll status_url until COMPLETED
(failures also end COMPLETED, with an `error` field) -> GET response_url.
"""

from __future__ import annotations

import base64
import copy
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import httpx

from vidagent.backends.base import ImageBackend, VideoBackend
from vidagent.backends.comfyui import fill_template
from vidagent.core.util import stable_hash


def _dig(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def _aspect(w: int, h: int) -> str:
    r = w / h
    return min({"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4}.items(),
               key=lambda kv: abs(kv[1] - r))[0]


class _FalBase:
    def __init__(self, model: str, arguments: dict[str, Any], output: str, api_key_env: str = "FAL_KEY",
                 base_url: str = "https://queue.fal.run", timeout_s: float = 1800, poll_s: float = 2.0,
                 mem_gb: float = 0):
        self.model = model
        self.arguments = arguments
        self.output = output
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.mem_gb = mem_gb

    @classmethod
    def required_env(cls, init_args: dict[str, Any]) -> list[str]:
        return [init_args.get("api_key_env", "FAL_KEY")]

    def fingerprint(self) -> str:
        return f"fal:{self.model}:{stable_hash(self.arguments, self.output)}"

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"{self.api_key_env} 未设置（写到项目根目录的 .env）")
        return {"Authorization": f"Key {key}"}

    @staticmethod
    def _file_ref(path: Path) -> str:
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"

    def _run(self, values: dict[str, Any], out: Path) -> Path:
        body = fill_template(copy.deepcopy(self.arguments), values)
        h = self._headers()
        with httpx.Client(timeout=120) as http:
            r = http.post(f"{self.base_url}/{self.model}", json=body, headers=h)
            if r.status_code >= 400:
                raise RuntimeError(f"fal submit {r.status_code}: {r.text[:800]}")
            sub = r.json()
            deadline = time.time() + self.timeout_s
            while True:
                st = http.get(sub["status_url"], headers=h).json()
                if st.get("status") == "COMPLETED":
                    break
                if time.time() > deadline:
                    raise TimeoutError(f"fal job {sub.get('request_id')} exceeded {self.timeout_s}s")
                time.sleep(self.poll_s)
            if st.get("error"):
                raise RuntimeError(f"fal job failed ({st.get('error_type')}): {st['error']}")
            res = http.get(sub["response_url"], headers=h)
            if res.status_code >= 400:
                raise RuntimeError(f"fal result {res.status_code}: {res.text[:800]}")
            url = _dig(res.json(), self.output)
            media = http.get(url, timeout=600, follow_redirects=True)
            media.raise_for_status()
        suffix = Path(url.split("?")[0]).suffix or out.suffix
        out = out.with_suffix(suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(media.content)
        return out


class FalImage(_FalBase, ImageBackend):
    def generate(self, prompt, *, out, negative="", refs=None, width=832, height=480, seed=0) -> Path:
        vals: dict[str, Any] = {"prompt": prompt, "negative": negative, "seed": seed, "width": width,
                                "height": height, "aspect_ratio": _aspect(width, height)}
        for i, r in enumerate(refs or []):
            vals[f"ref_{i}"] = self._file_ref(Path(r))
        return self._run(vals, out)


class FalVideo(_FalBase, VideoBackend):
    def __init__(self, *args, produces_audio: bool = False, duration_choices: list[float] | None = None,
                 duration_as_string: bool = False, **kw):
        super().__init__(*args, **kw)
        self.produces_audio = produces_audio
        self.duration_choices = sorted(duration_choices or [])
        self.duration_as_string = duration_as_string

    def _duration(self, d: float) -> Any:
        if self.duration_choices:  # smallest allowed length that covers the shot (editor trims the rest)
            d = next((c for c in self.duration_choices if c >= d), self.duration_choices[-1])
        d = int(d) if float(d).is_integer() else d
        return str(d) if self.duration_as_string else d

    def generate(self, prompt, *, out, first_frame=None, negative="", width=832, height=480,
                 fps=24, duration_s=4.0, seed=0) -> Path:
        vals: dict[str, Any] = {"prompt": prompt, "negative": negative, "seed": seed, "width": width,
                                "height": height, "aspect_ratio": _aspect(width, height), "fps": fps,
                                "duration": self._duration(duration_s)}
        if first_frame:
            vals["first_frame"] = self._file_ref(Path(first_frame))
        return self._run(vals, out)
