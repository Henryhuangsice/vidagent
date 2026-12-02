"""Zhipu (bigmodel.cn) image and video: CogView / CogVideoX, one key (ZHIPU_API_KEY).

Text and vision models (GLM-*) speak the OpenAI protocol: use OpenAICompatChat with
base_url https://open.bigmodel.cn/api/paas/v4 and structured: json_object.

  image  POST /images/generations                   -> data[0].url            (synchronous)
  video  POST /videos/generations -> id
         GET  /async-result/{id} until task_status != PROCESSING -> video_result[0].url

Each model accepts only a fixed list of sizes; the closest aspect ratio is used and the
editor scales/pads to the project size. cogvideox-flash has no duration parameter and
returns ~5 s clips; the editor trims longer clips but cannot extend shorter ones.
Returned files carry the platform's "AI生成" watermark.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import httpx

from vidagent.backends.base import ImageBackend, VideoBackend
from vidagent.core.util import send_with_retry

BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
COGVIEW_SIZES = ["1024x1024", "768x1344", "864x1152", "1344x768", "1152x864", "1440x720", "720x1440"]
COGVIDEO_SIZES = ["720x480", "1024x1024", "1280x960", "960x1280", "1920x1080", "1080x1920", "2048x1080"]


def closest_size(width: int, height: int, sizes: list[str]) -> str:
    want = width / height

    def score(s: str) -> tuple[float, int]:
        w, h = map(int, s.split("x"))
        return abs(w / h - want), -w * h  # same aspect -> prefer the larger one

    return min(sizes, key=score)


class _ZhipuBase:
    def __init__(self, model: str, api_key_env: str = "ZHIPU_API_KEY", base_url: str = BASE_URL,
                 sizes: list[str] | None = None, extra: dict[str, Any] | None = None,
                 timeout_s: float = 900, poll_s: float = 5.0, mem_gb: float = 0):
        self.model = model
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.sizes = sizes
        self.extra = extra or {}
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.mem_gb = mem_gb

    @classmethod
    def required_env(cls, init_args: dict[str, Any]) -> list[str]:
        return [init_args.get("api_key_env", "ZHIPU_API_KEY")]

    def fingerprint(self) -> str:
        return f"zhipu:{self.model}:{sorted(self.extra.items())}"

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"{self.api_key_env} 未设置（写到项目根目录的 .env）")
        return {"Authorization": f"Bearer {key}"}

    def _post(self, http: httpx.Client, path: str, body: dict[str, Any]) -> dict[str, Any]:
        r = send_with_retry(lambda: http.post(f"{self.base_url}{path}", json=body, headers=self._headers()),
                            sleep=lambda s: time.sleep(s))  # late-bound so tests can patch time.sleep
        if r.status_code >= 400:
            raise RuntimeError(f"zhipu {path} {r.status_code}: {r.text[:800]}")
        return r.json()

    @staticmethod
    def _download(http: httpx.Client, url: str, out: Path) -> Path:
        media = http.get(url, timeout=600, follow_redirects=True)
        media.raise_for_status()
        out = out.with_suffix(Path(url.split("?")[0]).suffix or out.suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(media.content)
        return out


class ZhipuImage(_ZhipuBase, ImageBackend):
    """CogView. Reference images are not supported by the flash model and are ignored."""

    def generate(self, prompt, *, out, negative="", refs=None, width=832, height=480, seed=0) -> Path:
        body = {"model": self.model, "prompt": prompt[:1000],
                "size": closest_size(width, height, self.sizes or COGVIEW_SIZES), **self.extra}
        with httpx.Client(timeout=180) as http:
            res = self._post(http, "/images/generations", body)
            try:
                url = res["data"][0]["url"]
            except (KeyError, IndexError):
                raise RuntimeError(f"zhipu image: no url in response: {str(res)[:500]}") from None
            return self._download(http, url, out)


class ZhipuVideo(_ZhipuBase, VideoBackend):
    produces_audio = False

    def __init__(self, *args, with_audio: bool = False, **kw):
        super().__init__(*args, **kw)
        self.with_audio = with_audio
        self.produces_audio = with_audio

    def fingerprint(self) -> str:
        return f"{super().fingerprint()}:audio={self.with_audio}"

    @staticmethod
    def _data_uri(path: Path) -> str:
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"

    def generate(self, prompt, *, out, first_frame=None, negative="", width=832, height=480,
                 fps=24, duration_s=4.0, seed=0) -> Path:
        body: dict[str, Any] = {"model": self.model, "prompt": prompt[:512],
                                "size": closest_size(width, height, self.sizes or COGVIDEO_SIZES),
                                "fps": 60 if fps > 30 else 30, **self.extra}
        if self.with_audio:
            body["with_audio"] = True
        if first_frame:
            body["image_url"] = self._data_uri(Path(first_frame))
            body.pop("size")  # with an image the output follows the image's aspect ratio
        with httpx.Client(timeout=180) as http:
            task = self._post(http, "/videos/generations", body)
            task_id = task.get("id")
            if not task_id:
                raise RuntimeError(f"zhipu video: no task id: {str(task)[:500]}")
            deadline = time.time() + self.timeout_s
            while True:
                time.sleep(self.poll_s)
                r = send_with_retry(lambda: http.get(f"{self.base_url}/async-result/{task_id}",
                                                     headers=self._headers()),
                                    sleep=lambda s: time.sleep(s))
                if r.status_code >= 400:
                    raise RuntimeError(f"zhipu result {r.status_code}: {r.text[:800]}")
                st = r.json()
                status = st.get("task_status")
                if status == "SUCCESS":
                    break
                if status == "FAIL":
                    raise RuntimeError(f"zhipu video task {task_id} failed: {str(st)[:500]}")
                if time.time() > deadline:
                    raise TimeoutError(f"zhipu video task {task_id} exceeded {self.timeout_s}s")
            try:
                url = st["video_result"][0]["url"]
            except (KeyError, IndexError):
                raise RuntimeError(f"zhipu video: no url in result: {str(st)[:500]}") from None
            return self._download(http, url, out)
