"""ComfyUI HTTP backend driven by fixed workflow templates (API-format JSON).

Export a working graph from ComfyUI ("Export (API)"), then replace input
values with placeholders. A value that is exactly "{{name}}" is replaced with
a typed value (int/float/str); placeholders inside longer strings are
substituted as text. Available placeholders:

  {{prompt}} {{negative}} {{seed}} {{width}} {{height}}
  {{fps}} {{frames}} {{duration}} {{first_frame}} {{ref_0}} {{ref_1}} ...

Templates keep the agent away from building graphs itself, which is the
part of ComfyUI automation that breaks most often.
"""

from __future__ import annotations

import copy
import json
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from vidagent.backends.base import ImageBackend, VideoBackend
from vidagent.core.util import stable_hash


def fill_template(node: Any, values: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        return {k: fill_template(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [fill_template(v, values) for v in node]
    if isinstance(node, str):
        if node.startswith("{{") and node.endswith("}}") and node[2:-2] in values:
            return values[node[2:-2]]
        for k, v in values.items():
            node = node.replace("{{" + k + "}}", str(v))
    return node


class _ComfyClient:
    def __init__(self, url: str, timeout_s: float):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.client_id = uuid.uuid4().hex

    def upload(self, path: Path) -> str:
        with path.open("rb") as f:
            r = httpx.post(f"{self.url}/upload/image", files={"image": (path.name, f)},
                           data={"overwrite": "true"}, timeout=120)
        r.raise_for_status()
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def run(self, workflow: dict[str, Any], out: Path) -> Path:
        r = httpx.post(f"{self.url}/prompt", json={"prompt": workflow, "client_id": self.client_id}, timeout=60)
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected workflow: {r.text[:1000]}")
        pid = r.json()["prompt_id"]
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            h = httpx.get(f"{self.url}/history/{pid}", timeout=30).json()
            if pid in h:
                entry = h[pid]
                if entry.get("status", {}).get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(entry['status'])[:1000]}")
                for node_out in entry.get("outputs", {}).values():
                    for key in ("videos", "gifs", "images"):
                        for f in node_out.get(key, []):
                            if f.get("type") == "temp":
                                continue
                            return self._download(f, out)
                raise RuntimeError("ComfyUI finished but produced no output file")
            time.sleep(1.5)
        raise TimeoutError(f"ComfyUI job {pid} exceeded {self.timeout_s}s")

    def _download(self, f: dict[str, str], out: Path) -> Path:
        r = httpx.get(f"{self.url}/view", params={"filename": f["filename"], "subfolder": f.get("subfolder", ""),
                                                  "type": f.get("type", "output")}, timeout=300)
        r.raise_for_status()
        out = out.with_suffix(Path(f["filename"]).suffix or out.suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.content)
        return out

    def free(self) -> None:
        try:
            httpx.post(f"{self.url}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        except httpx.HTTPError:
            pass


class _ComfyBase:
    def __init__(self, workflow: str, url: str = "http://127.0.0.1:8188", mem_gb: float = 0,
                 timeout_s: float = 3600, extra: dict[str, Any] | None = None):
        self.workflow_path = Path(workflow)
        self.template = json.loads(self.workflow_path.read_text())
        self.client = _ComfyClient(url, timeout_s)
        self.mem_gb = mem_gb
        self.extra = extra or {}
        self.shared_memory_key = f"comfyui:{url}"  # image + video share one ComfyUI process

    def fingerprint(self) -> str:
        return f"comfy:{self.workflow_path.name}:{stable_hash(self.template, self.extra)}"

    def unload(self) -> None:
        self.client.free()

    def _run(self, values: dict[str, Any], out: Path) -> Path:
        wf = fill_template(copy.deepcopy(self.template), {**self.extra, **values})
        return self.client.run(wf, out)


class ComfyImage(_ComfyBase, ImageBackend):
    def generate(self, prompt, *, out, negative="", refs=None, width=832, height=480, seed=0) -> Path:
        vals: dict[str, Any] = {"prompt": prompt, "negative": negative, "seed": seed, "width": width, "height": height}
        for i, r in enumerate(refs or []):
            vals[f"ref_{i}"] = self.client.upload(Path(r))
        return self._run(vals, out)


class ComfyVideo(_ComfyBase, VideoBackend):
    def __init__(self, *args, produces_audio: bool = False, frame_rule: str = "8n+1", **kw):
        super().__init__(*args, **kw)
        self.produces_audio = produces_audio
        self.frame_rule = frame_rule  # Wan/LTX want 4n+1 or 8n+1 frame counts

    def _frames(self, fps: int, duration_s: float) -> int:
        n = round(fps * duration_s)
        step = {"8n+1": 8, "4n+1": 4}.get(self.frame_rule)
        return (n // step) * step + 1 if step else n

    def generate(self, prompt, *, out, first_frame=None, negative="", width=832, height=480,
                 fps=24, duration_s=4.0, seed=0) -> Path:
        vals: dict[str, Any] = {"prompt": prompt, "negative": negative, "seed": seed, "width": width,
                                "height": height, "fps": fps, "duration": duration_s,
                                "frames": self._frames(fps, duration_s)}
        if first_frame:
            vals["first_frame"] = self.client.upload(Path(first_frame))
        return self._run(vals, out)
