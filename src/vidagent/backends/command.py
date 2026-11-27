"""Run any CLI generator (e.g. an MLX LTX port) via an argv template.

Example (check the tool's own README for its real flags):

  class_path: vidagent.backends.command.CommandVideo
  init_args:
    argv: ["uv", "run", "--project", "~/tools/mlx-video", "python", "-m", "mlx_video.generate",
           "--prompt", "{prompt}", "--image", "{first_frame}", "--width", "{width}",
           "--height", "{height}", "--num-frames", "{frames}", "--seed", "{seed}", "--output", "{out}"]
    produces_audio: true
    mem_gb: 20

Each argv element is formatted separately and passed without a shell, so
prompts with quotes or spaces are safe.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from vidagent.backends.base import ImageBackend, VideoBackend


class _CommandBase:
    def __init__(self, argv: list[str], mem_gb: float = 0, timeout_s: float = 3600, cwd: str | None = None):
        self.argv = argv
        self.mem_gb = mem_gb
        self.timeout_s = timeout_s
        self.cwd = os.path.expanduser(cwd) if cwd else None

    def fingerprint(self) -> str:
        return "cmd:" + " ".join(self.argv)

    def _exec(self, values: dict, out: Path) -> Path:
        out.parent.mkdir(parents=True, exist_ok=True)
        argv = [os.path.expanduser(a.format(**values, out=str(out))) for a in self.argv]
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout_s, cwd=self.cwd)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"generator failed ({proc.returncode}): {proc.stderr[-2000:]}")
        return out


class CommandImage(_CommandBase, ImageBackend):
    def generate(self, prompt, *, out, negative="", refs=None, width=832, height=480, seed=0) -> Path:
        refs = refs or []
        return self._exec({"prompt": prompt, "negative": negative, "width": width, "height": height,
                           "seed": seed, "ref_0": refs[0] if refs else ""}, out)


class CommandVideo(_CommandBase, VideoBackend):
    def __init__(self, *args, produces_audio: bool = False, **kw):
        super().__init__(*args, **kw)
        self.produces_audio = produces_audio

    def generate(self, prompt, *, out, first_frame=None, negative="", width=832, height=480,
                 fps=24, duration_s=4.0, seed=0) -> Path:
        frames = (round(fps * duration_s) // 8) * 8 + 1
        return self._exec({"prompt": prompt, "negative": negative, "first_frame": first_frame or "",
                           "width": width, "height": height, "fps": fps, "duration": duration_s,
                           "frames": frames, "seed": seed}, out)
