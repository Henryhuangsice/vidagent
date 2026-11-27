"""Backend interfaces. Agents only see these; swapping a model = editing YAML.

When you train your own video model later, implement VideoBackend.generate
and point `roles.animator` at it — nothing above this layer changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class Backend:
    name: str = "backend"
    mem_gb: float = 0.0
    shared_memory_key: str | None = None  # backends living in one process (e.g. one ComfyUI) share it

    @classmethod
    def required_env(cls, init_args: dict[str, Any]) -> list[str]:
        """Env vars (API keys) this backend needs, checked before a run starts."""
        return []

    def memory_key(self) -> str:
        return self.shared_memory_key or self.name

    def load(self) -> None:
        """Most servers load lazily on first request; override if explicit warm-up helps."""

    def unload(self) -> None:
        """Free memory held by this backend (default: nothing to do)."""

    def fingerprint(self) -> str:
        """Identifies the model+settings; part of every cache key."""
        return type(self).__name__


class ChatBackend(Backend):
    """Text LLM or VLM (images optional)."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[Path] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> str:
        raise NotImplementedError


class ImageBackend(Backend):
    def generate(
        self,
        prompt: str,
        *,
        out: Path,
        negative: str = "",
        refs: list[Path] | None = None,
        width: int = 832,
        height: int = 480,
        seed: int = 0,
    ) -> Path:
        raise NotImplementedError


class VideoBackend(Backend):
    produces_audio: bool = False

    def generate(
        self,
        prompt: str,
        *,
        out: Path,
        first_frame: Path | None = None,
        negative: str = "",
        width: int = 832,
        height: int = 480,
        fps: int = 24,
        duration_s: float = 4.0,
        seed: int = 0,
    ) -> Path:
        raise NotImplementedError
