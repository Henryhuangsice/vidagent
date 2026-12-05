"""In-process VLM on Apple silicon through mlx-vlm (e.g. Qwen3-VL-8B-Instruct 4-bit).

No server, no rate limit, deterministic at temperature 0: what a benchmark run needs.
Images are attached to the last user turn, as OpenAICompatChat does.
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path
from typing import Any

from vidagent.backends.base import ChatBackend

log = logging.getLogger("vidagent")


class MLXVLMChat(ChatBackend):
    def __init__(self, model: str, max_tokens: int = 1024, mem_gb: float = 8.0, json_hint: bool = True):
        self.model = str(Path(model).expanduser()) if model.startswith("~") else model
        self.max_tokens = max_tokens
        self.mem_gb = mem_gb
        self.json_hint = json_hint
        self._m = None
        self._lock = threading.Lock()   # MLX models are not re-entrant
        self.usage = {"calls": 0, "prompt_tokens": 0, "generation_tokens": 0}

    def fingerprint(self) -> str:
        return f"mlx-vlm:{self.model}:{self.max_tokens}"

    def load(self) -> None:
        if self._m is None:
            from mlx_vlm import load

            log.info("  loading %s", self.model)
            self._m = load(self.model)

    def unload(self) -> None:
        if self._m is not None:
            import mlx.core as mx

            self._m = None
            gc.collect()
            mx.clear_cache()

    def chat(self, messages: list[dict[str, Any]], *, images: list[Path] | None = None,
             json_schema: dict[str, Any] | None = None, temperature: float = 0.0) -> str:
        from mlx_vlm import apply_chat_template, generate

        with self._lock:
            self.load()
            model, processor = self._m
            imgs = [str(p) for p in images or []]
            prompt = apply_chat_template(processor, model.config, [dict(m) for m in messages],
                                         num_images=len(imgs))
            res = generate(model, processor, prompt, image=imgs or None, max_tokens=self.max_tokens,
                           temperature=temperature, verbose=False)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += getattr(res, "prompt_tokens", 0)
        self.usage["generation_tokens"] += getattr(res, "generation_tokens", 0)
        return res.text if hasattr(res, "text") else str(res)
