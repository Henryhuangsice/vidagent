"""Any OpenAI-compatible chat server: Ollama, LM Studio, mlx_lm.server, vLLM, cloud APIs.

Used both as text LLM and as VLM (images are sent as base64 data URLs).
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from vidagent.backends.base import ChatBackend
from vidagent.core.util import send_with_retry

log = logging.getLogger("vidagent")


class OpenAICompatChat(ChatBackend):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,   # name of the env var holding the key; never put keys in YAML
        mem_gb: float = 0,
        structured: str = "json_schema",  # json_schema | json_object | none
        provider: str = "generic",        # 'lmstudio' (lms unload) / 'ollama' (keep_alive=0) enable explicit unload
        timeout_s: float = 600,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        fallback_models: list[str] | None = None,  # same endpoint/key; used when `model` stays rate-limited
        retries: int = 5,
    ):
        self.fallback_models = list(fallback_models or [])
        self.retries = retries
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.mem_gb = mem_gb
        self.structured = structured
        self.provider = provider
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}

    @classmethod
    def required_env(cls, init_args: dict[str, Any]) -> list[str]:
        return [init_args["api_key_env"]] if init_args.get("api_key_env") else []

    def fingerprint(self) -> str:
        return f"openai:{self.base_url}:{self.model}"

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        return {"Authorization": f"Bearer {key}"} if key else {}

    @staticmethod
    def _image_part(path: Path) -> dict[str, Any]:
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        data = base64.b64encode(path.read_bytes()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}

    def chat(self, messages, *, images=None, json_schema=None, temperature=0.7) -> str:
        msgs = [dict(m) for m in messages]
        if images:
            last = next(i for i in range(len(msgs) - 1, -1, -1) if msgs[i]["role"] == "user")
            msgs[last]["content"] = [{"type": "text", "text": msgs[last]["content"]},
                                     *[self._image_part(Path(p)) for p in images]]
        body: dict[str, Any] = {"model": self.model, "messages": msgs, "temperature": temperature, **self.extra_body}
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        if json_schema and self.structured == "json_schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": json_schema.get("title", "output"), "schema": json_schema}}
        elif json_schema and self.structured == "json_object":
            body["response_format"] = {"type": "json_object"}
        # Overloaded free tiers can stay at 429 for minutes: retry, then try each fallback model.
        for model in [self.model, *self.fallback_models]:
            body["model"] = model
            r = send_with_retry(lambda: httpx.post(f"{self.base_url}/chat/completions", json=body,
                                                   headers=self._headers(), timeout=self.timeout_s),
                                attempts=self.retries)
            if r.status_code != 429:
                break
            log.warning("  %s still rate-limited after %d tries", model, self.retries)
        if r.status_code >= 400:
            raise RuntimeError(f"chat {model} {r.status_code}: {r.text[:800]}")
        return r.json()["choices"][0]["message"]["content"] or ""

    def unload(self) -> None:
        if self.provider == "lmstudio" and shutil.which("lms"):
            subprocess.run(["lms", "unload", self.model], capture_output=True, timeout=60)
        elif self.provider == "ollama":
            root = self.base_url.removesuffix("/v1")
            try:
                httpx.post(f"{root}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30)
            except httpx.HTTPError:
                pass
