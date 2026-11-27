"""Claude via the official Anthropic SDK (text + vision, structured JSON output).

Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login` — the SDK
resolves either automatically. Thinking is adaptive (always on for current
models); depth is set with `effort`. Server-side refusal fallback is enabled
by default (`fallbacks: "default"`), so a policy decline is retried on a
suitable model inside the same call.
"""

from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path
from typing import Any

import anthropic

from vidagent.backends.base import ChatBackend

_KEEP = {"type", "properties", "items", "required", "enum", "description", "anyOf", "const"}


def to_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic JSON schema -> the subset structured outputs accept:
    $refs inlined, every object closed (additionalProperties: false) with all
    properties required. Defaults/bounds are dropped; pydantic re-validates after."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(defs[node["$ref"].split("/")[-1]])
        out = {k: walk(v) if k in ("properties", "items", "anyOf") else v for k, v in node.items() if k in _KEEP}
        if "properties" in out:
            out["properties"] = {k: walk(v) for k, v in node["properties"].items()}
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
            out["type"] = "object"
        return out

    return walk(schema)


class AnthropicChat(ChatBackend):
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",            # low | medium | high | xhigh | max
        max_tokens: int = 16000,
        fallbacks: bool = True,            # server-side refusal fallback (beta)
        api_key_env: str | None = None,    # default: SDK credential chain (ANTHROPIC_API_KEY / ant auth profile)
        timeout_s: float = 600,
        mem_gb: float = 0,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.mem_gb = mem_gb
        self._client: anthropic.Anthropic | None = None

    @classmethod
    def required_env(cls, init_args: dict[str, Any]) -> list[str]:
        if init_args.get("api_key_env"):
            return [init_args["api_key_env"]]
        # unset ANTHROPIC_API_KEY is fine if an `ant auth login` profile exists
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") \
                or (Path.home() / ".config" / "anthropic").exists():
            return []
        return ["ANTHROPIC_API_KEY"]

    def fingerprint(self) -> str:
        return f"anthropic:{self.model}:{self.effort}"

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            kw: dict[str, Any] = {"timeout": self.timeout_s}
            if self.api_key_env:
                kw["api_key"] = os.environ[self.api_key_env]
            self._client = anthropic.Anthropic(**kw)
        return self._client

    @staticmethod
    def _image_block(path: Path) -> dict[str, Any]:
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        data = base64.standard_b64encode(path.read_bytes()).decode()
        return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}

    def chat(self, messages, *, images=None, json_schema=None, temperature=0.7) -> str:
        # temperature is ignored: current Claude models reject sampling parameters
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        if images:
            last = max(i for i, m in enumerate(convo) if m["role"] == "user")
            convo[last]["content"] = [*[self._image_block(Path(p)) for p in images],
                                      {"type": "text", "text": convo[last]["content"]}]

        output_config: dict[str, Any] = {"effort": self.effort}
        if json_schema:
            output_config["format"] = {"type": "json_schema", "schema": to_strict_schema(json_schema)}
        kw: dict[str, Any] = {}
        if system:
            kw["system"] = system
        if self.fallbacks:
            kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")

        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=self.max_tokens, messages=convo, output_config=output_config, **kw,
        )
        if resp.stop_reason == "refusal":
            cat = resp.stop_details.category if resp.stop_details else None
            raise RuntimeError(f"Claude declined this request (category: {cat})")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"output hit max_tokens={self.max_tokens}; raise it in the config")
        return next((b.text for b in resp.content if b.type == "text"), "")
