"""Agent base: structured JSON in/out with validation-feedback retries, cache and tracing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from vidagent.core.context import Context
from vidagent.core.util import extract_json, json_skeleton, looks_like_schema, repair_truncated_json, stable_hash

log = logging.getLogger("vidagent")
T = TypeVar("T", bound=BaseModel)


class AgentError(RuntimeError):
    pass


class Agent:
    role: str = "agent"
    system: str = "You are a helpful assistant."
    temperature: float = 0.7
    max_parse_retries: int = 3
    retry_temperature_step: float = 0.3  # at temperature 0 a retry would reproduce the same broken output

    def system_prompt(self) -> str:
        return self.system

    @staticmethod
    def _parse(schema: type[T], raw: str) -> T:
        data = extract_json(raw)
        if looks_like_schema(data):
            raise ValueError("you returned the schema/template itself, not an answer; "
                             "fill in real values for every field")
        return schema.model_validate(data)

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.backend = ctx.backend_for(self.role)

    def ask(self, schema: type[T], user: str, images: list[Path] | None = None) -> T:
        images = [Path(i) for i in images or []]
        json_schema = schema.model_json_schema()
        skeleton, notes = json_skeleton(json_schema)
        fmt = ("\n\nReply with ONLY one JSON object of this shape, with every <placeholder> replaced by a real "
               "value (lists may have any number of items). Do not repeat this template or any schema:\n"
               + json.dumps(skeleton, ensure_ascii=False, indent=1))
        if notes:
            fmt += "\nField notes:\n" + "\n".join(f"- {n}" for n in notes)
        messages = [
            {"role": "system", "content": self.system_prompt() + fmt},
            {"role": "user", "content": user},
        ]
        key = stable_hash("chat", self.backend.fingerprint(), messages, self.temperature, *images)
        cached = self.ctx.cache.get(key)
        if cached is not None:
            self.ctx.tracer.event("llm", self.role, cached=True)
            return schema.model_validate(cached)

        last_err = ""
        base_messages = messages
        for attempt in range(self.max_parse_retries):
            with self.ctx.scheduler.use(self.backend), \
                 self.ctx.tracer.span("llm", self.role, backend=self.backend.name, attempt=attempt):
                raw = self.backend.chat(messages, images=images, json_schema=json_schema,
                                        temperature=self.temperature + attempt * self.retry_temperature_step)
            try:
                obj = self._parse(schema, raw)
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:800]
                truncated = isinstance(e, json.JSONDecodeError) or "no JSON object" in last_err
                if truncated:
                    # Usually max_tokens hit while the model kept enumerating. Keep the complete
                    # prefix if it already satisfies the schema; the answer fields come first.
                    try:
                        obj = schema.model_validate(repair_truncated_json(raw))
                        self.ctx.tracer.event("llm", self.role, salvaged=True, attempt=attempt)
                        log.warning("  %s: reply cut off, kept its complete prefix", self.role)
                        self.ctx.cache.put(key, obj.model_dump(mode="json"))
                        return obj
                    except (ValueError, ValidationError):
                        pass
                log.warning("  %s: invalid JSON (attempt %d): %s", self.role, attempt + 1, last_err[:160])
                if truncated:
                    # Do not echo the broken reply: a model shown its own looping output copies it
                    # verbatim, even at higher temperature.
                    note = ("\n\nKeep the reply short: at most 8 items in any list and at most 40 words in any "
                            "text field (an earlier reply was cut off for being too long).")
                    messages = [*base_messages[:-1], {**base_messages[-1],
                                                      "content": base_messages[-1]["content"] + note}]
                else:
                    messages = [*messages, {"role": "assistant", "content": raw[:4000]},
                                {"role": "user", "content": f"That was not valid for the schema: {last_err}\n"
                                 "Return the corrected JSON object only."}]
                continue
            self.ctx.cache.put(key, obj.model_dump(mode="json"))
            return obj
        raise AgentError(f"{self.role}: no valid output after {self.max_parse_retries} tries: {last_err}")
