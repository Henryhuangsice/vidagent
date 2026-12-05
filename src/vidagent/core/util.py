"""Hashing, JSON extraction and ffmpeg helpers."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


RETRY_STATUS = {429, 500, 502, 503, 504}


def send_with_retry(send, *, attempts: int = 5, base_s: float = 2.0, sleep=None):
    """Call send() -> httpx.Response, retrying rate limits (429) and 5xx with exponential
    backoff (honours Retry-After). Free API tiers throttle in bursts; one retry is often enough."""
    import time

    sleep = sleep or time.sleep
    for i in range(attempts):
        r = send()
        if r.status_code not in RETRY_STATUS or i == attempts - 1:
            return r
        try:
            wait = float(r.headers.get("retry-after", ""))
        except ValueError:
            wait = base_s * 2 ** i
        sleep(min(wait, 60))
    return r


def stable_hash(*parts: Any) -> str:
    """Hash arbitrary JSON-able values (paths are hashed by file content)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, Path):
            h.update(file_hash(p).encode())
        else:
            h.update(json.dumps(p, sort_keys=True, ensure_ascii=False, default=str).encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def file_hash(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def json_skeleton(schema: dict[str, Any]) -> tuple[Any, list[str]]:
    """A fill-in example of a JSON schema plus field notes, e.g. {"best_index": "<integer >= 0>"}.
    Small models given a raw JSON Schema often echo the schema itself instead of an instance."""
    defs = schema.get("$defs", {})
    notes: list[str] = []

    def walk(node: dict[str, Any], path: str) -> Any:
        if "$ref" in node:
            node = defs[node["$ref"].rsplit("/", 1)[-1]]
        if "anyOf" in node:
            node = next((n for n in node["anyOf"] if n.get("type") != "null"), node["anyOf"][0])
        if node.get("description") and path:
            notes.append(f"{path}: {node['description']}")
        t = node.get("type")
        if t == "object" or "properties" in node:
            return {k: walk(v, f"{path}.{k}" if path else k) for k, v in node.get("properties", {}).items()}
        if t == "array":
            return [walk(node.get("items", {}), f"{path}[]")]
        if "enum" in node:
            return " | ".join(map(str, node["enum"]))
        bounds = [f">= {node['minimum']}"] if "minimum" in node else []
        bounds += [f"<= {node['maximum']}"] if "maximum" in node else []
        return f"<{' '.join([t or 'value', *bounds])}>"

    return walk(schema, ""), notes


def looks_like_schema(obj: Any) -> bool:
    return isinstance(obj, dict) and "properties" in obj and obj.get("type") == "object"


_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Pull the first JSON object out of a model reply (handles <think> and ``` fences)."""
    text = _THINK.sub("", text).strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("no JSON object found in model output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def repair_truncated_json(text: str, max_backoff: int = 64) -> Any:
    """Recover the complete prefix of a JSON object that was cut off mid-generation
    (max_tokens hit while the model kept enumerating). Closes an open string, drops a
    dangling key or comma and closes open brackets; if that still does not parse, backs off
    to the previous structural comma and tries again. Raises ValueError if nothing parses."""
    text = _THINK.sub("", text).strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found in model output")
    text = text[start:]
    commas: list[int] = []  # positions of commas outside strings
    stack: list[str] = []
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
            if not stack:
                return json.loads(text[: i + 1])  # complete object after all
        elif ch == ",":
            commas.append(i)

    def close(s: str) -> str:
        st: list[str] = []
        q = e = False
        for ch in s:
            if q:
                if e:
                    e = False
                elif ch == "\\":
                    e = True
                elif ch == '"':
                    q = False
            elif ch == '"':
                q = True
            elif ch in "{[":
                st.append("}" if ch == "{" else "]")
            elif ch in "}]" and st:
                st.pop()
        if q:
            s += '"'
        s = re.sub(r'[,:\s]+$', "", s)
        s = re.sub(r',\s*"[^"]*"$', "", s) if st and st[-1] == "}" and s.rstrip().endswith('"') and \
            re.search(r'[{,]\s*"[^"]*"$', s) else s  # dangling key without value
        return s + "".join(reversed(st))

    for cut in [len(text), *reversed(commas)][:max_backoff]:
        try:
            return json.loads(close(text[:cut]))
        except json.JSONDecodeError:
            continue
    raise ValueError("could not repair truncated JSON")


# ------------------------------------------------------------------ ffmpeg


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} not found on PATH (brew install ffmpeg)")


def run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{proc.stderr[-2000:]}")
    return proc.stdout


def probe_duration(video: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)])
    return float(out.strip() or 0)


def has_audio(video: Path) -> bool:
    out = run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
               "-of", "csv=p=0", str(video)])
    return bool(out.strip())


def extract_frames(video: Path, n: int, out_dir: Path) -> list[Path]:
    """Grab n evenly spaced frames (for VLM review)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = max(probe_duration(video), 0.1)
    frames = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        p = out_dir / f"{video.stem}_f{i}.jpg"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(p)])
        frames.append(p)
    return frames
