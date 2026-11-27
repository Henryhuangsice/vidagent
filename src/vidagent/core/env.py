"""API keys: read from <home>/.env (never from YAML), checked before a run starts."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import yaml


def load_dotenv(path: Path) -> list[str]:
    """Minimal KEY=VALUE loader. Existing environment variables win. Returns names loaded."""
    loaded = []
    if not path.exists():
        return loaded
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.removeprefix("export ").partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val
            loaded.append(key)
    return loaded


def missing_keys(config_path: Path) -> list[str]:
    """Env vars required by a config's backends that are not set (no backend is instantiated)."""
    spec = yaml.safe_load(Path(config_path).read_text())
    needed: list[str] = []
    for b in (spec.get("backends") or {}).values():
        module, _, cls = b["class_path"].rpartition(".")
        try:
            klass = getattr(importlib.import_module(module), cls)
        except (ImportError, AttributeError):
            continue
        fn = getattr(klass, "required_env", None)
        if fn:
            needed += fn(b.get("init_args") or {})
    return sorted({k for k in needed if not os.environ.get(k)})
