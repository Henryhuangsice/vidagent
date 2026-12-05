"""YAML config: backends are declared as class_path + init_args (ViMax-style),
roles map each agent to a backend name, pipeline holds generation params."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class PipelineParams(BaseModel):
    width: int = 832
    height: int = 480
    fps: int = 24
    max_shots: int = 6
    default_shot_seconds: float = 4.0
    keyframe_candidates: int = 2
    max_video_retries: int = 2
    pass_score: float = 7.0
    review_frames: int = 3
    language: str = "zh"          # dialogue language
    prompt_style: str = "ltx"     # ltx | wan | generic
    seed: int = 42


class Config(BaseModel):
    project_root: str = "runs"
    memory_budget_gb: float = 38
    cache: bool = True
    backends: dict[str, dict[str, Any]]
    roles: dict[str, str]
    pipeline: PipelineParams = PipelineParams()
    lvqa: dict[str, Any] = {}     # long-video QA params (vidagent.longvideo), unused by idea2video

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


REQUIRED_ROLES = ("screenwriter", "storyboard", "prompter", "selector", "critic", "portrait", "keyframe", "animator")


def instantiate(spec: dict[str, Any], name: str) -> Any:
    module_name, _, cls_name = spec["class_path"].rpartition(".")
    cls = getattr(importlib.import_module(module_name), cls_name)
    obj = cls(**(spec.get("init_args") or {}))
    obj.name = name
    return obj


def build_backends(cfg: Config, required_roles: tuple[str, ...] = REQUIRED_ROLES) -> dict[str, Any]:
    missing = [r for r in required_roles if r not in cfg.roles]
    if missing:
        raise ValueError(f"config.roles missing: {missing}")
    backends = {name: instantiate(spec, name) for name, spec in cfg.backends.items()}
    unknown = {r: b for r, b in cfg.roles.items() if b not in backends}
    if unknown:
        raise ValueError(f"roles point to undefined backends: {unknown}")
    return backends
