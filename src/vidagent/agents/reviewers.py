"""Vision agents (VLM): best-candidate selector (ViMax-style) and video critic."""

from __future__ import annotations

import json
from pathlib import Path

from vidagent.agents.base import Agent
from vidagent.schemas import Critique, Project, Selection, Shot


def _refs_text(project: Project, shot: Shot) -> dict:
    return {
        "style": project.style.visual_style,
        "characters": {c.name: c.appearance for c in (project.character(i) for i in shot.character_ids) if c},
        "shot": shot.model_dump(include={"shot_size", "camera", "action"}),
    }


class KeyframeSelector(Agent):
    role = "selector"
    temperature = 0.0
    system = (
        "You are a film continuity supervisor. The first images are reference portraits of the characters "
        "(if any); the remaining images are candidate keyframes numbered from 0. Pick the candidate that best "
        "matches the shot description and keeps character identity (face, hair, outfit colors) consistent "
        "with the references, with the fewest artifacts (extra limbs, broken hands, garbled text)."
    )

    def run(self, project: Project, shot: Shot, refs: list[Path], candidates: list[Path]) -> int:
        user = (f"{len(refs)} reference image(s), then {len(candidates)} candidates (index 0..{len(candidates) - 1}).\n"
                + json.dumps(_refs_text(project, shot), ensure_ascii=False))
        sel = self.ask(Selection, user, images=[*refs, *candidates])
        return min(sel.best_index, len(candidates) - 1)


class VideoCritic(Agent):
    role = "critic"
    temperature = 0.0
    system = (
        "You are a strict video QA reviewer. You get reference portraits (if any), then frames sampled in "
        "order from a generated clip. Score 0-10 for: matches the intended action and camera, character "
        "identity consistent with references and across frames, no visual artifacts (morphing, melting faces, "
        "extra limbs, flicker), coherent motion. List concrete issues. If score < {pass_score}, write "
        "revised_video_prompt: the original prompt rewritten to avoid those issues (be more explicit, simplify "
        "the motion, restate appearance)."
    )

    def system_prompt(self) -> str:
        return self.system.format(pass_score=self.ctx.p.pass_score)

    def run(self, project: Project, shot: Shot, refs: list[Path], frames: list[Path]) -> Critique:
        user = (f"{len(refs)} reference image(s), then {len(frames)} frames.\n"
                + json.dumps({**_refs_text(project, shot), "video_prompt": shot.video_prompt}, ensure_ascii=False))
        return self.ask(Critique, user, images=[*refs, *frames])
