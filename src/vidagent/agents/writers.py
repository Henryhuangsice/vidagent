"""Planning agents (text LLM): screenwriter, storyboard artist, prompt engineer."""

from __future__ import annotations

import json

from vidagent.agents.base import Agent
from vidagent.schemas import Project, Script, Shot, ShotPrompts, StoryboardPlan

PROMPT_GUIDES = {
    "ltx": (
        "Write the video prompt as ONE flowing paragraph in chronological order: start with the main action, "
        "then specific movements and gestures, character appearance, background and environment, camera angle "
        "and movement, lighting and color. Be literal and precise, around 80-150 words. If there is dialogue, "
        "describe who speaks and quote the line; describe ambient sound."
    ),
    "wan": (
        "Structure the video prompt as: subject (with fixed appearance) + scene + motion + camera language + "
        "atmosphere/style. Concrete nouns and verbs, 50-120 words, no abstract wording."
    ),
    "generic": "Write a clear, concrete, visual description of the shot, 60-120 words.",
}


class Screenwriter(Agent):
    role = "screenwriter"
    temperature = 0.8
    system = (
        "You are an award-winning screenwriter and director planning a SHORT video (under one minute). "
        "Turn the user's idea into a compact script: a style bible, a small cast (1-3 characters), "
        "1-3 locations and 3-8 story beats. Character 'appearance' must be a fixed, concrete visual identity "
        "in English (age, face, hair, outfit with colors, distinctive props): it is pasted verbatim into every "
        "image and video prompt to keep characters consistent. Keep ids short ascii slugs. Visual fields in "
        "English; names and beats may use the user's language."
    )

    def run(self, idea: str) -> Script:
        return self.ask(Script, f"IDEA: {idea}")


class StoryboardArtist(Agent):
    role = "storyboard"
    temperature = 0.6
    system = (
        "You are a storyboard artist and cinematographer. Break the script into shots for an AI video model: "
        "each shot is ONE continuous action of 2-6 seconds with no cuts inside, a single clear camera move, "
        "and only characters/scenes from the script (use their ids). Vary shot sizes for rhythm, keep screen "
        "direction consistent, and make consecutive shots visually continuous. 'action' in English, concrete "
        "and filmable. 'dialogue' in {language}, short, at most one line per shot."
    )

    def system_prompt(self) -> str:
        return self.system.format(language=self.ctx.p.language)

    def run(self, project: Project, max_shots: int, default_seconds: float) -> list[Shot]:
        script = {"style": project.style.model_dump(), "characters": [c.model_dump(include={"id", "name", "appearance"})
                  for c in project.characters], "scenes": [s.model_dump(include={"id", "name", "description"})
                  for s in project.scenes], "beats": project.beats}
        plan = self.ask(StoryboardPlan, f"Maximum {max_shots} shots, default {default_seconds}s each.\n"
                        f"SCRIPT:\n{json.dumps(script, ensure_ascii=False, indent=1)}")
        valid_chars = {c.id for c in project.characters}
        valid_scenes = {s.id for s in project.scenes}
        shots = []
        for i, sp in enumerate(plan.shots[:max_shots]):
            d = sp.model_dump()
            d["character_ids"] = [c for c in sp.character_ids if c in valid_chars]
            if sp.scene_id not in valid_scenes and project.scenes:
                d["scene_id"] = project.scenes[0].id
            d["duration_s"] = min(max(sp.duration_s or default_seconds, 1.0), 10.0)
            shots.append(Shot(id=f"s{i + 1:02d}", **d))
        return shots


class PromptEngineer(Agent):
    role = "prompter"
    temperature = 0.4
    system = (
        "You are a prompt engineer for image and video diffusion models. For one shot, write: "
        "(1) image_prompt for its FIRST FRAME keyframe (a still: composition, subject pose, environment, "
        "lighting, style; no motion words), (2) video_prompt describing the motion from that frame, "
        "(3) a short negative_prompt. Always paste each character's appearance text verbatim and the global "
        "visual style. {guide}"
    )

    def system_prompt(self) -> str:
        return self.system.format(guide=PROMPT_GUIDES.get(self.ctx.p.prompt_style, PROMPT_GUIDES["generic"]))

    def run(self, project: Project, shot: Shot) -> ShotPrompts:
        chars = [project.character(c) for c in shot.character_ids]
        scene = project.scene(shot.scene_id)
        payload = {
            "visual_style": project.style.visual_style, "color_palette": project.style.color_palette,
            "scene": scene.description if scene else "",
            "characters": {c.name: c.appearance for c in chars if c},
            "shot": shot.model_dump(include={"shot_size", "camera", "action", "dialogue", "sound", "duration_s"}),
        }
        return self.ask(ShotPrompts, "SHOT:\n" + json.dumps(payload, ensure_ascii=False, indent=1))
