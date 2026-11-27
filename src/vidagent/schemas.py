"""Structured data passed between agents.

LLM-facing schemas (what a model must output) are kept small; the harness
then copies them into the richer persistent models (Shot, Project, ...).
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- LLM outputs


class StyleBible(BaseModel):
    title: str
    logline: str
    genre: str = ""
    visual_style: str = Field(description="Global look, e.g. 'cinematic, 35mm film grain, warm dusk light'")
    color_palette: str = ""


class CharacterSpec(BaseModel):
    id: str = Field(description="short ascii slug, e.g. 'lin'")
    name: str
    appearance: str = Field(
        description="Fixed, concrete visual identity in English (age, face, hair, outfit colors). "
        "Reused verbatim in every shot prompt."
    )
    personality: str = ""
    voice: str = ""


class SceneSpec(BaseModel):
    id: str = Field(description="short ascii slug, e.g. 'rooftop'")
    name: str
    description: str = Field(description="Location, time of day, lighting, in English")


class Script(BaseModel):
    style: StyleBible
    characters: list[CharacterSpec]
    scenes: list[SceneSpec]
    beats: list[str] = Field(description="Story beats in order")


class ShotPlan(BaseModel):
    scene_id: str
    character_ids: list[str] = []
    duration_s: float = 4.0
    shot_size: str = Field(description="wide / medium / close-up / extreme close-up")
    camera: str = Field(description="static / slow push in / pan left / handheld ...")
    action: str = Field(description="What visibly happens in this shot, in English")
    dialogue: str = ""
    sound: str = ""


class StoryboardPlan(BaseModel):
    shots: list[ShotPlan]


class ShotPrompts(BaseModel):
    image_prompt: str
    video_prompt: str
    negative_prompt: str = ""


class Selection(BaseModel):
    best_index: int = Field(ge=0)
    reason: str = ""


class Critique(BaseModel):
    score: float = Field(ge=0, le=10)
    issues: list[str] = []
    revised_video_prompt: str = Field(
        default="", description="An improved video prompt that fixes the issues; empty if none needed"
    )


# ---------------------------------------------------------- persistent state


class ShotStatus(str, Enum):
    planned = "planned"
    prompted = "prompted"
    keyframed = "keyframed"
    animated = "animated"
    approved = "approved"
    needs_review = "needs_review"  # retry budget exhausted, kept best effort


class Character(CharacterSpec):
    portrait: str | None = None
    hashes: dict[str, str] = {}


class Scene(SceneSpec):
    reference: str | None = None


class Shot(ShotPlan):
    id: str
    image_prompt: str = ""
    video_prompt: str = ""
    negative_prompt: str = ""
    keyframe: str | None = None
    video: str | None = None
    attempts: int = 0
    reroll: int = 0  # bump to draw a new random seed for keyframe + video
    score: float | None = None
    feedback: list[str] = []
    status: ShotStatus = ShotStatus.planned
    hashes: dict[str, str] = {}


class Project(BaseModel):
    id: str
    idea: str
    config_path: str = ""
    style: StyleBible | None = None
    characters: list[Character] = []
    scenes: list[Scene] = []
    beats: list[str] = []
    shots: list[Shot] = []
    final_video: str | None = None
    hashes: dict[str, str] = {}

    def character(self, cid: str) -> Character | None:
        return next((c for c in self.characters if c.id == cid), None)

    def scene(self, sid: str) -> Scene | None:
        return next((s for s in self.scenes if s.id == sid), None)
