"""Planner, Grounder and Answerer: harness Agents (Agent.ask = Pydantic-validated JSON with
validation-feedback retries, content-addressed cache and tracing) specialised for video QA."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from vidagent.agents.base import Agent
from vidagent.longvideo.data import Question, hms

# ------------------------------------------------------------------ schemas


class Plan(BaseModel):
    kind: Literal["local", "global", "temporal", "counting"] = Field(
        description="local: answerable from one moment; global: needs the whole video (topic, summary); "
                    "temporal: order or timing of events; counting: occurrences spread over the video")
    queries: list[str] = Field(description="2-6 short visual descriptions to search frames with, e.g. "
                                           "'a man in a red jacket holding a trophy' (concrete, no question words)")
    keywords: list[str] = Field(default_factory=list, description="words likely spoken in the video, for subtitle search")
    needs_text: bool = Field(False, description="true if the answer requires reading small on-screen text")


class Observation(BaseModel):
    time: str = Field(description="timestamp printed on the frame, HH:MM:SS")
    what: str = Field(description="what this frame shows that matters for the question")
    supports: str = Field("", description="option letter this frame supports, or empty")


class Grounding(BaseModel):
    @field_validator("observations", "next_queries", mode="before")
    @classmethod
    def _cap(cls, v):
        return list(v)[:8] if isinstance(v, list) else v

    observations: list[Observation] = Field(default_factory=list, description="only frames relevant to the question, at most 8")
    summary: str = Field(description="one or two sentences on what these frames show overall")
    sufficient: bool = Field(description="true only if the evidence seen so far is enough to answer confidently")
    next_queries: list[str] = Field(default_factory=list, description="visual descriptions of what still needs to be found")
    focus_start: str = Field("", description="HH:MM:SS start of a time window worth a closer look, or empty")
    focus_end: str = Field("", description="HH:MM:SS end of that window, or empty")


class Answer(BaseModel):
    answer: Literal["A", "B", "C", "D"]
    confidence: float = Field(ge=0, le=1)
    evidence_times: list[str] = Field(default_factory=list, description="HH:MM:SS of the frames the answer relies on")
    rationale: str = Field(description="one or two sentences")

    @field_validator("evidence_times", mode="before")
    @classmethod
    def _cap(cls, v):
        return list(v)[:8] if isinstance(v, list) else v

    @field_validator("answer", mode="before")
    @classmethod
    def _letter(cls, v):
        s = str(v).strip().lstrip("(").upper()
        return s[:1] if s[:1] in "ABCD" else s


def parse_hms(s: str) -> float | None:
    try:
        parts = [float(x) for x in s.strip().split(":")]
    except ValueError:
        return None
    if not parts or len(parts) > 3:
        return None
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def frame_legend(times: list[float]) -> str:
    return "\n".join(f"Image {i + 1}: {hms(t)}" for i, t in enumerate(times))


# ------------------------------------------------------------------ agents


class Planner(Agent):
    role = "planner"
    temperature = 0.0
    system = ("You plan how to search a long video (30-60 minutes) to answer a multiple-choice question. "
              "Frames are retrieved with an image-text embedding model, so search queries must describe what "
              "would be visible on screen: objects, people, actions, scenes, on-screen text. Write one query per "
              "visually distinct option when options name different things.")

    def run(self, q: Question) -> Plan:
        return self.ask(Plan, q.prompt_block())


class Grounder(Agent):
    role = "grounder"
    temperature = 0.0
    system = ("You inspect frames sampled from a long video to collect evidence for a multiple-choice question. "
              "Each image has its timestamp printed in the top-left corner. Report only what is actually visible; "
              "do not guess the answer from general knowledge. Say sufficient=true only when the frames seen so far "
              "settle the question.")

    def run(self, q: Question, times: list[float], images: list[Path], duration: float, notes: str,
            subtitles: str = "") -> Grounding:
        user = (f"Video length: {hms(duration)}.\nQuestion:\n{q.prompt_block()}\n\n"
                f"Frames shown now (in order):\n{frame_legend(times)}\n")
        if notes:
            user += f"\nEvidence collected earlier:\n{notes}\n"
        if subtitles:
            user += f"\nSubtitle excerpts:\n{subtitles}\n"
        return self.ask(Grounding, user, images=images)


class Answerer(Agent):
    role = "answerer"
    temperature = 0.0
    system = ("You answer a multiple-choice question about a long video. You see a selection of frames (timestamp "
              "in the top-left corner of each) and possibly notes from an earlier inspection. Use the frames and "
              "notes as evidence; if they do not settle it, pick the most likely option. Answer with one letter.")

    def run(self, q: Question, times: list[float], images: list[Path], duration: float | None,
            notes: str = "", subtitles: str = "", frames_first: bool = False) -> Answer:
        user = f"Question:\n{q.prompt_block()}\n"
        if duration:
            user = f"Video length: {hms(duration)}.\n" + user
        if times:
            user += f"\nFrames (in order):\n{frame_legend(times)}\n"
        else:
            user += "\nNo frames are available; answer from the question alone.\n"
        if notes:
            user += f"\nNotes from inspecting the video:\n{notes}\n"
        if subtitles:
            user += f"\nSubtitle excerpts:\n{subtitles}\n"
        if frames_first and times:
            user += ("\nLook at every frame above before answering. Notes may be incomplete; if a frame shows "
                     "something the notes missed, trust the frame.\n")
        return self.ask(Answer, user, images=images)
