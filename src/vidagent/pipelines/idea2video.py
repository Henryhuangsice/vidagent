"""Idea -> finished video.

Deterministic outer graph; agents only make the judgement/creative calls.
Stages are grouped by model type (all LLM work, then images, then video)
so the memory scheduler swaps models as rarely as possible.

Every stage is incremental: each item stores a hash of its inputs, and an
item is regenerated only when that hash changes. Edit project.json by hand
(e.g. a shot's action) and re-run: only that shot is redone downstream.

  script      Screenwriter      idea -> style bible, characters, scenes, beats
  storyboard  StoryboardArtist  script -> shots
  prompts     PromptEngineer    shot -> image/video/negative prompts
  portraits   image backend     character reference portraits (consistency anchors)
  keyframes   image + VLM       N candidates per shot, KeyframeSelector picks one
  animate     video backend     keyframe + video prompt -> clip
  review      VLM + video       VideoCritic scores; failing shots get a revised prompt and retry
  edit        ffmpeg            normalize + concat -> final.mp4
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Callable

from vidagent.agents.editor import assemble
from vidagent.agents.reviewers import KeyframeSelector, VideoCritic
from vidagent.agents.writers import PromptEngineer, Screenwriter, StoryboardArtist
from vidagent.core.context import Context
from vidagent.core.util import extract_frames, file_hash, require_ffmpeg, stable_hash
from vidagent.schemas import Character, Project, Scene, Shot, ShotStatus

log = logging.getLogger("vidagent")

STAGES = ("script", "storyboard", "prompts", "portraits", "keyframes", "animate", "review", "edit")


class Idea2Video:
    def __init__(self, ctx: Context):
        require_ffmpeg()
        self.ctx = ctx
        self.p = ctx.p
        self.screenwriter = Screenwriter(ctx)
        self.storyboard = StoryboardArtist(ctx)
        self.prompter = PromptEngineer(ctx)
        self.selector = KeyframeSelector(ctx)
        self.critic = VideoCritic(ctx)
        self.portrait_be = ctx.backend_for("portrait")
        self.keyframe_be = ctx.backend_for("keyframe")
        self.video_be = ctx.backend_for("animator")
        self.project: Project | None = None

    # ------------------------------------------------------------ plumbing

    def new_project(self, idea: str, config_path: str = "") -> Project:
        return Project(id=self.ctx.store.new_id(), idea=idea, config_path=config_path)

    def run(self, project: Project, until: str | None = None,
            on_stage: Callable[[str, str], None] | None = None) -> Project:
        """on_stage(stage, 'start' | 'done') lets a UI follow progress."""
        if until and until not in STAGES:
            raise ValueError(f"--until must be one of {STAGES}")
        self.project = project
        self.ctx.tracer.set_path(self.ctx.store.dir(project) / "trace.jsonl")
        self.ctx.store.save(project)
        for stage in STAGES:
            if on_stage:
                on_stage(stage, "start")
            with self.ctx.tracer.span("stage", stage):
                getattr(self, f"_{stage}")(project)
            self.ctx.store.save(project)
            if on_stage:
                on_stage(stage, "done")
            if stage == until:
                log.info("⏸ paused after '%s' — edit %s then `vidagent resume`", stage,
                         self.ctx.store.dir(project) / "project.json")
                break
        self.ctx.scheduler.release_all()
        return project

    def _abs(self, rel: str | None) -> Path | None:
        return self.ctx.store.dir(self.project) / rel if rel else None

    def _rel(self, path: Path) -> str:
        return str(path.relative_to(self.ctx.store.dir(self.project)))

    def _dir(self, kind: str) -> Path:
        return self.ctx.store.asset_dir(self.project, kind)

    def _shot_seed(self, shot: Shot) -> int:
        return self.p.seed + int(shot.id.lstrip("s") or 0) * 100 + shot.reroll * 1009

    def _refs(self, pr: Project, shot: Shot) -> list[Path]:
        refs = []
        for cid in shot.character_ids:
            c = pr.character(cid)
            if c and c.portrait and self._abs(c.portrait).exists():
                refs.append(self._abs(c.portrait))
        return refs

    # -------------------------------------------------------------- stages

    def _script(self, pr: Project) -> None:
        h = stable_hash(pr.idea, self.screenwriter.backend.fingerprint())
        if pr.hashes.get("script") == h and pr.style:
            return
        sc = self.screenwriter.run(pr.idea)
        pr.style = sc.style
        pr.characters = [Character(**c.model_dump()) for c in sc.characters]
        pr.scenes = [Scene(**s.model_dump()) for s in sc.scenes]
        pr.beats = sc.beats
        pr.shots = []
        pr.hashes["script"] = h
        log.info("  %s — %d characters, %d scenes, %d beats", sc.style.title, len(sc.characters),
                 len(sc.scenes), len(sc.beats))

    def _storyboard(self, pr: Project) -> None:
        h = stable_hash(pr.style.model_dump(), [c.model_dump(include={"id", "name"}) for c in pr.characters],
                        [s.model_dump(include={"id", "description"}) for s in pr.scenes], pr.beats, self.p.max_shots)
        if pr.hashes.get("storyboard") == h and pr.shots:
            return
        pr.shots = self.storyboard.run(pr, self.p.max_shots, self.p.default_shot_seconds)
        pr.hashes["storyboard"] = h
        log.info("  %d shots, %.0fs total", len(pr.shots), sum(s.duration_s for s in pr.shots))

    def _prompts(self, pr: Project) -> None:
        for shot in pr.shots:
            scene = pr.scene(shot.scene_id)
            h = stable_hash(shot.model_dump(include={"scene_id", "character_ids", "duration_s", "shot_size",
                                                     "camera", "action", "dialogue", "sound"}),
                            pr.style.visual_style, pr.style.color_palette,
                            [pr.character(c).appearance for c in shot.character_ids if pr.character(c)],
                            scene.description if scene else "", self.p.prompt_style,
                            self.prompter.backend.fingerprint())
            if shot.hashes.get("prompts") == h:
                continue
            sp = self.prompter.run(pr, shot)
            shot.image_prompt, shot.video_prompt, shot.negative_prompt = sp.image_prompt, sp.video_prompt, sp.negative_prompt
            shot.attempts, shot.feedback, shot.score = 0, [], None
            shot.status = ShotStatus.prompted
            shot.hashes = {"prompts": h}
            self.ctx.store.save(pr)

    def _portraits(self, pr: Project) -> None:
        be = self.portrait_be
        for c in pr.characters:
            h = stable_hash(c.appearance, pr.style.visual_style, be.fingerprint(), self.p.width, self.p.height)
            if c.hashes.get("portrait") == h and c.portrait and self._abs(c.portrait).exists():
                continue
            prompt = (f"character reference portrait, full body, front view, neutral grey studio background, "
                      f"even lighting, {c.appearance}, {pr.style.visual_style}")
            with self.ctx.scheduler.use(be), self.ctx.tracer.span("image", "portrait", id=c.id):
                out = be.generate(prompt, out=self._dir("portraits") / f"{c.id}.png",
                                  negative="multiple people, cropped, text, watermark",
                                  width=self.p.width, height=self.p.height, seed=self.p.seed)
            c.portrait = self._rel(out)
            c.hashes["portrait"] = h
            self.ctx.store.save(pr)

    def _keyframes(self, pr: Project) -> None:
        be, n = self.keyframe_be, max(1, self.p.keyframe_candidates)
        todo: list[tuple[Shot, str, list[Path]]] = []
        # phase 1: image model generates all candidates
        for shot in pr.shots:
            refs = self._refs(pr, shot)
            h = stable_hash(shot.image_prompt, shot.negative_prompt, *refs, self.p.width, self.p.height,
                            self._shot_seed(shot), n, be.fingerprint(), self.selector.backend.fingerprint())
            if shot.hashes.get("keyframe") == h and shot.keyframe and self._abs(shot.keyframe).exists():
                continue
            cands = []
            for i in range(n):
                with self.ctx.scheduler.use(be), self.ctx.tracer.span("image", "keyframe", shot=shot.id, cand=i):
                    cands.append(be.generate(shot.image_prompt, out=self._dir("keyframes") / f"{shot.id}_c{i}.png",
                                             negative=shot.negative_prompt, refs=refs, width=self.p.width,
                                             height=self.p.height, seed=self._shot_seed(shot) + i))
            todo.append((shot, h, cands))
        # phase 2: VLM picks the best candidate per shot
        for shot, h, cands in todo:
            best = self.selector.run(pr, shot, self._refs(pr, shot), cands) if len(cands) > 1 else 0
            dst = self._dir("keyframes") / f"{shot.id}{cands[best].suffix}"
            shutil.copyfile(cands[best], dst)
            shot.keyframe = self._rel(dst)
            shot.hashes["keyframe"] = h
            shot.status = ShotStatus.keyframed
            self.ctx.store.save(pr)

    def _video_hash(self, shot: Shot) -> str:
        return stable_hash(shot.video_prompt, shot.negative_prompt, self._abs(shot.keyframe), shot.duration_s,
                           self.p.fps, self.p.width, self.p.height, self._shot_seed(shot) + shot.attempts,
                           self.video_be.fingerprint())

    def _animate_one(self, shot: Shot) -> None:
        h = self._video_hash(shot)
        if shot.hashes.get("video") == h and shot.video and self._abs(shot.video).exists():
            return
        be = self.video_be
        with self.ctx.scheduler.use(be), self.ctx.tracer.span("video", "animate", shot=shot.id, attempt=shot.attempts):
            out = be.generate(shot.video_prompt, out=self._dir("videos") / f"{shot.id}_a{shot.attempts}.mp4",
                              first_frame=self._abs(shot.keyframe), negative=shot.negative_prompt,
                              width=self.p.width, height=self.p.height, fps=self.p.fps,
                              duration_s=shot.duration_s, seed=self._shot_seed(shot) + shot.attempts)
        shot.video = self._rel(out)
        shot.hashes["video"] = h
        shot.status = ShotStatus.animated
        self.ctx.store.save(self.project)

    def _animate(self, pr: Project) -> None:
        for shot in pr.shots:
            self._animate_one(shot)

    def _review(self, pr: Project) -> None:
        pending = [s for s in pr.shots if s.video and s.hashes.get("review") != file_hash(self._abs(s.video))]
        rnd = 0
        while pending:
            retry: list[Shot] = []
            for shot in pending:  # VLM phase
                video = self._abs(shot.video)
                frames = extract_frames(video, self.p.review_frames, self._dir("frames"))
                c = self.critic.run(pr, shot, self._refs(pr, shot), frames)
                shot.score = c.score
                if c.score >= self.p.pass_score:
                    shot.status = ShotStatus.approved
                    shot.hashes["review"] = file_hash(video)
                elif shot.attempts < self.p.max_video_retries:
                    shot.attempts += 1
                    shot.feedback.append(f"try {shot.attempts}: score {c.score}: " + "; ".join(c.issues))
                    if c.revised_video_prompt:
                        shot.video_prompt = c.revised_video_prompt
                    retry.append(shot)
                else:
                    shot.status = ShotStatus.needs_review
                    shot.hashes["review"] = file_hash(video)
                    log.warning("  %s kept after %d retries (score %.1f): %s", shot.id, shot.attempts, c.score,
                                "; ".join(c.issues))
                self.ctx.store.save(pr)
            rnd += 1
            if retry:
                log.info("  review round %d: retrying %s", rnd, ", ".join(s.id for s in retry))
            for shot in retry:  # video phase
                self._animate_one(shot)
            pending = retry

    def _edit(self, pr: Project) -> None:
        shots = [s for s in pr.shots if s.video]
        clips = [self._abs(s.video) for s in shots]
        durations = [s.duration_s for s in shots]
        if not clips:
            return
        h = stable_hash(*clips, durations, self.p.width, self.p.height, self.p.fps)
        out = self.ctx.store.dir(pr) / "final.mp4"
        if pr.hashes.get("edit") == h and out.exists():
            return
        assemble(clips, out, self._dir("edit"), self.p.width, self.p.height, self.p.fps, durations)
        pr.final_video = self._rel(out)
        pr.hashes["edit"] = h
        log.info("  ✔ %s", out)
