"""Tools the agent (and the baselines) use to look at a long video.

Every tool returns timestamps; `render` turns timestamps into image files with the time
burned into the corner, so a VLM's answer can be tied back to a moment in the video
even if it miscounts image order.
"""

from __future__ import annotations

import math
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from vidagent.longvideo.data import Subtitle, hms
from vidagent.longvideo.index import SiglipEmbedder, VideoIndex


def uniform(ix: VideoIndex, n: int, window: tuple[float, float] | None = None) -> list[float]:
    lo, hi = window or (0.0, ix.duration)
    lo, hi = max(0.0, lo), min(ix.duration, hi)
    step = (hi - lo) / n
    return [round(lo + step * (i + 0.5), 2) for i in range(n)]


def retrieve(ix: VideoIndex, embedder: SiglipEmbedder, queries: list[str], k: int,
             exclude: list[float] = (), window: tuple[float, float] | None = None,
             min_gap: float = 8.0) -> list[dict]:
    """Top-k moments for a set of text queries.

    Frame scores are the max over queries; each shot is represented by its best frame,
    so k results come from k different shots, and results closer than `min_gap` seconds
    to each other or to an already-seen frame are suppressed (temporal NMS). Without
    this, the top-k of a long video is usually k neighbouring frames of one shot."""
    if not queries:
        return []
    q = embedder.texts(queries)
    sims = ix.emb @ q.T                                    # (N, Q)
    score, which = sims.max(1), sims.argmax(1)
    mask = np.ones(len(score), bool)
    if window:
        mask &= (ix.times >= window[0]) & (ix.times <= window[1])
    lab = ix.shot_of
    best: dict[int, int] = {}
    for i in np.flatnonzero(mask):
        s = lab[i]
        if s not in best or score[i] > score[best[s]]:
            best[s] = i
    picked: list[dict] = []
    taken = list(exclude)
    for i in sorted(best.values(), key=lambda i: -score[i]):
        t = float(ix.times[i])
        if any(abs(t - u) < min_gap for u in taken):
            continue
        picked.append({"t": round(t, 2), "score": round(float(score[i]), 4), "query": queries[which[i]]})
        taken.append(t)
        if len(picked) == k:
            break
    return sorted(picked, key=lambda r: r["t"])


def nearest_frame(ix: VideoIndex, t: float) -> Path:
    return ix.frames[int(np.clip(np.searchsorted(ix.times, t), 0, len(ix.frames) - 1))]


def render(ix: VideoIndex, times: list[float], out_dir: Path, hires: bool = False,
           max_side: int = 640) -> list[Path]:
    """Frames for `times` with a timestamp overlay. hires re-decodes at source resolution
    (capped at 1280) for text-heavy questions; otherwise the indexed 1 fps frame is used."""
    from PIL import Image, ImageDraw, ImageFont

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for t in times:
        p = out_dir / f"{'hi' if hires else 'lo'}_{t:09.2f}.jpg"
        if not p.exists():
            if hires:
                src = p.with_suffix(".src.jpg")
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(ix.path),
                                "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2", "-q:v", "3", str(src)],
                               check=True, capture_output=True)
                im = Image.open(src).convert("RGB")
                src.unlink()
            else:
                im = Image.open(nearest_frame(ix, t)).convert("RGB")
                im.thumbnail((max_side, max_side))
            draw = ImageDraw.Draw(im)
            size = max(14, im.width // 28)
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", size)
            except OSError:
                font = ImageFont.load_default()
            label = hms(t)
            box = draw.textbbox((0, 0), label, font=font)
            draw.rectangle((4, 4, box[2] + 12, box[3] + 10), fill=(0, 0, 0))
            draw.text((8, 6), label, fill=(255, 230, 0), font=font)
            im.save(p, quality=90)
        paths.append(p)
    return paths


# ------------------------------------------------------------------ subtitles

_WORD = re.compile(r"[a-z0-9']+")
_STOP = set("the a an of to and in on is are was were be it that this what which who how why when "
            "for with as by at from or do does did video".split())


def _tok(s: str) -> list[str]:
    return [w for w in _WORD.findall(s.lower()) if w not in _STOP]


def subtitle_search(subs: list[Subtitle], query: str, k: int = 5, k1: float = 1.2, b: float = 0.75,
                    span: float = 20.0) -> list[dict]:
    """BM25 over subtitle windows of `span` seconds (single lines are too short to match)."""
    if not subs:
        return []
    wins: list[tuple[float, float, str]] = []
    t0, end = subs[0].start, subs[-1].end
    while t0 < end:
        text = " ".join(s.text for s in subs if s.start < t0 + span and s.end > t0)
        if text:
            wins.append((t0, t0 + span, text))
        t0 += span / 2
    docs = [_tok(w[2]) for w in wins]
    avg = sum(map(len, docs)) / max(1, len(docs))
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    qs = _tok(query)
    scores = []
    for d in docs:
        tf = Counter(d)
        s = sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * (k1 + 1)
                / (tf[w] + k1 * (1 - b + b * len(d) / avg)) for w in qs if w in tf)
        scores.append(s)
    order = sorted(range(n), key=lambda i: -scores[i])[:k]
    return [{"start": round(wins[i][0], 1), "end": round(wins[i][1], 1), "text": wins[i][2],
             "score": round(scores[i], 3)} for i in sorted(order) if scores[i] > 0]
