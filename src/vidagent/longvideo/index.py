"""Per-video index: 1 fps frames, SigLIP image embeddings and shot boundaries.

Built once per video and cached on disk, shared by every question about that video
(Video-MME asks three per video). Shots come from the embedding stream itself:
a cut is where consecutive 1 fps frames are far apart in SigLIP space, relative to the
video's own distribution (median + k * MAD). That needs no extra full-frame-rate decode
(PySceneDetect on a 60-minute 30 fps video decodes ~108k frames) and 1 s resolution is
enough for question answering.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vidagent.core.util import probe_duration

log = logging.getLogger("vidagent")


class SiglipEmbedder:
    """Text and image embeddings in one space (SigLIP 2; any HF CLIP-style model works)."""

    def __init__(self, model_id: str = "google/siglip2-so400m-patch14-384", device: str | None = None,
                 batch: int = 32):
        self.model_id = str(Path(model_id).expanduser()) if model_id.startswith("~") else model_id
        self.device = device
        self.batch = batch
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel, AutoProcessor

            self.device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
            dtype = torch.float16 if self.device != "cpu" else torch.float32
            self._model = AutoModel.from_pretrained(self.model_id, dtype=dtype).to(self.device).eval()
            self._proc = AutoProcessor.from_pretrained(self.model_id)
            self._dtype = dtype
        return self._model

    @staticmethod
    def _unit(x) -> np.ndarray:
        x = getattr(x, "pooler_output", x)  # transformers 5 may return a ModelOutput
        x = x.float().cpu().numpy()
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def images(self, paths: list[Path]) -> np.ndarray:
        import torch
        from PIL import Image

        model = self._load()
        out = []
        for i in range(0, len(paths), self.batch):
            ims = [Image.open(p).convert("RGB") for p in paths[i: i + self.batch]]
            inp = self._proc(images=ims, return_tensors="pt").to(self.device)
            inp["pixel_values"] = inp["pixel_values"].to(self._dtype)
            with torch.no_grad():
                out.append(self._unit(model.get_image_features(**inp)))
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def texts(self, texts: list[str]) -> np.ndarray:
        import torch

        model = self._load()
        inp = self._proc(text=[t.lower() for t in texts], padding="max_length", max_length=64,
                         truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            return self._unit(model.get_text_features(**inp))


def extract_frames(video: Path, out_dir: Path, fps: float = 1.0, max_w: int = 640) -> list[Path]:
    """Decode once with hardware acceleration, keep `fps` frames per second."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = sorted(out_dir.glob("f_*.jpg"))
    if done and (out_dir / ".complete").exists():
        return done
    for p in done:
        p.unlink()
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-i", str(video),
           "-vf", f"fps={fps},scale='min({max_w},iw)':-2", "-q:v", "4", str(out_dir / "f_%06d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:  # retry without hwaccel (some codecs are not supported by VideoToolbox)
        subprocess.run(cmd[:3] + cmd[5:], check=True, capture_output=True, text=True)
    (out_dir / ".complete").touch()
    return sorted(out_dir.glob("f_*.jpg"))


def segment_shots(emb: np.ndarray, k: float = 4.0, min_dist: float = 0.08, min_len: int = 2,
                  max_len: int = 30) -> list[tuple[int, int]]:
    """Shots as [start, end) frame-index ranges from consecutive-embedding distances.

    A boundary needs d_t > max(min_dist, median + k * MAD); shots shorter than `min_len`
    frames are merged into the previous one and shots longer than `max_len` are split so
    static content (lectures, sports wide shots) still gets several retrieval units."""
    n = len(emb)
    if n == 0:
        return []
    d = np.r_[0.0, 1.0 - np.sum(emb[1:] * emb[:-1], axis=1)]
    med = float(np.median(d[1:])) if n > 1 else 0.0
    mad = float(np.median(np.abs(d[1:] - med))) if n > 1 else 0.0
    thr = max(min_dist, med + k * 1.4826 * mad)
    cuts = [0] + [i for i in range(1, n) if d[i] > thr] + [n]
    shots: list[tuple[int, int]] = []
    for s, e in zip(cuts[:-1], cuts[1:]):
        if shots and e - s < min_len:
            shots[-1] = (shots[-1][0], e)
        else:
            shots.append((s, e))
    out = []
    for s, e in shots:
        while e - s > max_len:
            out.append((s, s + max_len))
            s += max_len
        out.append((s, e))
    return out


@dataclass
class VideoIndex:
    video: str
    path: Path
    duration: float
    times: np.ndarray          # seconds, one per indexed frame
    frames: list[Path]
    emb: np.ndarray            # (N, D), unit norm
    shots: list[tuple[int, int]]
    fps: float

    @property
    def shot_of(self) -> np.ndarray:
        lab = np.zeros(len(self.times), int)
        for i, (s, e) in enumerate(self.shots):
            lab[s:e] = i
        return lab

    @classmethod
    def build(cls, video: str, path: Path, cache_dir: Path, embedder: SiglipEmbedder,
              fps: float = 1.0) -> "VideoIndex":
        d = cache_dir / video
        meta_p, emb_p = d / "index.json", d / "emb.npy"
        frames = extract_frames(path, d / "frames", fps=fps)
        if meta_p.exists() and emb_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta.get("model") == embedder.model_id and meta["n"] == len(frames):
                emb = np.load(emb_p)
                return cls(video, path, meta["duration"], np.array(meta["times"]), frames, emb,
                           [tuple(s) for s in meta["shots"]], fps)
        log.info("  indexing %s: %d frames", video, len(frames))
        emb = embedder.images(frames).astype(np.float32)
        shots = segment_shots(emb)
        times = (np.arange(len(frames)) + 0.5) / fps  # ffmpeg fps filter centres the sample
        duration = probe_duration(path)
        np.save(emb_p, emb)
        meta_p.write_text(json.dumps({"model": embedder.model_id, "n": len(frames), "duration": duration,
                                      "times": times.round(3).tolist(), "shots": shots}))
        return cls(video, path, duration, times, frames, emb, shots, fps)
