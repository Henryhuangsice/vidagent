"""Video-MME: questions, a stratified long-video subset, video fetch and subtitles.

Video-MME (Fu et al., CVPR 2025) has 900 videos x 3 four-way multiple-choice questions,
split by duration (short <2 min, medium 4-15 min, long 30-60 min) and labelled with 12
task types. Its annotations and videos are public on the Hugging Face hub; videos come in
twenty ~5 GB zips, so we fetch single members with range requests (see remote_zip).
"""

from __future__ import annotations

import io
import json
import random
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HF = "https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main"
# Byte-identical copy (same LFS sha256) on ModelScope; much faster from mainland China, and
# reached directly (trust_env=False) rather than through a local HTTP proxy.
MIRRORS = {"hf": (HF, True),
           "modelscope": ("https://www.modelscope.cn/datasets/lmms-lab/Video-MME/resolve/master", False)}


@dataclass
class Question:
    qid: str
    video: str            # YouTube id, also the file stem
    duration: str         # short | medium | long
    domain: str
    task_type: str
    question: str
    options: list[str]    # ["A. ...", "B. ...", ...]
    answer: str           # "A".."D"

    def prompt_block(self) -> str:
        return self.question + "\n" + "\n".join(self.options)


@dataclass
class Subtitle:
    start: float
    end: float
    text: str


@dataclass
class VideoMME:
    root: Path
    questions: list[Question] = field(default_factory=list)
    mirror: str = "hf"

    @classmethod
    def load(cls, root: str | Path, mirror: str = "hf") -> "VideoMME":
        import pandas as pd

        root = Path(root)
        df = pd.read_parquet(root / "test.parquet")
        qs = [Question(qid=r.question_id, video=r.videoID, duration=r.duration, domain=r.domain,
                       task_type=r.task_type, question=r.question, options=list(r.options), answer=r.answer)
              for r in df.itertuples()]
        return cls(root=root, questions=qs, mirror=mirror)

    def by_video(self) -> dict[str, list[Question]]:
        out: dict[str, list[Question]] = defaultdict(list)
        for q in self.questions:
            out[q.video].append(q)
        return out

    def subset(self, duration: str = "long", n_videos: int = 30, seed: int = 0) -> list[Question]:
        """Videos sampled per domain in proportion to the split (largest remainder), all
        three questions of each picked video kept. Sampling whole videos keeps per-video
        indexing cost amortised. Each domain is shuffled with its own seeded RNG and the
        subset takes a prefix, so a smaller subset is contained in a larger one (n=20 is
        a prefix of n=30) and a run can be extended without re-scoring."""
        vids: dict[str, list[str]] = defaultdict(list)
        for v, qs in sorted(self.by_video().items()):
            if qs[0].duration == duration:
                vids[qs[0].domain].append(v)
        total = sum(map(len, vids.values()))
        quota = {d: n_videos * len(v) / total for d, v in vids.items()}
        take = {d: int(q) for d, q in quota.items()}
        for d in sorted(quota, key=lambda d: (take[d] - quota[d], d))[: n_videos - sum(take.values())]:
            take[d] += 1
        picked = []
        for d in sorted(vids):
            order = list(vids[d])
            random.Random(f"{seed}:{d}").shuffle(order)
            picked += order[: take[d]]
        bv = self.by_video()
        return [q for v in picked for q in bv[v]]

    # ---------------------------------------------------------------- videos

    def video_path(self, video: str) -> Path:
        return self.root / "videos" / f"{video}.mp4"

    def fetch(self, video: str) -> Path:
        from vidagent.longvideo.remote_zip import extract_member

        out = self.video_path(video)
        if out.exists():
            return out
        entry = json.loads(self.video_index_path().read_text())[video]
        base, trust_env = MIRRORS[self.mirror]
        return extract_member(f"{base}/videos_chunked_{entry['chunk']:02d}.zip", entry["member"], out,
                              trust_env=trust_env)

    def video_index_path(self) -> Path:
        """video id -> (zip chunk, member name, size); built once by build_video_index."""
        return self.root / "video_index.json"

    def build_video_index(self) -> None:
        from vidagent.longvideo.remote_zip import list_members

        base, trust_env = MIRRORS[self.mirror]
        index = {}
        for i in range(1, 21):
            for m in list_members(f"{base}/videos_chunked_{i:02d}.zip", trust_env=trust_env):
                if m.filename.endswith(".mp4"):
                    index[Path(m.filename).stem] = {"chunk": i, "member": m.filename, "size": m.file_size}
        self.video_index_path().write_text(json.dumps(index, indent=0))

    # ------------------------------------------------------------- subtitles

    def subtitles(self, video: str) -> list[Subtitle]:
        z = self.root / "subtitle.zip"
        if not z.exists():
            return []
        with zipfile.ZipFile(z) as zf:
            try:
                raw = zf.read(f"subtitle/{video}.srt")
            except KeyError:
                return []
        return parse_srt(raw.decode("utf-8", "replace"))


_TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def parse_srt(text: str) -> list[Subtitle]:
    subs: list[Subtitle] = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [l for l in block.strip().split("\n") if l.strip()]
        for i, line in enumerate(lines):
            m = _TS.search(line)
            if m:
                g = list(map(int, m.groups()))
                start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
                end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
                body = re.sub(r"<[^>]+>", "", " ".join(lines[i + 1:])).strip()
                if body:
                    subs.append(Subtitle(start, end, body))
                break
    return subs


def hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"
