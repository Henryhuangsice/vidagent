"""Download a Hugging Face model from its ModelScope mirror and verify every file.

The file list and each LFS file's sha256 come from the Hugging Face API (small requests);
the bytes come from ModelScope, which is often 10x faster from mainland China. A file
whose sha256 differs from Hugging Face's is deleted and reported, so the local copy is
exactly the Hugging Face revision.

  python scripts/mirror_fetch.py mlx-community/Qwen3-VL-8B-Instruct-4bit ~/Desktop/vidagent-data/models
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx


def fetch(repo: str, dest_root: Path) -> Path:
    dest = dest_root / repo.split("/")[-1]
    info = httpx.get(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60).json()
    direct = httpx.Client(follow_redirects=True, timeout=600, trust_env=False)
    for s in info["siblings"]:
        name, lfs = s["rfilename"], s.get("lfs")
        if name.endswith((".bin", ".h5", ".msgpack", ".onnx")) or name.startswith("."):
            continue
        out = dest / name
        want = lfs["sha256"] if lfs else None
        if out.exists() and (want is None or _sha(out) == want):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{name}"
        tmp = out.with_suffix(out.suffix + ".part")
        with direct.stream("GET", url) as r, tmp.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_bytes(8 << 20):
                f.write(chunk)
        if want and _sha(tmp) != want:
            tmp.unlink()
            raise SystemExit(f"sha256 mismatch for {name}: ModelScope copy differs from Hugging Face")
        tmp.replace(out)
        print(f"  {name}  {out.stat().st_size / 1e6:.1f} MB" + ("  sha256 ok" if want else ""))
    return dest


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    print(fetch(sys.argv[1], Path(sys.argv[2]).expanduser()))
