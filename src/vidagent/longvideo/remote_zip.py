"""Read single members out of a remote zip with HTTP range requests.

Video-MME ships its 900 videos as twenty ~5 GB zips. A benchmark subset needs a few
dozen of them, so instead of downloading 100 GB we read each zip's central directory
(a few hundred KB at the end of the file) and then fetch only the byte ranges of the
videos we want. Members are stored uncompressed (mp4 does not deflate), so a member
is a contiguous slice of the remote file.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, enough for zipfile.ZipFile."""

    BLOCK = 1 << 20  # small reads (zip headers) are served from 1 MB cached blocks

    def __init__(self, url: str, client: httpx.Client | None = None, trust_env: bool = True):
        self.client = client or httpx.Client(follow_redirects=True, timeout=120, trust_env=trust_env)
        r = self.client.head(url)
        r.raise_for_status()
        self.url = str(r.url)  # resolve the CDN redirect once
        self.size = int(r.headers["content-length"])
        self.pos = 0
        self.requests = 0
        self._blocks: dict[int, bytes] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        r = self.client.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        r.raise_for_status()
        self.requests += 1
        return r.content

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n >= self.BLOCK:  # bulk member data: fetch directly
            data = self._get(self.pos, self.pos + n)
        else:
            out = bytearray()
            p = self.pos
            while len(out) < n:
                b = p // self.BLOCK
                if b not in self._blocks:
                    if len(self._blocks) > 64:
                        self._blocks.clear()
                    self._blocks[b] = self._get(b * self.BLOCK, min((b + 1) * self.BLOCK, self.size))
                blk = self._blocks[b]
                off = p - b * self.BLOCK
                take = blk[off: off + n - len(out)]
                out += take
                p += len(take)
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def list_members(url: str, trust_env: bool = True) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(HTTPRangeFile(url, trust_env=trust_env)) as z:
        return z.infolist()


def extract_member(url: str, name: str, out: Path, chunk: int = 32 << 20, trust_env: bool = True) -> Path:
    """Stream one member to `out` (atomic rename at the end; skipped if already complete).
    zipfile checks the member's CRC-32 when the stream ends, so a corrupt download raises."""
    out.parent.mkdir(parents=True, exist_ok=True)
    f = HTTPRangeFile(url, trust_env=trust_env)
    with zipfile.ZipFile(f) as z:
        info = z.getinfo(name)
        if out.exists() and out.stat().st_size == info.file_size:
            return out
        tmp = out.with_suffix(out.suffix + ".part")
        with z.open(info) as src, tmp.open("wb") as dst:
            while block := src.read(chunk):
                dst.write(block)
    tmp.replace(out)
    return out
