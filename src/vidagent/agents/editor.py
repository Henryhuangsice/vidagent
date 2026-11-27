"""Editor: rule-based ffmpeg assembly (no LLM needed)."""

from __future__ import annotations

from pathlib import Path

from vidagent.core.util import has_audio, probe_duration, run


def assemble(clips: list[Path], out: Path, work: Path, width: int, height: int, fps: int,
             durations: list[float] | None = None) -> Path:
    """Normalize every clip (size, fps, stereo 48k audio — silent if missing), trim it to the
    planned shot length (cloud models often only offer 6/8/10s), then concat losslessly."""
    work.mkdir(parents=True, exist_ok=True)
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p")
    normed = []
    for i, clip in enumerate(clips):
        n = work / f"norm_{i:03d}.mp4"
        trim = ["-t", f"{durations[i]:.3f}"] if durations and durations[i] < probe_duration(clip) - 0.05 else []
        if has_audio(clip):
            audio_in, amap = [], "0:a:0"
        else:
            audio_in = ["-f", "lavfi", "-t", f"{probe_duration(clip):.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
            amap = "1:a:0"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), *audio_in, "-map", "0:v:0", "-map", amap,
             "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest", *trim, str(n)])
        normed.append(n)
    listing = work / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in normed))
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
         "-movflags", "+faststart", str(out)])
    return out
