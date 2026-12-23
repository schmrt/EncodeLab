"""Choosing and cutting sample clips.

Clips are cut without re-encoding, so they start at a keyframe at or before the
requested time. That is fine: each clip is both HandBrake's input and the
reference's input, so encode and reference always see the same frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .tools import run


@dataclass(frozen=True)
class Clip:
    index: int
    start: float  # seconds into the source (requested; the cut snaps to a keyframe)
    length: float
    path: Path


def pick_starts(
    duration: float,
    count: int,
    clip_seconds: float,
    skip_head: float = 0.04,
    skip_tail: float = 0.08,
) -> list[float]:
    """Evenly spaced clip start times.

    The first `skip_head` and last `skip_tail` fractions of the title are skipped:
    studio logos at the start, end credits at the end. Each clip sits at the centre
    of its own equal slice of what remains.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    if duration <= clip_seconds:
        return [0.0]
    lo = duration * skip_head
    hi = duration * (1.0 - skip_tail) - clip_seconds
    if hi <= lo:  # short source: drop the head/tail margins
        lo, hi = 0.0, duration - clip_seconds
    span = hi - lo
    starts = [lo + span * (i + 0.5) / count for i in range(count)]
    return [round(s, 3) for s in starts]


def cut_clip(source: Path, start: float, length: float, out: Path) -> Path:
    """Copy the main video stream for [start, start+length) into its own MKV."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.mkv")
    run([
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-i", source, "-t", f"{length:.3f}",
        "-map", "0:v:0", "-c", "copy", "-an", "-sn", "-dn",
        "-avoid_negative_ts", "make_zero",
        tmp,
    ])
    tmp.replace(out)
    return out


def cut_samples(
    source: Path, duration: float, out_dir: Path, count: int, clip_seconds: float
) -> list[Clip]:
    clips = []
    for i, start in enumerate(pick_starts(duration, count, clip_seconds)):
        path = out_dir / f"clip{i:02d}_{start:09.3f}.mkv"
        if not path.exists():
            cut_clip(source, start, clip_seconds, path)
        clips.append(Clip(i, start, clip_seconds, path))
    return clips
