"""Trials: encode a source's sample clips at one setting and score them.

`prepare` probes the source, cuts the clips and builds their lossless references.
`measure` encodes every clip with one setting and scores it. Both cache everything,
so the lab can sweep many settings over the same clips cheaply.

Work directory layout:

  <work>/<source-id>/
    probe.json  scan.json
    clips/clipNN_<start>.mkv
    refs/<picture-key>/clipNN.mkv              lossless HandBrake reference
    encodes/<picture-key>/<label>/clipNN.mkv   the encode under test (+ .log, .time.json)
    scores/<picture-key>/<label>/clipNN/       libvmaf log and cached result.json
    trials/<timestamp>_<label>.json            trial reports
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from . import __version__
from .handbrake import PictureSettings, reference
from .probe import HandBrakeScan, MediaInfo, handbrake_scan, probe, video_bitstream_hash
from .samples import Clip, cut_samples
from .score import ScoreResult, cached_score, combine, score
from .tools import versions


class Encodable(Protocol):
    """An encoder setting at one quality: HandBrake's EncoderSettings or VaapiSettings."""

    quality: float

    def label(self) -> str: ...
    def encode_clip(self, clip: Path, ref: Path, out: Path, picture: PictureSettings) -> None: ...


@dataclass
class TrialOptions:
    clips: int = 10
    clip_seconds: float = 8.0
    autocrop: bool = True
    repeat: int = 1  # >1 re-encodes and re-scores to check that results reproduce
    fresh: bool = False  # ignore cached encodes (references and clips are still reused)
    ssimulacra2_stride: int = 24
    threads: int | None = None


@dataclass
class Prepared:
    source: Path
    root: Path
    info: MediaInfo
    picture: PictureSettings  # with the detected crop filled in
    picture_key: str
    clips: list[tuple[Clip, Path]]  # (clip, its lossless reference)


@dataclass
class ClipResult:
    index: int
    start: float
    seconds: float
    frames: int
    encode_bytes: int
    encode_seconds: float | None
    scores: dict
    repeats: list[dict] = field(default_factory=list)


@dataclass
class Measurement:
    label: str
    clips: list[ClipResult]
    scores: list[ScoreResult] = field(repr=False)
    combined: dict
    kbps: float
    fps: float | None


def source_id(path: Path) -> str:
    st = path.stat()
    digest = hashlib.sha256(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:8]
    return f"{path.stem[:60]}-{digest}"


def picture_key(p: PictureSettings) -> str:
    return hashlib.sha256(json.dumps(asdict(p), sort_keys=True).encode()).hexdigest()[:10]


def _scan(source: Path, root: Path) -> HandBrakeScan:
    scan_file = root / "scan.json"
    if scan_file.exists():
        title = json.loads(scan_file.read_text())
        crop = title.get("Crop")
        return HandBrakeScan(tuple(crop) if crop else None, title.get("InterlaceDetected"), title)
    scan = handbrake_scan(source)
    scan_file.write_text(json.dumps(scan.title, indent=2))
    return scan


def prepare(
    source: Path, work: Path, picture: PictureSettings, opts: TrialOptions, progress=print
) -> Prepared:
    root = work / source_id(source)
    root.mkdir(parents=True, exist_ok=True)
    info = probe(source)
    (root / "probe.json").write_text(json.dumps(info.to_dict(), indent=2))
    if opts.autocrop and picture.crop is None:
        scan = _scan(source, root)
        if scan.crop and any(scan.crop):
            picture = replace(picture, crop=scan.crop)
    pkey = picture_key(picture)
    progress(
        f"{source.name}: {info.video.width}x{info.video.height} {info.video.codec} "
        f"{info.video.hdr_format}, {info.duration / 60:.1f} min; crop {picture.crop}"
    )
    clips = cut_samples(source, info.duration, root / "clips", opts.clips, opts.clip_seconds)
    pairs = []
    for clip in clips:
        ref = root / "refs" / pkey / f"clip{clip.index:02d}.mkv"
        if not ref.exists():
            progress(f"  clip {clip.index:02d}: lossless reference")
            reference(clip.path, ref, picture)
        pairs.append((clip, ref))
    return Prepared(source, root, info, picture, pkey, pairs)


def _encode_timed(enc: Encodable, clip: Clip, ref: Path, out: Path, picture: PictureSettings) -> float:
    t0 = time.time()
    enc.encode_clip(clip.path, ref, out, picture)
    took = time.time() - t0
    out.with_suffix(".time.json").write_text(json.dumps({"seconds": took}))
    return took


def measure(prep: Prepared, enc: Encodable, opts: TrialOptions, progress=print) -> Measurement:
    """Encode every clip with `enc` (cached) and score it against its reference (cached)."""
    label = enc.label()
    results: list[ClipResult] = []
    scores: list[ScoreResult] = []
    fps = prep.info.video.fps
    for clip, ref in prep.clips:
        name = f"clip{clip.index:02d}"
        out = prep.root / "encodes" / prep.picture_key / label / f"{name}.mkv"
        timing = out.with_suffix(".time.json")
        if opts.fresh or not out.exists():
            progress(f"  {label} {name}: encoding")
            took = _encode_timed(enc, clip, ref, out, prep.picture)
        else:
            took = json.loads(timing.read_text())["seconds"] if timing.exists() else None
        s = cached_score(
            ref, out, prep.root / "scores" / prep.picture_key / label / name,
            threads=opts.threads, ssimulacra2_stride=opts.ssimulacra2_stride,
        )
        scores.append(s)
        results.append(ClipResult(
            index=clip.index, start=clip.start,
            seconds=round(s.frames / fps if fps else clip.length, 3), frames=s.frames,
            encode_bytes=out.stat().st_size, encode_seconds=took, scores=s.summary(),
        ))
    total_seconds = sum(r.seconds for r in results)
    kbps = sum(r.encode_bytes for r in results) * 8 / total_seconds / 1000 if total_seconds else 0.0
    timed = [(r.encode_seconds, r.frames) for r in results if r.encode_seconds]
    enc_fps = sum(f for _, f in timed) / sum(t for t, _ in timed) if timed else None
    return Measurement(label, results, scores, combine(scores), kbps, enc_fps)


def run_trial(
    source: Path,
    work: Path,
    enc: Encodable,
    picture: PictureSettings,
    opts: TrialOptions,
    progress=print,
) -> dict:
    started = time.time()
    prep = prepare(source, work, picture, opts, progress)
    m = measure(prep, enc, opts, progress)
    label = m.label

    if opts.repeat > 1:
        for rep in range(1, opts.repeat):
            for (clip, ref), cr, first in zip(prep.clips, m.clips, m.scores):
                name = f"clip{clip.index:02d}"
                base = prep.root / "encodes" / prep.picture_key / label
                rep_out = base / f"repeat{rep}" / f"{name}.mkv"
                rep_out.unlink(missing_ok=True)
                enc.encode_clip(clip.path, ref, rep_out, prep.picture)
                rs = score(
                    ref, rep_out,
                    prep.root / "scores" / prep.picture_key / label / f"repeat{rep}" / name,
                    threads=opts.threads, ssimulacra2_stride=opts.ssimulacra2_stride,
                )
                cr.repeats.append({
                    "identical_bitstream":
                        video_bitstream_hash(rep_out) == video_bitstream_hash(base / f"{name}.mkv"),
                    "vmaf_mean_delta": abs(rs.metrics["vmaf"].mean - first.metrics["vmaf"].mean),
                })
            shutil.rmtree(prep.root / "encodes" / prep.picture_key / label / f"repeat{rep}",
                          ignore_errors=True)

    info = prep.info
    report = {
        "encodelab": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tools": versions(),
        "source": {
            "path": str(source), "id": prep.root.name, "duration": info.duration,
            "bit_rate_kbps": (info.bit_rate or 0) / 1000, "video": info.to_dict()["video"],
        },
        "picture": asdict(prep.picture),
        "encoder": {"type": type(enc).__name__, **asdict(enc)},  # type: ignore[call-overload]
        "options": asdict(opts),
        "clips": [asdict(r) for r in m.clips],
        "combined": m.combined,
        "size": {
            "encode_kbps": round(m.kbps, 1),
            "projected_title_gb": round(m.kbps * 1000 / 8 * info.duration / 1e9, 2),
            "source_gb": round(info.size / 1e9, 2),
        },
        "encode_fps": round(m.fps, 2) if m.fps else None,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    if opts.repeat > 1:
        reps = [rep for r in m.clips for rep in r.repeats]
        report["reproducible"] = {
            "identical_bitstreams": all(r["identical_bitstream"] for r in reps),
            "max_vmaf_mean_delta": max((r["vmaf_mean_delta"] for r in reps), default=0.0),
        }

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = prep.root / "trials" / f"{stamp}_{label}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    report["report_path"] = str(report_path)
    return report
