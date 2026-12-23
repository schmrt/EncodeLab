"""One trial: encode a source's sample clips at one setting and score them.

Work directory layout (everything is cached and reused by later trials):

  <work>/<source-id>/
    probe.json  scan.json
    clips/clipNN_<start>.mkv
    refs/<picture-key>/clipNN.mkv            lossless HandBrake reference
    encodes/<picture-key>/<label>/clipNN.mkv the encode under test
    scores/<picture-key>/<label>/clipNN/     libvmaf JSON log
    trials/<timestamp>_<label>.json          the trial report
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .handbrake import EncoderSettings, PictureSettings, encode, reference
from .probe import HandBrakeScan, MediaInfo, handbrake_scan, probe, video_bitstream_hash
from .samples import cut_samples
from .score import ScoreResult, combine, score
from .tools import versions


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
class ClipResult:
    index: int
    start: float
    seconds: float
    frames: int
    encode_bytes: int
    encode_seconds: float | None  # wall time, None when the encode came from cache
    scores: dict
    repeats: list[dict] = field(default_factory=list)


def source_id(path: Path) -> str:
    st = path.stat()
    digest = hashlib.sha256(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:8]
    return f"{path.stem[:60]}-{digest}"


def picture_key(p: PictureSettings) -> str:
    return hashlib.sha256(json.dumps(asdict(p), sort_keys=True).encode()).hexdigest()[:10]


def prepare(source: Path, work: Path, autocrop: bool) -> tuple[Path, MediaInfo, HandBrakeScan | None]:
    root = work / source_id(source)
    root.mkdir(parents=True, exist_ok=True)
    info = probe(source)
    (root / "probe.json").write_text(json.dumps(info.to_dict(), indent=2))
    scan = None
    if autocrop:
        scan_file = root / "scan.json"
        if scan_file.exists():
            title = json.loads(scan_file.read_text())
            crop = title.get("Crop")
            scan = HandBrakeScan(tuple(crop) if crop else None, title.get("InterlaceDetected"), title)
        else:
            scan = handbrake_scan(source)
            scan_file.write_text(json.dumps(scan.title, indent=2))
    return root, info, scan


def run_trial(
    source: Path,
    work: Path,
    enc: EncoderSettings,
    picture: PictureSettings,
    opts: TrialOptions,
    progress=print,
) -> dict:
    started = time.time()
    root, info, scan = prepare(source, work, opts.autocrop and picture.crop is None)
    if scan and scan.crop and picture.crop is None:
        picture = PictureSettings(
            crop=scan.crop, filters=picture.filters, frame_rate=picture.frame_rate,
            constant_frame_rate=picture.constant_frame_rate,
        )
    pkey, label = picture_key(picture), enc.label()
    progress(
        f"{info.video.width}x{info.video.height} {info.video.codec} {info.video.hdr_format}, "
        f"{info.duration / 60:.1f} min; crop {picture.crop}; {enc.label()}"
    )

    clips = cut_samples(source, info.duration, root / "clips", opts.clips, opts.clip_seconds)
    results: list[ClipResult] = []
    score_objs: list[ScoreResult] = []

    for clip in clips:
        name = f"clip{clip.index:02d}.mkv"
        ref = root / "refs" / pkey / name
        if not ref.exists():
            progress(f"  clip {clip.index:02d}: lossless reference")
            reference(clip.path, ref, picture)

        out = root / "encodes" / pkey / label / name
        took = None
        if opts.fresh or not out.exists():
            progress(f"  clip {clip.index:02d}: encoding")
            t0 = time.time()
            encode(clip.path, out, picture, enc)
            took = time.time() - t0

        progress(f"  clip {clip.index:02d}: scoring")
        s = score(
            ref, out, root / "scores" / pkey / label / f"clip{clip.index:02d}",
            threads=opts.threads, ssimulacra2_stride=opts.ssimulacra2_stride,
        )
        score_objs.append(s)
        clip_seconds = s.frames / info.video.fps if info.video.fps else clip.length
        cr = ClipResult(
            index=clip.index, start=clip.start, seconds=round(clip_seconds, 3), frames=s.frames,
            encode_bytes=out.stat().st_size, encode_seconds=took, scores=s.summary(),
        )

        for rep in range(1, opts.repeat):
            rep_out = root / "encodes" / pkey / label / f"repeat{rep}" / name
            rep_out.unlink(missing_ok=True)
            encode(clip.path, rep_out, picture, enc)
            rs = score(
                ref, rep_out, root / "scores" / pkey / label / f"repeat{rep}" / f"clip{clip.index:02d}",
                threads=opts.threads, ssimulacra2_stride=opts.ssimulacra2_stride,
            )
            cr.repeats.append({
                "identical_bitstream": video_bitstream_hash(rep_out) == video_bitstream_hash(out),
                "vmaf_mean_delta": abs(rs.metrics["vmaf"].mean - s.metrics["vmaf"].mean),
            })
        results.append(cr)

    total_bytes = sum(r.encode_bytes for r in results)
    total_seconds = sum(r.seconds for r in results)
    kbps = total_bytes * 8 / total_seconds / 1000 if total_seconds else 0.0
    encoded_times = [(r.encode_seconds, r.frames) for r in results if r.encode_seconds]
    fps = (
        sum(f for _, f in encoded_times) / sum(t for t, _ in encoded_times) if encoded_times else None
    )
    report = {
        "encodelab": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tools": versions(),
        "source": {
            "path": str(source),
            "id": root.name,
            "duration": info.duration,
            "bit_rate_kbps": (info.bit_rate or 0) / 1000,
            "video": info.to_dict()["video"],
        },
        "picture": asdict(picture),
        "encoder": asdict(enc),
        "options": asdict(opts),
        "clips": [asdict(r) for r in results],
        "combined": combine(score_objs),
        "size": {
            "encode_kbps": round(kbps, 1),
            "projected_title_gb": round(kbps * 1000 / 8 * info.duration / 1e9, 2),
            "source_gb": round(info.size / 1e9, 2),
        },
        "encode_fps": round(fps, 2) if fps else None,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    if opts.repeat > 1:
        reps = [rep for r in results for rep in r.repeats]
        report["reproducible"] = {
            "identical_bitstreams": all(r["identical_bitstream"] for r in reps),
            "max_vmaf_mean_delta": max((r["vmaf_mean_delta"] for r in reps), default=0.0),
        }
        for rep in range(1, opts.repeat):  # repeat encodes are scratch: keep only their scores
            shutil.rmtree(root / "encodes" / pkey / label / f"repeat{rep}", ignore_errors=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = root / "trials" / f"{stamp}_{label}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    report["report_path"] = str(report_path)
    return report
