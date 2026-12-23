"""Scoring an encode against its reference.

One ffmpeg/libvmaf pass measures, per frame:
  vmaf      the main VMAF model (4K model for UHD, default model otherwise)
  vmaf_neg  the NEG model, which gives no credit for sharpening
  cambi     banding in the encode; cambi_source is banding already in the reference
  psnr_y/cb/cr  PSNR per channel; cb/cr cover color, which VMAF ignores

SSIMULACRA2 (a perceptual metric that also sees color) runs on every Nth frame.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .probe import VideoInfo, count_frames, probe
from .tools import ToolError, run

PER_FRAME_METRICS = ("vmaf", "vmaf_neg", "cambi", "cambi_source", "psnr_y", "psnr_cb", "psnr_cr")


class AlignmentError(ToolError):
    """Reference and encode don't line up frame for frame, so no score would mean anything."""


@dataclass
class Stats:
    mean: float
    harmonic_mean: float | None
    min: float
    p1: float  # 1% low: 99% of frames score at least this
    p5: float
    max: float
    n: int

    @classmethod
    def of(cls, values: list[float]) -> "Stats":
        if not values:
            raise ValueError("no values")
        v = sorted(values)
        n = len(v)

        def low(pct: float) -> float:  # nearest-rank percentile from the bottom
            return v[max(0, math.ceil(pct / 100 * n) - 1)]

        hm = None
        if all(x > 0 for x in v):
            hm = n / sum(1.0 / x for x in v)
        return cls(
            mean=sum(v) / n, harmonic_mean=hm, min=v[0], p1=low(1), p5=low(5), max=v[-1], n=n,
        )


@dataclass
class ScoreResult:
    frames: int
    width: int
    height: int
    vmaf_model: str
    metrics: dict[str, Stats]
    per_frame: dict[str, list[float]] = field(repr=False)
    ssimulacra2: Stats | None = None
    ssimulacra2_values: list[float] = field(default_factory=list, repr=False)

    def summary(self) -> dict:
        d = {k: asdict(v) for k, v in self.metrics.items()}
        if self.ssimulacra2:
            d["ssimulacra2"] = asdict(self.ssimulacra2)
        return d

    def to_cache(self, ssimulacra2_stride: int) -> dict:
        return {
            "frames": self.frames, "width": self.width, "height": self.height,
            "vmaf_model": self.vmaf_model, "per_frame": self.per_frame,
            "ssimulacra2_values": self.ssimulacra2_values, "ssimulacra2_stride": ssimulacra2_stride,
        }

    @classmethod
    def from_cache(cls, d: dict) -> "ScoreResult":
        per_frame = d["per_frame"]
        ss2 = d.get("ssimulacra2_values") or []
        return cls(
            frames=d["frames"], width=d["width"], height=d["height"], vmaf_model=d["vmaf_model"],
            metrics={m: Stats.of(v) for m, v in per_frame.items()}, per_frame=per_frame,
            ssimulacra2=Stats.of(ss2) if ss2 else None, ssimulacra2_values=ss2,
        )


def vmaf_model_for(width: int, height: int) -> str:
    return "vmaf_4k_v0.6.1" if (width > 1920 or height > 1088) else "vmaf_v0.6.1"


_FALLBACK_TAGS = {  # used when a stream leaves its color tags unset
    "sd": ("smpte170m", "smpte170m", "smpte170m"),
    "hd": ("bt709", "bt709", "bt709"),
    "uhd": ("bt2020nc", "bt2020", "bt709"),
}


def color_tags(video: VideoInfo) -> str:
    """A setparams filter that stamps the reference's color tags on a stream.

    Both inputs get the same tags before comparison. Recent ffmpeg negotiates color
    space between filters and silently converts when two inputs' tags differ, which
    corrupts every metric (seen in testing: 22 dB PSNR for a lossless copy).
    The tags only label the pixels; they also tell SSIMULACRA2's RGB conversion
    which matrix to use.
    """
    space, prim, trc = _FALLBACK_TAGS[video.resolution_class]

    def ok(v: str | None) -> bool:
        return bool(v) and v not in ("unknown", "reserved", "unspecified")

    space = video.color_space if ok(video.color_space) else space
    prim = video.color_primaries if ok(video.color_primaries) else prim
    trc = video.color_transfer if ok(video.color_transfer) else trc
    rng = "pc" if video.color_range == "pc" else "tv"
    return f"setparams=range={rng}:color_primaries={prim}:color_trc={trc}:colorspace={space}"


def libvmaf_filter(model: str, log_name: str, threads: int, tags: str) -> str:
    """The libvmaf filtergraph. Option values with ':' or '|' are quoted for
    ffmpeg's filter parser; `log_name` must be a plain file name (no ':' or quotes)."""
    if re.search(r"[:'\\\[\],;]", log_name):
        raise ValueError(f"log file name needs no escaping: {log_name!r}")
    models = f"version={model}|version=vmaf_v0.6.1neg\\:name=vmaf_neg"
    features = "name=cambi\\:full_ref=true|name=psnr"
    # Frames are paired by position, not timestamp: both inputs get identical, evenly
    # spaced timestamps. check_alignment has already proved the frame counts match.
    # Pairing by timestamp breaks when one encoder rounds a single timestamp
    # differently (seen with VA-API: one frame 1 ms off made libvmaf duplicate a frame).
    retime = "settb=1/24000,setpts=N*1001"
    return (
        f"[0:v]{retime},{tags},format=yuv420p10le[dist];"
        f"[1:v]{retime},{tags},format=yuv420p10le[ref];"
        f"[dist][ref]libvmaf=model='{models}':feature='{features}'"
        f":log_fmt=json:log_path={log_name}:n_threads={threads}"
    )


def parse_vmaf_log(data: dict) -> dict[str, list[float]]:
    frames = data.get("frames") or []
    per_frame: dict[str, list[float]] = {m: [] for m in PER_FRAME_METRICS}
    for fr in frames:
        metrics = fr.get("metrics") or {}
        for m in PER_FRAME_METRICS:
            if m in metrics:
                per_frame[m].append(float(metrics[m]))
    return {m: v for m, v in per_frame.items() if v}


def check_alignment(reference: Path, distorted: Path) -> tuple[int, VideoInfo]:
    """Same resolution and same frame count, or AlignmentError.
    Returns the frame count and the reference's video info."""
    ref_info, dist_info = probe(reference).video, probe(distorted).video
    if (ref_info.width, ref_info.height) != (dist_info.width, dist_info.height):
        raise AlignmentError(
            f"resolution differs: reference {ref_info.width}x{ref_info.height}, "
            f"encode {dist_info.width}x{dist_info.height}"
        )
    n_ref, n_dist = count_frames(reference), count_frames(distorted)
    if n_ref != n_dist:
        raise AlignmentError(f"frame count differs: reference {n_ref}, encode {n_dist}")
    return n_ref, ref_info


def _ssimulacra2(
    reference: Path, distorted: Path, stride: int, workdir: Path, tags: str
) -> list[float]:
    """SSIMULACRA2 on every `stride`-th frame, via 16-bit RGB PNGs."""
    scores: list[float] = []
    with tempfile.TemporaryDirectory(dir=workdir, prefix="ssimu2-") as tmp:
        tmpdir = Path(tmp)
        for name, src in (("ref", reference), ("dist", distorted)):
            (tmpdir / name).mkdir()
            run([
                "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", src,
                "-vf", f"{tags},select=not(mod(n\\,{stride})),scale=out_range=full,format=rgb48be",
                "-fps_mode", "passthrough", tmpdir / name / "%06d.png",
            ])
        for ref_png in sorted((tmpdir / "ref").glob("*.png")):
            dist_png = tmpdir / "dist" / ref_png.name
            if not dist_png.exists():
                raise AlignmentError(f"ssimulacra2: no encoded frame for {ref_png.name}")
            r = run(["ssimulacra2", ref_png, dist_png])
            m = re.search(r"-?\d+(?:\.\d+)?", r.stdout)
            if not m:
                raise ToolError(f"ssimulacra2 printed no score: {r.stdout!r}")
            scores.append(float(m.group(0)))
    return scores


def score(
    reference: Path,
    distorted: Path,
    log_dir: Path,
    *,
    threads: int | None = None,
    ssimulacra2_stride: int = 24,
) -> ScoreResult:
    """Score `distorted` against `reference`. The libvmaf JSON log is kept in `log_dir`."""
    frames, ref_info = check_alignment(reference, distorted)
    width, height = ref_info.width, ref_info.height
    model = vmaf_model_for(width, height)
    tags = color_tags(ref_info)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_name = "vmaf.json"
    run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-i", distorted.resolve(), "-i", reference.resolve(),
            "-lavfi", libvmaf_filter(model, log_name, threads or os.cpu_count() or 4, tags),
            "-f", "null", "-",
        ],
        cwd=log_dir,
    )
    per_frame = parse_vmaf_log(json.loads((log_dir / log_name).read_text()))
    if len(per_frame.get("vmaf", [])) != frames:
        raise AlignmentError(
            f"libvmaf scored {len(per_frame.get('vmaf', []))} frames, expected {frames}"
        )
    metrics = {m: Stats.of(v) for m, v in per_frame.items()}

    ssim2_values: list[float] = []
    if ssimulacra2_stride > 0 and shutil.which("ssimulacra2"):
        ssim2_values = _ssimulacra2(reference, distorted, ssimulacra2_stride, log_dir, tags)
    return ScoreResult(
        frames=frames, width=width, height=height, vmaf_model=model, metrics=metrics,
        per_frame=per_frame,
        ssimulacra2=Stats.of(ssim2_values) if ssim2_values else None,
        ssimulacra2_values=ssim2_values,
    )


def combine(results: list[ScoreResult]) -> dict:
    """Pool per-frame scores across clips (longer clips weigh more) into one summary."""
    pooled: dict[str, list[float]] = {}
    ssim2: list[float] = []
    for r in results:
        for m, v in r.per_frame.items():
            pooled.setdefault(m, []).extend(v)
        ssim2.extend(r.ssimulacra2_values)
    out = {m: asdict(Stats.of(v)) for m, v in pooled.items()}
    if ssim2:
        out["ssimulacra2"] = asdict(Stats.of(ssim2))
    return out


def cached_score(
    reference: Path,
    distorted: Path,
    log_dir: Path,
    *,
    threads: int | None = None,
    ssimulacra2_stride: int = 24,
) -> ScoreResult:
    """`score`, reusing `log_dir/result.json` when it is newer than both inputs and was
    made with the same SSIMULACRA2 stride."""
    cache = log_dir / "result.json"
    if cache.exists():
        newest_input = max(reference.stat().st_mtime, distorted.stat().st_mtime)
        if cache.stat().st_mtime >= newest_input:
            data = json.loads(cache.read_text())
            if data.get("ssimulacra2_stride") == ssimulacra2_stride:
                return ScoreResult.from_cache(data)
    result = score(reference, distorted, log_dir, threads=threads, ssimulacra2_stride=ssimulacra2_stride)
    cache.write_text(json.dumps(result.to_cache(ssimulacra2_stride)))
    return result
