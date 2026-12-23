"""Reading what a source file contains: ffprobe for streams and HDR metadata,
HandBrake's own scan for crop detection."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

from .tools import ToolError, run


@dataclass
class VideoInfo:
    index: int
    codec: str
    profile: str | None
    width: int
    height: int
    pix_fmt: str | None
    bit_depth: int
    frame_rate: str  # r_frame_rate as a fraction string, e.g. "24000/1001"
    avg_frame_rate: str
    field_order: str  # progressive, tt, bb, tb, bt or unknown
    sample_aspect_ratio: str | None
    display_aspect_ratio: str | None
    color_range: str | None
    color_primaries: str | None
    color_transfer: str | None
    color_space: str | None
    hdr_format: str  # sdr, hdr10, hlg, or dolby_vision
    hdr10plus: bool
    dv_profile: int | None
    dv_bl_compat_id: int | None
    mastering_display: dict | None
    content_light: dict | None
    frame_count: int | None

    @property
    def fps(self) -> float:
        return float(Fraction(self.frame_rate)) if self.frame_rate not in ("0/0", "") else 0.0

    @property
    def resolution_class(self) -> str:
        if self.width > 1920 or self.height > 1088:
            return "uhd"
        if self.height > 576:
            return "hd"
        return "sd"


@dataclass
class AudioInfo:
    index: int
    codec: str
    profile: str | None
    channels: int | None
    channel_layout: str | None
    language: str | None
    title: str | None
    default: bool
    bit_rate: int | None


@dataclass
class SubtitleInfo:
    index: int
    codec: str
    language: str | None
    title: str | None
    default: bool
    forced: bool


@dataclass
class MediaInfo:
    path: str
    container: str
    duration: float
    size: int
    bit_rate: int | None
    video: VideoInfo
    audio: list[AudioInfo] = field(default_factory=list)
    subtitles: list[SubtitleInfo] = field(default_factory=list)
    chapters: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["video"]["resolution_class"] = self.video.resolution_class
        return d


def ffprobe_json(path: Path, *extra: str) -> dict:
    r = run(["ffprobe", "-v", "error", "-print_format", "json", *extra, path])
    return json.loads(r.stdout or "{}")


def _int(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _bit_depth(stream: dict) -> int:
    raw = _int(stream.get("bits_per_raw_sample"))
    if raw:
        return raw
    pix = stream.get("pix_fmt") or ""
    for depth in (16, 12, 10):
        if f"p{depth}" in pix:
            return depth
    return 8


def _side_data(items: list[dict] | None, kind: str) -> dict | None:
    for item in items or []:
        if item.get("side_data_type", "").lower().startswith(kind.lower()):
            return item
    return None


def _frame_count(stream: dict) -> int | None:
    n = _int(stream.get("nb_frames"))
    if n:
        return n
    tags = stream.get("tags") or {}
    for key, value in tags.items():  # mkvmerge writes NUMBER_OF_FRAMES-eng
        if key.upper().startswith("NUMBER_OF_FRAMES"):
            return _int(value)
    return None


def parse_video(stream: dict, first_frame: dict | None) -> VideoInfo:
    sd = stream.get("side_data_list")
    fsd = (first_frame or {}).get("side_data_list")

    dovi = _side_data(sd, "DOVI configuration") or _side_data(fsd, "DOVI configuration")
    mastering = _side_data(sd, "Mastering display") or _side_data(fsd, "Mastering display")
    light = _side_data(sd, "Content light") or _side_data(fsd, "Content light")
    hdr10plus = _side_data(fsd, "HDR Dynamic Metadata SMPTE2094-40") is not None

    transfer = stream.get("color_transfer")
    if dovi is not None:
        hdr_format = "dolby_vision"
    elif transfer == "smpte2084":
        hdr_format = "hdr10"
    elif transfer == "arib-std-b67":
        hdr_format = "hlg"
    else:
        hdr_format = "sdr"

    return VideoInfo(
        index=stream["index"],
        codec=stream.get("codec_name", "unknown"),
        profile=stream.get("profile"),
        width=int(stream["width"]),
        height=int(stream["height"]),
        pix_fmt=stream.get("pix_fmt"),
        bit_depth=_bit_depth(stream),
        frame_rate=stream.get("r_frame_rate", "0/0"),
        avg_frame_rate=stream.get("avg_frame_rate", "0/0"),
        field_order=stream.get("field_order", "unknown"),
        sample_aspect_ratio=stream.get("sample_aspect_ratio"),
        display_aspect_ratio=stream.get("display_aspect_ratio"),
        color_range=stream.get("color_range"),
        color_primaries=stream.get("color_primaries"),
        color_transfer=transfer,
        color_space=stream.get("color_space"),
        hdr_format=hdr_format,
        hdr10plus=hdr10plus,
        dv_profile=_int(dovi.get("dv_profile")) if dovi else None,
        dv_bl_compat_id=_int(dovi.get("dv_bl_signal_compatibility_id")) if dovi else None,
        mastering_display={k: v for k, v in mastering.items() if k != "side_data_type"} if mastering else None,
        content_light={k: v for k, v in light.items() if k != "side_data_type"} if light else None,
        frame_count=_frame_count(stream),
    )


def parse(path: Path, data: dict, first_frame: dict | None = None) -> MediaInfo:
    streams = data.get("streams", [])
    videos = [
        s for s in streams
        if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
    ]
    if not videos:
        raise ToolError(f"{path}: no video stream")

    def tags(s: dict) -> dict:
        return s.get("tags") or {}

    def disp(s: dict, key: str) -> bool:
        return bool((s.get("disposition") or {}).get(key))

    audio = [
        AudioInfo(
            index=s["index"],
            codec=s.get("codec_name", "unknown"),
            profile=s.get("profile"),
            channels=_int(s.get("channels")),
            channel_layout=s.get("channel_layout"),
            language=tags(s).get("language"),
            title=tags(s).get("title"),
            default=disp(s, "default"),
            bit_rate=_int(s.get("bit_rate")),
        )
        for s in streams if s.get("codec_type") == "audio"
    ]
    subs = [
        SubtitleInfo(
            index=s["index"],
            codec=s.get("codec_name", "unknown"),
            language=tags(s).get("language"),
            title=tags(s).get("title"),
            default=disp(s, "default"),
            forced=disp(s, "forced"),
        )
        for s in streams if s.get("codec_type") == "subtitle"
    ]
    fmt = data.get("format", {})
    return MediaInfo(
        path=str(path),
        container=fmt.get("format_name", "unknown"),
        duration=float(fmt.get("duration") or 0.0),
        size=int(fmt.get("size") or 0),
        bit_rate=_int(fmt.get("bit_rate")),
        video=parse_video(videos[0], first_frame),
        audio=audio,
        subtitles=subs,
        chapters=len(data.get("chapters", [])),
    )


def probe(path: Path) -> MediaInfo:
    """Probe a file. Reads the first video frame too, since MKV often keeps HDR metadata there."""
    data = ffprobe_json(path, "-show_format", "-show_streams", "-show_chapters")
    frames = ffprobe_json(
        path, "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_frames", "-show_entries",
        "frame=side_data_list",
    ).get("frames", [])
    return parse(path, data, frames[0] if frames else None)


def count_frames(path: Path) -> int:
    """Exact video frame count by reading every packet (fast: no decoding)."""
    data = ffprobe_json(
        path, "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets"
    )
    streams = data.get("streams") or [{}]
    n = _int(streams[0].get("nb_read_packets"))
    if n is None:
        raise ToolError(f"{path}: could not count frames")
    return n


def video_bitstream_hash(path: Path) -> str:
    """SHA-256 of the video packets alone. Container details (MKV segment IDs, dates)
    differ between otherwise identical encodes; the bitstream does not."""
    r = run([
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-i", path,
        "-map", "0:v:0", "-c", "copy", "-f", "streamhash", "-hash", "sha256", "-",
    ])
    return r.stdout.strip().split("=", 1)[-1]


# --- HandBrake scan -----------------------------------------------------------

@dataclass
class HandBrakeScan:
    crop: tuple[int, int, int, int] | None  # top, bottom, left, right
    interlace_detected: bool | None
    title: dict  # HandBrake's full title JSON, kept for the record


def parse_handbrake_scan(output: str) -> HandBrakeScan:
    marker = "JSON Title Set:"
    start = output.find(marker)
    if start < 0:
        raise ToolError("HandBrake scan produced no title set")
    data, _ = json.JSONDecoder().raw_decode(output[start + len(marker):].lstrip())
    titles = data.get("TitleList") or []
    if not titles:
        raise ToolError("HandBrake found no titles")
    title = titles[0]
    crop = title.get("Crop")
    return HandBrakeScan(
        crop=tuple(int(c) for c in crop) if crop and len(crop) == 4 else None,
        interlace_detected=title.get("InterlaceDetected"),
        title=title,
    )


def handbrake_scan(path: Path, previews: int = 30) -> HandBrakeScan:
    """HandBrake's scan of the whole source. Its crop is computed once here and reused
    for every clip, so a dark sample can't produce a different crop."""
    r = run(["HandBrakeCLI", "--scan", "--json", "--previews", f"{previews}:0", "-i", path])
    return parse_handbrake_scan(r.stdout + "\n" + r.stderr)
