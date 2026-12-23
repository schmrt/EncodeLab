"""HandBrakeCLI encodes and lossless references.

The reference is made by HandBrake itself, with the same crop, filters, frame-rate
and picture settings as the encode, but with a lossless encoder. Encode and
reference then differ only in compression, which is the one thing being measured.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .tools import run

# Filters HandBrakeCLI might apply by default. Each is turned off explicitly unless
# the settings ask for it, so a HandBrake default can't sneak into one run only.
_FILTER_OFF = [
    "--no-detelecine", "--no-comb-detect", "--no-decomb", "--no-deinterlace", "--no-bwdif",
    "--no-hqdn3d", "--no-nlmeans", "--no-bm3d", "--no-chroma-smooth", "--no-unsharp",
    "--no-lapsharp", "--no-deblock", "--no-deband", "--no-grayscale",
]


@dataclass(frozen=True)
class PictureSettings:
    """Everything that decides which frames and pixels reach the encoder.
    Shared, unchanged, by an encode and its reference."""

    crop: tuple[int, int, int, int] | None = None  # top, bottom, left, right; None = no crop
    filters: tuple[str, ...] = ()  # HandBrake filter flags, e.g. ("--detelecine", "--decomb")
    frame_rate: str | None = None  # e.g. "23.976"; None = same as source
    constant_frame_rate: bool = False

    def args(self) -> list[str]:
        a: list[str] = []
        if self.crop is None:
            a += ["--crop-mode", "none"]
        else:
            a += ["--crop-mode", "custom", "--crop", ":".join(str(c) for c in self.crop)]
        a += ["--auto-anamorphic", "--modulus", "2"]
        wanted = {f.split("=")[0] for f in self.filters}
        for off in _FILTER_OFF:
            on = "--" + off.removeprefix("--no-")
            if on not in wanted:
                a.append(off)
        a += list(self.filters)
        if self.frame_rate:
            a += ["--rate", self.frame_rate]
        a.append("--cfr" if self.constant_frame_rate else "--pfr" if self.frame_rate else "--vfr")
        return a


@dataclass(frozen=True)
class EncoderSettings:
    """The compression being tested."""

    encoder: str = "x265_10bit"
    quality: float = 20.0  # RF
    preset: str = "slow"
    tune: str | None = None
    profile: str | None = None
    encopts: str | None = None  # x265 options string, e.g. "aq-mode=3:psy-rd=2.0"

    def args(self) -> list[str]:
        a = ["--encoder", self.encoder, "--quality", f"{self.quality:g}", "--encoder-preset", self.preset]
        if self.tune:
            a += ["--encoder-tune", self.tune]
        if self.profile:
            a += ["--encoder-profile", self.profile]
        if self.encopts:
            a += ["--encopts", self.encopts]
        return a

    def key(self) -> str:
        """Short stable id for caching: same settings, same key."""
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:10]

    def label(self) -> str:
        return f"{self.encoder}-{self.preset}-rf{self.quality:g}-{self.key()}"

    def encode_clip(self, clip: Path, ref: Path, out: Path, picture: "PictureSettings") -> None:
        """Encode a sample clip through HandBrake with the shared picture settings."""
        encode(clip, out, picture, self)


# x265 in lossless mode is bit-exact through HandBrake (PSNR = inf in testing).
# Not used: x264 "qp=0" (HandBrake's rate control overrides it: ~71 dB, not exact),
# x264 high444 (HandBrake upsamples chroma to 4:4:4) and ffv1 (crashes in HandBrake 1.11).
LOSSLESS_REFERENCE = EncoderSettings(
    encoder="x265_10bit", quality=0, preset="ultrafast", encopts="lossless=1"
)


@dataclass
class EncodeResult:
    output: Path
    log: Path
    args: list[str] = field(default_factory=list)


def _base_args(src: Path, out: Path) -> list[str]:
    return [
        "HandBrakeCLI", "-i", str(src), "-o", str(out),
        "--format", "av_mkv",
        "--audio", "none", "--subtitle", "none", "--no-markers",
    ]


def encode(src: Path, out: Path, picture: PictureSettings, enc: EncoderSettings) -> EncodeResult:
    """Encode `src` (normally a sample clip). Writes `<out>.log` next to the output."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.mkv")
    log = out.with_suffix(".log")
    args = _base_args(src, tmp) + picture.args() + enc.args()
    run(args, log=log)
    tmp.replace(out)
    return EncodeResult(out, log, args)


def reference(src: Path, out: Path, picture: PictureSettings) -> EncodeResult:
    return encode(src, out, picture, LOSSLESS_REFERENCE)


def with_quality(enc: EncoderSettings, quality: float) -> EncoderSettings:
    return replace(enc, quality=quality)
