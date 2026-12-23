"""Hardware HEVC encoding on AMD GPUs through ffmpeg's VA-API encoder.

HandBrake on Linux offers no AMD encoder, so these encodes go through ffmpeg.
They read the lossless HandBrake reference, which already has the crop and
filters applied, so a hardware encode and an x265 encode start from identical
frames and are scored against the same reference.

On the Radeon 780M / RX 7700S (VCN 4) with Mesa, HEVC encoding uses I- and
P-frames only (no B-frames, one reference): a structural handicap next to x265.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .tools import run

DEFAULT_DEVICE = "/dev/dri/renderD128"


@dataclass(frozen=True)
class VaapiSettings:
    quality: float = 24.0  # constant QP, 0-51
    device: str = DEFAULT_DEVICE
    compression_level: int | None = None  # driver quality/speed level; None = driver default
    encoder: str = "hevc_vaapi"

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:10]

    def label(self) -> str:
        cl = f"-cl{self.compression_level}" if self.compression_level is not None else ""
        return f"{self.encoder}{cl}-qp{self.quality:g}-{self.key()}"

    def args(self, src: Path, out: Path) -> list[str]:
        a = [
            "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-vaapi_device", self.device, "-i", str(src),
            "-map", "0:v:0", "-an", "-sn",
            "-vf", "format=p010,hwupload", "-fps_mode", "passthrough",
            "-c:v", self.encoder, "-profile:v", "main10",
            "-rc_mode", "CQP", "-qp", f"{int(round(self.quality))}",
        ]
        if self.compression_level is not None:
            a += ["-compression_level", str(self.compression_level)]
        return a + [str(out)]

    def encode_clip(self, clip: Path, ref: Path, out: Path, picture) -> None:
        """Encode from the reference (`clip` and `picture` are unused: the
        reference already carries the crop and filters)."""
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".partial.mkv")
        run(self.args(ref, tmp), log=out.with_suffix(".log"))
        tmp.replace(out)
