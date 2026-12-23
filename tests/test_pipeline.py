"""End-to-end tests on synthetic sources. Need HandBrakeCLI and ffmpeg with libvmaf,
so they run in the worker container:

    docker compose run --rm --entrypoint pytest worker /app/tests -m tools -v
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from encodelab.handbrake import EncoderSettings, PictureSettings, encode, reference
from encodelab.probe import count_frames, handbrake_scan, probe
from encodelab.samples import cut_clip
from encodelab.score import AlignmentError, score
from encodelab.trial import TrialOptions, run_trial

pytestmark = [
    pytest.mark.tools,
    pytest.mark.skipif(shutil.which("HandBrakeCLI") is None, reason="HandBrakeCLI not installed"),
]

FAST = EncoderSettings(encoder="x265_10bit", quality=24, preset="ultrafast")


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def psnr_avg(a: Path, b: Path) -> str:
    """ffmpeg's own PSNR, with identical tags stamped on both sides."""
    tags = "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(a), "-i", str(b), "-lavfi",
         f"[0:v]{tags},format=yuv420p10le[x];[1:v]{tags},format=yuv420p10le[y];[x][y]psnr",
         "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    return re.search(r"average:(\S+)", out).group(1)


@pytest.fixture(scope="session")
def media(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("media")
    film = d / "film_1080p_letterbox.mkv"  # 2.40:1 picture in a 16:9 frame, like a Blu-ray
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=1920x800:rate=24000/1001:duration=16",
           "-vf", "pad=1920:1080:0:140:black", "-pix_fmt", "yuv420p", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "16", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-colorspace", "bt709", str(film))

    dvd = d / "dvd_480i_telecined.mkv"  # 23.976p film telecined to 29.97i, 16:9 anamorphic
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=720x480:rate=24000/1001:duration=16",
           "-vf", "telecine=first_field=top:pattern=23,setfield=tff,setsar=32/27",
           "-c:v", "mpeg2video", "-b:v", "6M", "-flags", "+ildct+ilme", "-field_order", "tt",
           "-pix_fmt", "yuv420p", str(dvd))

    uhd = d / "uhd_hdr10.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=3840x2160:rate=24000/1001:duration=6",
           "-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
           "log-level=error:crf=18:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
           "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):"
           "max-cll=1000,400:hdr10=1", str(uhd))
    return {"film": film, "dvd": dvd, "uhd": uhd}


def test_reference_is_bit_exact(media, tmp_path):
    clip = cut_clip(media["film"], 4.0, 3.0, tmp_path / "clip.mkv")
    ref = reference(clip, tmp_path / "ref.mkv", PictureSettings()).output
    assert count_frames(ref) == count_frames(clip)
    assert psnr_avg(ref, clip) == "inf"


def test_handbrake_scan_finds_letterbox(media):
    scan = handbrake_scan(media["film"])
    top, bottom, left, right = scan.crop
    assert 130 <= top <= 142 and 130 <= bottom <= 142 and left <= 2 and right <= 2


def test_film_trial_crops_scores_and_reproduces(media, tmp_path):
    report = run_trial(
        media["film"], tmp_path / "work", FAST, PictureSettings(),
        TrialOptions(clips=2, clip_seconds=3, repeat=2, ssimulacra2_stride=12),
        progress=lambda *_: None,
    )
    assert report["picture"]["crop"][0] >= 130
    combined = report["combined"]
    assert 60 < combined["vmaf"]["mean"] <= 100
    assert combined["vmaf"]["p1"] <= combined["vmaf"]["mean"]
    assert {"vmaf_neg", "cambi", "cambi_source", "psnr_cb", "psnr_cr", "ssimulacra2"} <= set(combined)
    assert report["reproducible"]["identical_bitstreams"]
    assert report["reproducible"]["max_vmaf_mean_delta"] < 1e-6
    assert report["size"]["encode_kbps"] > 0
    assert Path(report["report_path"]).exists()


def test_cached_trial_reuses_clips_and_references(media, tmp_path):
    work = tmp_path / "work"
    opts = TrialOptions(clips=1, clip_seconds=3, ssimulacra2_stride=0)
    first = run_trial(media["film"], work, FAST, PictureSettings(), opts, progress=lambda *_: None)
    second = run_trial(media["film"], work, EncoderSettings(quality=30, preset="ultrafast"),
                       PictureSettings(), opts, progress=lambda *_: None)
    assert len(list(work.glob("*/refs/*/clip00.mkv"))) == 1
    assert second["combined"]["vmaf"]["mean"] < first["combined"]["vmaf"]["mean"]
    assert second["size"]["encode_kbps"] < first["size"]["encode_kbps"]


def test_dvd_detelecine_keeps_frames_aligned(media, tmp_path):
    report = run_trial(
        media["dvd"], tmp_path / "work", FAST, PictureSettings(filters=("--detelecine",)),
        TrialOptions(clips=2, clip_seconds=4, autocrop=False, ssimulacra2_stride=0),
        progress=lambda *_: None,
    )
    clip_frames = round(4 * 30000 / 1001)
    for clip in report["clips"]:
        assert clip["frames"] < clip_frames * 0.9  # duplicate fields were removed
    assert report["combined"]["vmaf"]["mean"] > 60


def test_mismatched_filters_are_rejected(media, tmp_path):
    clip = cut_clip(media["dvd"], 4.0, 4.0, tmp_path / "clip.mkv")
    ref = reference(clip, tmp_path / "ref.mkv", PictureSettings()).output
    enc = encode(clip, tmp_path / "enc.mkv", PictureSettings(filters=("--detelecine",)), FAST).output
    with pytest.raises(AlignmentError):
        score(ref, enc, tmp_path / "scores", ssimulacra2_stride=0)


def test_uhd_hdr10_probe_and_4k_model(media, tmp_path):
    info = probe(media["uhd"])
    assert info.video.hdr_format == "hdr10"
    assert info.video.mastering_display and info.video.content_light
    assert info.video.resolution_class == "uhd"

    clip = cut_clip(media["uhd"], 1.0, 2.0, tmp_path / "clip.mkv")
    ref = reference(clip, tmp_path / "ref.mkv", PictureSettings()).output
    enc = encode(clip, tmp_path / "enc.mkv", PictureSettings(), FAST).output
    assert probe(enc).video.color_transfer == "smpte2084"  # HDR tags survive HandBrake
    result = score(ref, enc, tmp_path / "scores", ssimulacra2_stride=24)
    assert result.vmaf_model == "vmaf_4k_v0.6.1"
    assert result.ssimulacra2 is not None
