"""Tests that need no external tools."""

from pathlib import Path

import pytest

from encodelab.handbrake import LOSSLESS_REFERENCE, EncoderSettings, PictureSettings
from encodelab.probe import parse, parse_handbrake_scan
from encodelab.samples import pick_starts
from encodelab.score import Stats, color_tags, libvmaf_filter, parse_vmaf_log, vmaf_model_for


def test_pick_starts_even_and_inside_margins():
    starts = pick_starts(duration=6000, count=10, clip_seconds=8)
    assert len(starts) == 10
    assert starts == sorted(starts)
    assert starts[0] >= 6000 * 0.04
    assert starts[-1] + 8 <= 6000 * 0.92
    gaps = {round(b - a, 3) for a, b in zip(starts, starts[1:])}
    assert len(gaps) == 1  # evenly spaced


def test_pick_starts_short_source():
    assert pick_starts(duration=5, count=3, clip_seconds=8) == [0.0]
    starts = pick_starts(duration=20, count=2, clip_seconds=8)
    assert all(0 <= s <= 12 for s in starts)


def test_stats_lows_and_harmonic_mean():
    values = list(range(1, 101))  # 1..100
    s = Stats.of([float(v) for v in values])
    assert s.mean == pytest.approx(50.5)
    assert s.p1 == 1 and s.p5 == 5 and s.min == 1 and s.max == 100
    assert s.harmonic_mean == pytest.approx(100 / sum(1 / v for v in values))
    assert Stats.of([0.0, 1.0]).harmonic_mean is None


def test_vmaf_model_choice():
    assert vmaf_model_for(3840, 2160) == "vmaf_4k_v0.6.1"
    assert vmaf_model_for(3840, 1600) == "vmaf_4k_v0.6.1"  # cropped scope UHD
    assert vmaf_model_for(1920, 1080) == "vmaf_v0.6.1"
    assert vmaf_model_for(720, 480) == "vmaf_v0.6.1"


def test_libvmaf_filter_quotes_options_and_rejects_bad_log_names():
    f = libvmaf_filter("vmaf_v0.6.1", "vmaf.json", 8, "setparams=range=tv")
    assert "model='version=vmaf_v0.6.1|version=vmaf_v0.6.1neg\\:name=vmaf_neg'" in f
    assert "feature='name=cambi\\:full_ref=true|name=psnr'" in f
    assert f.count("setparams=range=tv") == 2  # stamped on both inputs
    assert f.count("setpts=N*1001") == 2  # frames paired by position, not timestamp
    with pytest.raises(ValueError):
        libvmaf_filter("vmaf_v0.6.1", "C:/bad.json", 8, "")


def test_parse_vmaf_log():
    log = {"frames": [
        {"frameNum": 0, "metrics": {"vmaf": 95.0, "vmaf_neg": 93.0, "cambi": 0.1, "psnr_y": 45}},
        {"frameNum": 1, "metrics": {"vmaf": 97.0, "vmaf_neg": 94.0, "cambi": 0.2, "psnr_y": 46}},
    ]}
    pf = parse_vmaf_log(log)
    assert pf["vmaf"] == [95.0, 97.0]
    assert "psnr_cb" not in pf


def test_picture_args_turn_off_every_filter_not_requested():
    args = PictureSettings().args()
    assert ["--crop-mode", "none"] == args[:2]
    assert "--no-detelecine" in args and "--no-decomb" in args and "--vfr" in args

    args = PictureSettings(crop=(140, 140, 0, 0), filters=("--detelecine",), frame_rate="23.976").args()
    assert "140:140:0:0" in args
    assert "--detelecine" in args and "--no-detelecine" not in args
    assert "--no-decomb" in args
    assert args[-1] == "--pfr"


def test_encoder_key_is_stable_and_distinct():
    a = EncoderSettings(quality=20)
    assert a.key() == EncoderSettings(quality=20).key()
    assert a.key() != EncoderSettings(quality=21).key()
    assert "lossless=1" in (LOSSLESS_REFERENCE.encopts or "")


def test_parse_handbrake_scan():
    out = 'log line\nJSON Title Set: {"MainFeature": 0, "TitleList": [{"Crop": [140, 138, 0, 0], ' \
          '"InterlaceDetected": false, "Name": "x"}]}\nmore log'
    scan = parse_handbrake_scan(out)
    assert scan.crop == (140, 138, 0, 0)
    assert scan.interlace_detected is False


def _ffprobe_uhd_dv():
    return {
        "format": {"format_name": "matroska,webm", "duration": "7200.0", "size": "60000000000",
                   "bit_rate": "66666666"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "hevc", "profile": "Main 10",
             "width": 3840, "height": 2160, "pix_fmt": "yuv420p10le", "r_frame_rate": "24000/1001",
             "avg_frame_rate": "24000/1001", "field_order": "progressive", "color_range": "tv",
             "color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "smpte2084",
             "tags": {"NUMBER_OF_FRAMES-eng": "172656"},
             "side_data_list": [{"side_data_type": "DOVI configuration record", "dv_profile": 7,
                                 "dv_bl_signal_compatibility_id": 6}]},
            {"index": 1, "codec_type": "audio", "codec_name": "truehd",
             "profile": "Dolby TrueHD + Dolby Atmos", "channels": 8, "channel_layout": "7.1",
             "tags": {"language": "eng"}, "disposition": {"default": 1}},
            {"index": 2, "codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle",
             "tags": {"language": "eng"}, "disposition": {"forced": 1}},
            {"index": 3, "codec_type": "video", "codec_name": "mjpeg", "width": 600, "height": 900,
             "disposition": {"attached_pic": 1}},
        ],
        "chapters": [{}, {}],
    }


def test_parse_ffprobe_dolby_vision_and_tracks():
    first_frame = {"side_data_list": [
        {"side_data_type": "Mastering display metadata", "max_luminance": "10000000/10000"},
        {"side_data_type": "Content light level metadata", "max_content": 1000, "max_average": 400},
        {"side_data_type": "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)"},
    ]}
    info = parse(Path("movie.mkv"), _ffprobe_uhd_dv(), first_frame)
    v = info.video
    assert v.hdr_format == "dolby_vision" and v.dv_profile == 7 and v.dv_bl_compat_id == 6
    assert v.hdr10plus and v.mastering_display and v.content_light["max_content"] == 1000
    assert v.resolution_class == "uhd" and v.bit_depth == 10 and v.frame_count == 172656
    assert v.fps == pytest.approx(23.976, abs=1e-3)
    assert info.audio[0].codec == "truehd" and info.audio[0].default
    assert info.subtitles[0].forced
    assert info.chapters == 2


def test_color_tags_fallbacks():
    data = _ffprobe_uhd_dv()
    v = parse(Path("m.mkv"), data).video
    assert color_tags(v) == ("setparams=range=tv:color_primaries=bt2020:"
                             "color_trc=smpte2084:colorspace=bt2020nc")
    s = data["streams"][0]
    s.update(width=720, height=480, color_space="unknown", color_primaries=None,
             color_transfer=None, color_range=None)
    v = parse(Path("m.mkv"), data).video
    assert "colorspace=smpte170m" in color_tags(v) and "range=tv" in color_tags(v)
