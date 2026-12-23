"""Lab analysis and experiment parsing; no external tools needed."""

import math
from pathlib import Path

import pytest

from encodelab.analysis import Pchip, Point, bd_rate, clean, kbps_at, setting_at
from encodelab.handbrake import EncoderSettings
from encodelab.lab import load_experiment, metric_value
from encodelab.vaapi import VaapiSettings

EXAMPLE = Path(__file__).parent.parent / "experiments" / "encoders.example.toml"


def curve(scale: float = 1.0) -> list[Point]:
    # A typical x265 ladder: RF 16..24, bitrate halving every ~4 RF.
    data = [(16, 8000, 98.6), (18, 6000, 97.9), (20, 4500, 96.9), (22, 3400, 95.6), (24, 2600, 94.0)]
    return [Point(kbps * scale, score, rf) for rf, kbps, score in data]


def test_pchip_hits_knots_and_stays_monotone():
    x, y = [1.0, 2.0, 4.0, 5.0], [1.0, 3.0, 3.5, 6.0]
    f = Pchip(x, y)
    for xi, yi in zip(x, y):
        assert f(xi) == pytest.approx(yi)
    samples = [f(1 + k * 0.01) for k in range(401)]
    assert all(b >= a - 1e-12 for a, b in zip(samples, samples[1:]))
    assert Pchip([0.0, 1.0], [0.0, 2.0]).integral(0, 1) == pytest.approx(1.0)


def test_bd_rate_identical_and_scaled_curves():
    assert bd_rate(curve(), curve()) == pytest.approx(0.0, abs=1e-9)
    assert bd_rate(curve(), curve(0.8)) == pytest.approx(-20.0, abs=1e-6)
    assert bd_rate(curve(), curve(1.5)) == pytest.approx(50.0, abs=1e-6)


def test_bd_rate_needs_overlap():
    low = [Point(1000, 80, 30), Point(1500, 85, 28)]
    assert bd_rate(curve(), low) is None
    assert bd_rate(curve(), curve()[:1]) is None


def test_clean_drops_non_monotone_points():
    pts = [Point(1000, 90, 24), Point(2000, 95, 20), Point(2100, 94.9, 19.8), Point(3000, 97, 18)]
    assert [p.kbps for p in clean(pts)] == [1000, 2000, 3000]


def test_kbps_and_setting_at_target():
    c = curve()
    kbps = kbps_at(c, 96.9)
    assert kbps == pytest.approx(4500, rel=1e-9)
    assert kbps_at(c, 99.5) is None  # outside the measured range
    rate_curve = [Point(p.kbps, p.kbps, p.setting) for p in c]
    assert setting_at(rate_curve, 4500) == pytest.approx(20)
    mid = setting_at(rate_curve, math.sqrt(4500 * 3400))
    assert 20 < mid < 22


def test_metric_value_names():
    combined = {"vmaf": {"mean": 96.0, "p1": 90.5, "harmonic_mean": 95.9},
                "cambi": {"mean": 0.2, "max": 2.0}, "ssimulacra2": {"mean": 75.0, "p5": 60.0}}
    assert metric_value(combined, "vmaf") == 96.0
    assert metric_value(combined, "vmaf_p1") == 90.5
    assert metric_value(combined, "vmaf_harmonic_mean") == 95.9
    assert metric_value(combined, "cambi_max") == 2.0
    assert metric_value(combined, "ssimulacra2_p5") == 60.0
    assert metric_value(combined, "psnr_cb") is None


def test_load_example_experiment():
    exp = load_experiment(EXAMPLE)
    assert exp.baseline == "x265-slow"
    assert exp.targets == {"vmaf": 96.0, "vmaf_p1": 90.0}
    assert {t.content_class for t in exp.titles} == {"film", "animation", "dvd"}
    dvd = next(t for t in exp.titles if t.content_class == "dvd")
    assert dvd.filters == ("--detelecine",)

    configs = {c.name: c for c in exp.configs}
    x = configs["x265-slow-aq3-nosao"].at(20)
    assert isinstance(x, EncoderSettings) and x.encopts == "aq-mode=3:no-sao=1" and x.quality == 20
    v = configs["vaapi-7700s"].at(22)
    assert isinstance(v, VaapiSettings) and v.device == "/dev/dri/renderD128"
    assert "-qp" in v.args(Path("in.mkv"), Path("out.mkv"))
    assert x.label() != configs["x265-slow"].at(20).label()


def test_experiment_validation(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('[experiment]\nbaseline = "nope"\n[[title]]\npath = "/x.mkv"\n'
                   '[[config]]\nname = "a"\nqualities = [20]\n')
    with pytest.raises(ValueError, match="baseline"):
        load_experiment(bad)



def test_targets_met_below_the_ladder_do_not_block():
    from dataclasses import replace

    from encodelab.lab import _needed

    exp = replace(load_experiment(EXAMPLE), targets={"vmaf": 96.0, "vmaf_p1": 80.0})
    vmaf = curve()
    p1 = [Point(p.kbps, p.score - 5, p.setting) for p in vmaf]  # 80 is met at every rung
    curves = {"vmaf": {"a": vmaf}, "vmaf_p1": {"a": p1}}
    kbps, status = _needed(exp, curves, "a")
    assert status == "ok" and 3400 < kbps < 4500  # set by vmaf alone
    kbps, status = _needed(replace(exp, targets={"vmaf_p1": 80.0}), curves, "a")
    assert (kbps, status) == (2600, "below")
    assert _needed(replace(exp, targets={"vmaf": 99.0}), curves, "a") == (None, "unreached")
