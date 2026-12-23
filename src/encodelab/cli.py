"""Command line: encodelab tools | probe | score | trial | lab."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .handbrake import EncoderSettings, PictureSettings
from .lab import export_points, format_report, load_experiment, run_experiment, summarize
from .probe import handbrake_scan, probe
from .score import AlignmentError, score
from .tools import ToolError, versions
from .trial import TrialOptions, run_trial
from .vaapi import DEFAULT_DEVICE, VaapiSettings


def _crop(value: str) -> tuple[int, int, int, int]:
    parts = value.split(":")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop is top:bottom:left:right")
    return tuple(int(p) for p in parts)  # type: ignore[return-value]


def cmd_tools(args: argparse.Namespace) -> int:
    v = versions()
    width = max(len(k) for k in v)
    for name, version in v.items():
        print(f"{name:<{width}}  {version or 'MISSING'}")
    return 0 if all(v.values()) else 1


def cmd_probe(args: argparse.Namespace) -> int:
    info = probe(args.source)
    data = info.to_dict()
    if args.scan:
        scan = handbrake_scan(args.source)
        data["handbrake"] = {"crop": scan.crop, "interlace_detected": scan.interlace_detected}
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    v = info.video
    print(f"{info.path}")
    print(f"  container  {info.container}, {info.duration / 60:.1f} min, {info.size / 1e9:.2f} GB, "
          f"{(info.bit_rate or 0) / 1e6:.1f} Mb/s")
    print(f"  video      {v.codec} {v.profile or ''} {v.width}x{v.height} ({v.resolution_class}), "
          f"{v.bit_depth}-bit {v.pix_fmt}, {v.fps:.3f} fps, {v.field_order}")
    print(f"  aspect     SAR {v.sample_aspect_ratio}, DAR {v.display_aspect_ratio}")
    print(f"  color      range {v.color_range}, primaries {v.color_primaries}, "
          f"transfer {v.color_transfer}, matrix {v.color_space}")
    hdr = v.hdr_format
    if v.dv_profile is not None:
        hdr += f" (profile {v.dv_profile}, compat id {v.dv_bl_compat_id})"
    if v.hdr10plus:
        hdr += " + HDR10+"
    print(f"  hdr        {hdr}")
    for a in info.audio:
        print(f"  audio #{a.index:<3} {a.codec} {a.profile or ''} {a.channel_layout or a.channels} "
              f"{a.language or '-'} {a.title or ''}{' [default]' if a.default else ''}")
    for s in info.subtitles:
        flags = "".join([" [default]" if s.default else "", " [forced]" if s.forced else ""])
        print(f"  sub   #{s.index:<3} {s.codec} {s.language or '-'} {s.title or ''}{flags}")
    if "handbrake" in data:
        hb = data["handbrake"]
        print(f"  handbrake  crop {hb['crop']}, interlace detected: {hb['interlace_detected']}")
    return 0


def _print_scores(summary: dict) -> None:
    rows = [
        ("VMAF", "vmaf"), ("VMAF NEG", "vmaf_neg"), ("CAMBI (encode)", "cambi"),
        ("CAMBI (source)", "cambi_source"), ("PSNR Y", "psnr_y"), ("PSNR Cb", "psnr_cb"),
        ("PSNR Cr", "psnr_cr"), ("SSIMULACRA2", "ssimulacra2"),
    ]
    print(f"  {'metric':<16}{'mean':>9}{'1% low':>9}{'5% low':>9}{'min':>9}{'max':>9}")
    for label, key in rows:
        s = summary.get(key)
        if not s:
            continue
        print(f"  {label:<16}{s['mean']:>9.2f}{s['p1']:>9.2f}{s['p5']:>9.2f}{s['min']:>9.2f}{s['max']:>9.2f}")
    print("  (CAMBI: lower is better, the 'low' columns are its best frames)")


def cmd_score(args: argparse.Namespace) -> int:
    log_dir = args.log_dir or Path("work") / "scores" / f"{args.distorted.stem}-vs-{args.reference.stem}"
    result = score(
        args.reference, args.distorted, log_dir,
        threads=args.threads, ssimulacra2_stride=args.ssimulacra2_stride,
    )
    if args.json:
        print(json.dumps({"frames": result.frames, "vmaf_model": result.vmaf_model,
                          "metrics": result.summary()}, indent=2))
    else:
        print(f"{result.frames} frames, {result.width}x{result.height}, model {result.vmaf_model}")
        _print_scores(result.summary())
    return 0


def cmd_trial(args: argparse.Namespace) -> int:
    if args.backend == "vaapi":
        enc = VaapiSettings(quality=args.rf, device=args.device)
    else:
        enc = EncoderSettings(
            encoder=args.encoder, quality=args.rf, preset=args.preset, tune=args.tune,
            profile=args.profile, encopts=args.encopts,
        )
    picture = PictureSettings(
        crop=args.crop, filters=tuple(args.filter or ()), frame_rate=args.rate,
        constant_frame_rate=args.cfr,
    )
    opts = TrialOptions(
        clips=args.clips, clip_seconds=args.clip_seconds, autocrop=not args.no_autocrop,
        repeat=args.repeat, fresh=args.fresh, ssimulacra2_stride=args.ssimulacra2_stride,
        threads=args.threads,
    )
    report = run_trial(args.source, args.work, enc, picture, opts,
                       progress=(lambda *_: None) if args.json else print)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print()
    print(f"Trial: {enc.label()}  ({len(report['clips'])} clips, "
          f"{sum(c['frames'] for c in report['clips'])} frames)")
    _print_scores(report["combined"])
    size = report["size"]
    print(f"  bitrate {size['encode_kbps']:.0f} kb/s -> projected {size['projected_title_gb']} GB "
          f"for the title (source {size['source_gb']} GB)")
    if report.get("encode_fps"):
        print(f"  encode speed {report['encode_fps']} fps")
    if "reproducible" in report:
        r = report["reproducible"]
        print(f"  reproducible: identical bitstreams {r['identical_bitstreams']}, "
              f"max VMAF mean delta {r['max_vmaf_mean_delta']:.6f}")
    print(f"  report {report['report_path']}")
    return 0


def cmd_lab_run(args: argparse.Namespace) -> int:
    exp = load_experiment(args.experiment)
    run_experiment(exp, args.work, only_titles=args.title, only_configs=args.config)
    print()
    print(format_report(exp, summarize(exp, args.work)))
    return 0


def cmd_lab_report(args: argparse.Namespace) -> int:
    exp = load_experiment(args.experiment)
    print(format_report(exp, summarize(exp, args.work)))
    if args.csv:
        n = export_points(exp, args.work, args.csv)
        print(f"\nwrote {n} points to {args.csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="encodelab", description=__doc__)
    p.add_argument("--version", action="version", version=f"encodelab {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("tools", help="show versions of HandBrake, ffmpeg, libvmaf, ssimulacra2")
    t.set_defaults(func=cmd_tools)

    pr = sub.add_parser("probe", help="describe a source: streams, HDR, color, crop")
    pr.add_argument("source", type=Path)
    pr.add_argument("--scan", action="store_true", help="also run HandBrake's scan (crop, interlace)")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_probe)

    sc = sub.add_parser("score", help="score an encode against a reference of the same frames")
    sc.add_argument("reference", type=Path)
    sc.add_argument("distorted", type=Path)
    sc.add_argument("--log-dir", type=Path)
    sc.add_argument("--json", action="store_true")
    sc.add_argument("--threads", type=int)
    sc.add_argument("--ssimulacra2-stride", type=int, default=24,
                    help="score every Nth frame with SSIMULACRA2; 0 turns it off (default 24)")
    sc.set_defaults(func=cmd_score)

    tr = sub.add_parser("trial", help="encode a source's sample clips at one setting and score them")
    tr.add_argument("source", type=Path)
    tr.add_argument("--rf", type=float, default=20.0,
                    help="HandBrake RF, or constant QP with --backend vaapi (default 20)")
    tr.add_argument("--backend", choices=["handbrake", "vaapi"], default="handbrake")
    tr.add_argument("--device", default=DEFAULT_DEVICE, help="VA-API render node")
    tr.add_argument("--encoder", default="x265_10bit")
    tr.add_argument("--preset", default="slow")
    tr.add_argument("--tune")
    tr.add_argument("--profile")
    tr.add_argument("--encopts", help="encoder options, e.g. 'aq-mode=3:psy-rd=2.0'")
    tr.add_argument("--crop", type=_crop, help="top:bottom:left:right (default: HandBrake autocrop)")
    tr.add_argument("--no-autocrop", action="store_true", help="don't crop at all")
    tr.add_argument("--filter", action="append",
                    help="HandBrake filter flag, repeatable, e.g. --filter=--detelecine")
    tr.add_argument("--rate", help="output frame rate, e.g. 23.976 (default: same as source)")
    tr.add_argument("--cfr", action="store_true", help="constant frame rate")
    tr.add_argument("--clips", type=int, default=10)
    tr.add_argument("--clip-seconds", type=float, default=8.0)
    tr.add_argument("--repeat", type=int, default=1,
                    help="encode and score N times to check results reproduce")
    tr.add_argument("--fresh", action="store_true", help="re-encode even if a cached encode exists")
    tr.add_argument("--work", type=Path, default=Path(os.environ.get("ENCODELAB_WORK", "work")))
    tr.add_argument("--threads", type=int)
    tr.add_argument("--ssimulacra2-stride", type=int, default=24)
    tr.add_argument("--json", action="store_true")
    tr.set_defaults(func=cmd_trial)

    lab = sub.add_parser("lab", help="lab mode: sweep encoder configs over sample titles")
    lab_sub = lab.add_subparsers(dest="lab_command", required=True)
    lr = lab_sub.add_parser("run", help="encode and score every point of an experiment (resumable)")
    lr.add_argument("experiment", type=Path)
    lr.add_argument("--title", action="append", help="only titles whose name contains this")
    lr.add_argument("--config", action="append", help="only this config (repeatable)")
    lr.add_argument("--work", type=Path, default=Path(os.environ.get("ENCODELAB_WORK", "work")))
    lr.set_defaults(func=cmd_lab_run)
    lp = lab_sub.add_parser("report", help="BD-rate and size-at-target from stored results")
    lp.add_argument("experiment", type=Path)
    lp.add_argument("--csv", type=Path, help="also write every point to this CSV file")
    lp.add_argument("--work", type=Path, default=Path(os.environ.get("ENCODELAB_WORK", "work")))
    lp.set_defaults(func=cmd_lab_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except AlignmentError as e:
        print(f"alignment error: {e}", file=sys.stderr)
        return 3
    except ToolError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
