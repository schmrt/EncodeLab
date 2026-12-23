"""Lab mode: sweep encoder configurations over sample titles and compare them.

An experiment is a TOML file (see experiments/encoders.example.toml):

  [experiment]  name, baseline config, metrics to compare, target scores
  [clips]       how many clips per title and how long
  [[title]]     source path, content class, HandBrake filters
  [[config]]    backend (handbrake or vaapi), its settings, and a quality ladder

Every (title, config, quality) point is stored in <work>/lab.db, so a run can be
stopped and resumed, and reports can be rebuilt without re-encoding.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .analysis import Point, bd_rate, clean, kbps_at, setting_at
from .handbrake import EncoderSettings, PictureSettings
from .tools import versions
from .trial import Encodable, TrialOptions, measure, prepare
from .vaapi import DEFAULT_DEVICE, VaapiSettings

STATS = ("mean", "harmonic_mean", "p1", "p5", "min", "max")


@dataclass(frozen=True)
class Config:
    name: str
    backend: str  # handbrake | vaapi
    qualities: tuple[float, ...]
    encoder: str | None = None
    preset: str | None = None
    tune: str | None = None
    profile: str | None = None
    encopts: str | None = None
    device: str = DEFAULT_DEVICE
    compression_level: int | None = None

    def at(self, quality: float) -> Encodable:
        if self.backend == "handbrake":
            return EncoderSettings(
                encoder=self.encoder or "x265_10bit", quality=quality, preset=self.preset or "slow",
                tune=self.tune, profile=self.profile, encopts=self.encopts or None,
            )
        if self.backend == "vaapi":
            return VaapiSettings(
                quality=quality, device=self.device, compression_level=self.compression_level,
                encoder=self.encoder or "hevc_vaapi",
            )
        raise ValueError(f"config {self.name}: unknown backend {self.backend!r}")


@dataclass(frozen=True)
class Title:
    path: Path
    content_class: str
    filters: tuple[str, ...] = ()
    autocrop: bool = True

    @property
    def name(self) -> str:
        return self.path.stem


@dataclass
class Experiment:
    name: str
    baseline: str
    metrics: list[str]
    targets: dict[str, float]
    options: TrialOptions
    titles: list[Title]
    configs: list[Config]
    path: Path | None = None


def load_experiment(path: Path) -> Experiment:
    data = tomllib.loads(path.read_text())
    exp = data.get("experiment", {})
    clips = data.get("clips", {})
    configs = [
        Config(
            name=c["name"], backend=c.get("backend", "handbrake"),
            qualities=tuple(float(q) for q in c["qualities"]),
            encoder=c.get("encoder"), preset=c.get("preset"), tune=c.get("tune"),
            profile=c.get("profile"), encopts=c.get("encopts"),
            device=c.get("device", DEFAULT_DEVICE), compression_level=c.get("compression_level"),
        )
        for c in data.get("config", [])
    ]
    if not configs:
        raise ValueError(f"{path}: no [[config]] entries")
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: config names must be unique")
    baseline = exp.get("baseline", names[0])
    if baseline not in names:
        raise ValueError(f"{path}: baseline {baseline!r} is not a config")
    titles = [
        Title(Path(t["path"]), t.get("class", "unclassified"), tuple(t.get("filters", [])),
              t.get("autocrop", True))
        for t in data.get("title", [])
    ]
    if not titles:
        raise ValueError(f"{path}: no [[title]] entries")
    return Experiment(
        name=exp.get("name", path.stem),
        baseline=baseline,
        metrics=exp.get("metrics", ["vmaf", "vmaf_p1", "ssimulacra2"]),
        targets={k: float(v) for k, v in exp.get("targets", {}).items()},
        options=TrialOptions(
            clips=int(clips.get("count", 6)), clip_seconds=float(clips.get("seconds", 6)),
            ssimulacra2_stride=int(clips.get("ssimulacra2_stride", 24)),
        ),
        titles=titles, configs=configs, path=path,
    )


def metric_value(combined: dict, name: str) -> float | None:
    """'vmaf' = mean VMAF, 'vmaf_p1' = its 1% low, 'ssimulacra2_p5', 'cambi_max', ..."""
    metric, stat = name, "mean"
    for s in sorted(STATS, key=len, reverse=True):  # "harmonic_mean" before "mean"
        if name.endswith("_" + s):
            metric, stat = name[: -len(s) - 1], s
            break
    value = (combined.get(metric) or {}).get(stat)
    return float(value) if value is not None else None


# --- storage --------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS points (
    experiment TEXT NOT NULL,
    title TEXT NOT NULL,
    content_class TEXT NOT NULL,
    config TEXT NOT NULL,
    backend TEXT NOT NULL,
    quality REAL NOT NULL,
    label TEXT NOT NULL,
    kbps REAL NOT NULL,
    fps REAL,
    frames INTEGER NOT NULL,
    metrics TEXT NOT NULL,      -- pooled score summary (JSON)
    settings TEXT NOT NULL,     -- encoder and picture settings (JSON)
    tools TEXT NOT NULL,        -- tool versions (JSON)
    created TEXT NOT NULL,
    PRIMARY KEY (experiment, title, config, quality)
);
"""


def open_db(work: Path) -> sqlite3.Connection:
    work.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(work / "lab.db")
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


# --- running --------------------------------------------------------------------

def run_experiment(
    exp: Experiment,
    work: Path,
    *,
    only_titles: list[str] | None = None,
    only_configs: list[str] | None = None,
    progress=print,
) -> None:
    db = open_db(work)
    tool_versions = json.dumps(versions())
    titles = [t for t in exp.titles if not only_titles or any(s.lower() in t.name.lower() for s in only_titles)]
    configs = [c for c in exp.configs if not only_configs or c.name in only_configs]
    total = len(titles) * sum(len(c.qualities) for c in configs)
    done = 0
    for title in titles:
        prep = prepare(
            title.path, work, PictureSettings(filters=title.filters),
            TrialOptions(**{**asdict(exp.options), "autocrop": title.autocrop}), progress,
        )
        for config in configs:
            for q in config.qualities:
                done += 1
                enc = config.at(q)
                m = measure(prep, enc, exp.options, progress=lambda *_: None)
                db.execute(
                    "INSERT OR REPLACE INTO points VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        exp.name, title.name, title.content_class, config.name, config.backend, q,
                        m.label, m.kbps, m.fps, sum(c.frames for c in m.clips),
                        json.dumps(m.combined),
                        json.dumps({"encoder": asdict(enc), "picture": asdict(prep.picture)}),  # type: ignore[call-overload]
                        tool_versions, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
                db.commit()
                vmaf = m.combined.get("vmaf", {})
                progress(
                    f"  [{done}/{total}] {config.name} q{q:g}: {m.kbps:7.0f} kb/s  "
                    f"VMAF {vmaf.get('mean', 0):6.2f} (1% {vmaf.get('p1', 0):6.2f})  "
                    f"SSIMU2 {metric_value(m.combined, 'ssimulacra2') or 0:6.2f}  "
                    f"{(m.fps or 0):6.1f} fps"
                )


# --- reporting ------------------------------------------------------------------

@dataclass
class ConfigSummary:
    config: str
    backend: str
    bd_rate: dict[str, float | None]  # metric -> % vs baseline
    kbps_at_targets: float | None  # smallest bitrate meeting every target
    setting_at_targets: float | None
    targets_status: str  # "ok", "below" (met even at the lowest rung: needs <= kbps), "unreached"
    fps: float | None
    points: int


@dataclass
class TitleSummary:
    title: str
    content_class: str
    configs: list[ConfigSummary] = field(default_factory=list)


def _curves(rows: list[sqlite3.Row], metric: str) -> dict[str, list[Point]]:
    curves: dict[str, list[Point]] = {}
    for r in rows:
        v = metric_value(json.loads(r["metrics"]), metric)
        if v is not None:
            curves.setdefault(r["config"], []).append(Point(r["kbps"], v, r["quality"]))
    return curves


def _needed(exp: Experiment, curves: dict[str, dict[str, list[Point]]],
            cname: str) -> tuple[float | None, str]:
    """Smallest bitrate meeting every target. A target already met at the lowest
    measured bitrate doesn't constrain it; if every target is, the answer is only an
    upper bound (the lowest rung) and the ladder should go lower."""
    needed: list[float] = []
    lowest: float | None = None
    for m, t in exp.targets.items():
        pts = clean(curves[m].get(cname, []))
        if len(pts) < 2:
            return None, "unreached"
        if t > pts[-1].score:
            return None, "unreached"
        if t <= pts[0].score:
            lowest = pts[0].kbps if lowest is None else max(lowest, pts[0].kbps)
            continue
        needed.append(kbps_at(pts, t))
    if needed:
        return max(needed), "ok"
    return lowest, "below"


def summarize(exp: Experiment, work: Path) -> list[TitleSummary]:
    db = open_db(work)
    rows = db.execute("SELECT * FROM points WHERE experiment = ? ORDER BY title, config, quality",
                      (exp.name,)).fetchall()
    by_title: dict[str, list[sqlite3.Row]] = {}
    for r in rows:
        by_title.setdefault(r["title"], []).append(r)

    order = [c.name for c in exp.configs]
    out = []
    for title, trows in by_title.items():
        ts = TitleSummary(title, trows[0]["content_class"])
        curves = {m: _curves(trows, m) for m in set(exp.metrics) | set(exp.targets)}
        for cname in [c for c in order if any(r["config"] == c for r in trows)]:
            crows = [r for r in trows if r["config"] == cname]
            bd = {
                m: (0.0 if cname == exp.baseline else
                    bd_rate(curves[m].get(exp.baseline, []), curves[m].get(cname, [])))
                for m in exp.metrics
            }
            kbps, status = _needed(exp, curves, cname)
            rate_curve = [Point(r["kbps"], r["kbps"], r["quality"]) for r in crows]
            setting = setting_at(rate_curve, kbps) if kbps else None
            fps_vals = [r["fps"] for r in crows if r["fps"]]
            ts.configs.append(ConfigSummary(
                config=cname, backend=crows[0]["backend"], bd_rate=bd, kbps_at_targets=kbps,
                setting_at_targets=setting, targets_status=status,
                fps=sum(fps_vals) / len(fps_vals) if fps_vals else None, points=len(crows),
            ))
        out.append(ts)
    return out


def format_report(exp: Experiment, summaries: list[TitleSummary]) -> str:
    targets = ", ".join(f"{k} >= {v:g}" for k, v in exp.targets.items()) or "none"
    lines = [
        f"Experiment {exp.name}: BD-rate vs {exp.baseline} (negative = fewer bits for the same score)",
        f"Targets: {targets}",
        "",
    ]
    metric_cols = "".join(f"{('BD ' + m):>18}" for m in exp.metrics)
    header = f"  {'config':<22}{metric_cols}{'kb/s @ targets':>16}{'q @ targets':>13}{'fps':>8}"

    def fmt(v: float | None, spec: str, none: str = "n/a") -> str:
        return format(v, spec) if v is not None else none

    for ts in summaries:
        lines += [f"{ts.title}  [{ts.content_class}]", header]
        for c in ts.configs:
            bds = "".join(f"{fmt(c.bd_rate.get(m), '+.1f') + ('%' if c.bd_rate.get(m) is not None else ''):>18}"
                          for m in exp.metrics)
            if c.targets_status == "below":
                need = f"<= {c.kbps_at_targets:.0f}"
            else:
                need = fmt(c.kbps_at_targets, '.0f', 'not reached')
            lines.append(
                f"  {c.config:<22}{bds}{need:>16}"
                f"{fmt(c.setting_at_targets, '.1f', '-'):>13}{fmt(c.fps, '.1f', '-'):>8}"
            )
        lines.append("")

    classes: dict[str, list[TitleSummary]] = {}
    for ts in summaries:
        classes.setdefault(ts.content_class, []).append(ts)
    lines.append("Average BD-rate by content class")
    for cls, items in classes.items():
        lines.append(f"  [{cls}] ({len(items)} title{'s' if len(items) != 1 else ''})")
        for cname in [c.name for c in exp.configs]:
            parts = []
            for m in exp.metrics:
                vals = [c.bd_rate.get(m) for ts in items for c in ts.configs if c.config == cname]
                vals = [v for v in vals if v is not None]
                parts.append(f"{m} {sum(vals) / len(vals):+.1f}%" if vals else f"{m} n/a")
            lines.append(f"    {cname:<22}" + "   ".join(parts))
    return "\n".join(lines)


def export_points(exp: Experiment, work: Path, csv_path: Path) -> int:
    db = open_db(work)
    rows = db.execute("SELECT * FROM points WHERE experiment = ? ORDER BY title, config, quality",
                      (exp.name,)).fetchall()
    metric_names = ["vmaf", "vmaf_harmonic_mean", "vmaf_p1", "vmaf_p5", "vmaf_neg", "cambi",
                    "cambi_max", "cambi_source_max", "psnr_y", "psnr_cb", "psnr_cr",
                    "ssimulacra2", "ssimulacra2_p5"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["title", "class", "config", "backend", "quality", "kbps", "fps", "frames", *metric_names])
        for r in rows:
            m = json.loads(r["metrics"])
            w.writerow([r["title"], r["content_class"], r["config"], r["backend"], r["quality"],
                        round(r["kbps"], 1), r["fps"] and round(r["fps"], 2), r["frames"],
                        *[(lambda v: round(v, 3) if v is not None else "")(metric_value(m, n))
                          for n in metric_names]])
    return len(rows)
