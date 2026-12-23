"""Rate-quality analysis: BD-rate and the bitrate needed to reach a target score.

A curve is a list of points (kbps, quality score, encoder setting). BD-rate is the
Bjontegaard delta rate: the average bitrate difference between two curves at equal
quality, over the quality range both cover. -20% means the test configuration needs
20% fewer bits than the baseline for the same score. Curves are interpolated with
monotone piecewise cubic (PCHIP) segments on log-bitrate, the usual modern variant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    kbps: float
    score: float
    setting: float  # RF or QP that produced it


def _pchip_slopes(x: list[float], y: list[float]) -> list[float]:
    """Fritsch-Carlson slopes for a monotone cubic Hermite interpolant."""
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    delta = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [delta[0], delta[0]]
    d = [0.0] * n
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0:
            d[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    def end(h0: float, h1: float, d0: float, d1: float) -> float:
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if s * d0 <= 0:
            return 0.0
        if d0 * d1 <= 0 and abs(s) > abs(3 * d0):
            return 3 * d0
        return s

    d[0] = end(h[0], h[1], delta[0], delta[1])
    d[-1] = end(h[-1], h[-2], delta[-1], delta[-2])
    return d


class Pchip:
    def __init__(self, x: list[float], y: list[float]):
        if len(x) < 2 or any(b <= a for a, b in zip(x, x[1:])):
            raise ValueError("x must be strictly increasing with at least two points")
        self.x, self.y = x, y
        self.d = _pchip_slopes(x, y)

    def __call__(self, xq: float) -> float:
        x, y, d = self.x, self.y, self.d
        if xq <= x[0]:
            i = 0
        elif xq >= x[-1]:
            i = len(x) - 2
        else:
            i = max(j for j in range(len(x) - 1) if x[j] <= xq)
        h = x[i + 1] - x[i]
        t = (xq - x[i]) / h
        h00 = (1 + 2 * t) * (1 - t) ** 2
        h10 = t * (1 - t) ** 2
        h01 = t * t * (3 - 2 * t)
        h11 = t * t * (t - 1)
        return h00 * y[i] + h10 * h * d[i] + h01 * y[i + 1] + h11 * h * d[i + 1]

    def integral(self, lo: float, hi: float, steps: int = 2000) -> float:
        """Composite Simpson's rule; exact enough for cubic segments."""
        if steps % 2:
            steps += 1
        step = (hi - lo) / steps
        total = self(lo) + self(hi)
        for k in range(1, steps):
            total += (4 if k % 2 else 2) * self(lo + k * step)
        return total * step / 3


def clean(points: list[Point]) -> list[Point]:
    """Sort by bitrate and keep only points where the score rises with bitrate.
    Noise can make a bigger encode score a hair lower; such points would break
    the monotone fit."""
    kept: list[Point] = []
    for p in sorted(points, key=lambda p: p.kbps):
        if p.kbps > 0 and (not kept or p.score > kept[-1].score):
            kept.append(p)
    return kept


def _log_rate_by_score(points: list[Point]) -> Pchip | None:
    pts = clean(points)
    if len(pts) < 2:
        return None
    return Pchip([p.score for p in pts], [math.log10(p.kbps) for p in pts])


def bd_rate(baseline: list[Point], test: list[Point]) -> float | None:
    """Average bitrate change of `test` against `baseline` at equal score, in percent.
    None when the curves don't overlap in score."""
    fb, ft = _log_rate_by_score(baseline), _log_rate_by_score(test)
    if fb is None or ft is None:
        return None
    lo = max(fb.x[0], ft.x[0])
    hi = min(fb.x[-1], ft.x[-1])
    if hi - lo <= 1e-9:
        return None
    avg = (ft.integral(lo, hi) - fb.integral(lo, hi)) / (hi - lo)
    return (10 ** avg - 1) * 100


def kbps_at(points: list[Point], score: float) -> float | None:
    """Bitrate needed to reach `score`, interpolated; None outside the measured range."""
    f = _log_rate_by_score(points)
    if f is None or not (f.x[0] <= score <= f.x[-1]):
        return None
    return 10 ** f(score)


def setting_at(points: list[Point], kbps: float) -> float | None:
    """The RF/QP that would produce `kbps`, interpolated on log-bitrate."""
    pts = sorted(clean(points), key=lambda p: p.kbps)
    if len(pts) < 2:
        return None
    lr = [math.log10(p.kbps) for p in pts]
    if not (lr[0] <= math.log10(kbps) <= lr[-1]):
        return None
    return Pchip(lr, [p.setting for p in pts])(math.log10(kbps))
