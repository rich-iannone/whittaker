#!/usr/bin/env python3
# ruff: noqa: E501 (the SVG markup reads best a line per element)
"""Draws the README's figures into `assets/readme/`, a light and a dark SVG of each.

They're the docs homepage's set pieces, redone for a README: the wordmark drawing itself over
streams of smoothed points, a model built a term at a time, the smooths gallery, four ways to
draw a band, and a Bayesian fit's posterior. A README image can't run a script, but it does
play the CSS animations in its own <style>, so that's all they use (with system fonts, since it
can't load any). Every curve, band and number is from a fit Whittaker makes here. Every
animation finishes on (or loops back to) the still picture, so with reduced motion (or wherever
nothing animates) the figures are complete as they stand.

Run it again after changing anything here:

    python scripts/readme_graphics.py
"""

from __future__ import annotations

import math
import warnings
from functools import cache
from html import escape
from pathlib import Path

import numpy as np

import whittaker as wk
from whittaker.model_matrix import predict_matrix

OUT = Path(__file__).resolve().parent.parent / "assets" / "readme"

SANS = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
NBSP = " "

THEMES = {
    "light": {
        "ink": "#1f1a24",
        "muted": "#6c6c78",
        "faint": "#a59eb0",
        "panel": "#ffffff",
        "surface": "#f7f7f9",
        "border": "#e3e3e8",
        "rose": "#b8405f",
        "band": "#d36983",
        "purple": "#7d5b9c",
        "points": "#8868a4",
        "data": "#c4bccb",
        "logo_fill": "#d6b8e6",
        "logo_line": "#cf5f7c",
        "logo_halo": "#dde7f6",
        "blue": "#4f7cc2",
        "gold": "#c48714",
        "str": "#2f855a",
    },
    "dark": {
        "ink": "#e6edf3",
        "muted": "#8b949e",
        "faint": "#6e7681",
        "panel": "#0d1117",
        "surface": "#161b22",
        "border": "#30363d",
        "rose": "#ec7d94",
        "band": "#e9758c",
        "purple": "#b99ad8",
        "points": "#c9aedd",
        "data": "#4f4659",
        "logo_fill": "#dcc8ec",
        "logo_line": "#e8707c",
        "logo_halo": "#0d1117",
        "blue": "#79a6f2",
        "gold": "#e5b35a",
        "str": "#6fcf97",
    },
}

# What every figure's animations are built from. `.draw` strokes a path in (it needs
# pathLength="1"), and `--t` and `--d` set when and for how long.
BASE_CSS = f"""
text {{ font-family: {SANS}; }}
.mono {{ font-family: {MONO}; }}
.draw {{ stroke-dasharray: 1 2; animation: draw var(--d, 0.6s) cubic-bezier(0.65, 0, 0.35, 1) var(--t, 0s) both; }}
@keyframes draw {{ from {{ stroke-dashoffset: 1.01; }} to {{ stroke-dashoffset: 0; }} }}
.rise {{ animation: rise 0.7s cubic-bezier(0.2, 0.8, 0.2, 1) var(--t, 0s) both; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} }}
.fade {{ animation: fade 0.8s ease-out var(--t, 0s) both; }}
@keyframes fade {{ from {{ opacity: 0; }} }}
.loop {{ animation: var(--k) var(--c) linear infinite; }}
"""
STILL_CSS = "@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }\n"


def num(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def svg(
    t: dict, width: int, height: int, title: str, css: str, defs: list[str], body: list[str]
) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>{BASE_CSS}{css}{STILL_CSS}</style>\n"
        f"<defs>{''.join(defs)}</defs>\n"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" '
        f'fill="{t["panel"]}" stroke="{t["border"]}"/>\n' + "\n".join(body) + "\n</svg>\n"
    )


def keyframes(name: str, cycle: float, stops: list[tuple[float, str]]) -> str:
    """A @keyframes rule from (seconds into the cycle, declarations) pairs."""
    body = " ".join(f"{min(100, max(0, 100 * s / cycle)):.2f}% {{ {css} }}" for s, css in stops)
    return f"@keyframes {name} {{ {body} }}\n"


def shown(
    name: str,
    cycle: float,
    spans: list[tuple[float, float]],
    fade: float = 0.4,
    prop: str = "opacity",
) -> str:
    """Keyframes showing a thing (opacity 1) over each (on, off) span of the cycle, fading in
    and out over `fade` seconds, and hiding it (opacity 0) the rest of the time. (A <tspan>
    can't fade by its opacity, so `prop` can be "fill-opacity" instead.)"""
    off_, on_ = f"{prop}: 0;", f"{prop}: 1;"
    stops = [(0.0, off_)]
    for on, off in spans:
        stops += [(max(0, on - fade), off_), (on, on_), (off, on_), (min(cycle, off + fade), off_)]
    stops.append((cycle, off_))
    return keyframes(name, cycle, stops)


def traced(name: str, cycle: float, on: float, done: float, off: float, fade: float = 0.4) -> str:
    """Keyframes drawing a `.draw` path in from `on` to `done`, then fading it out at `off`."""
    return keyframes(
        name,
        cycle,
        [
            (0, "stroke-dashoffset: 1.01; opacity: 1;"),
            (on, "stroke-dashoffset: 1.01; opacity: 1;"),
            (done, "stroke-dashoffset: 0; opacity: 1;"),
            (off, "stroke-dashoffset: 0; opacity: 1;"),
            (off + fade, "stroke-dashoffset: 0; opacity: 0;"),
            (cycle, "stroke-dashoffset: 0; opacity: 0;"),
        ],
    )


def looped(name: str, cycle: float) -> str:
    """The style attribute running a `.loop` element on keyframes `name`."""
    return f'style="--k:{name};--c:{cycle}s"'


class Scale:
    """A linear map from data to pixels."""

    def __init__(self, lo: float, hi: float, a: float, b: float):
        self.lo, self.hi, self.a, self.b = lo, hi, a, b

    def __call__(self, v):
        return self.a + (np.asarray(v, dtype=float) - self.lo) / (self.hi - self.lo) * (
            self.b - self.a
        )


def line(xs, ys) -> str:
    """A polyline's path."""
    return "M" + " L".join(f"{num(x)},{num(y)}" for x, y in zip(xs, ys, strict=True))


def area(xs, lower, upper) -> str:
    """The path of the region between two curves."""
    top = " L".join(f"{num(x)},{num(y)}" for x, y in zip(xs, upper, strict=True))
    bottom = " L".join(f"{num(x)},{num(y)}" for x, y in zip(xs[::-1], lower[::-1], strict=True))
    return f"M{top} L{bottom}Z"


def dots(xs, ys, r: float) -> str:
    """Circles at the points, as one path (much smaller than a <circle> each)."""
    return "".join(
        f"M{num(x - r)},{num(y)}a{r},{r} 0 1 0 {2 * r},0a{r},{r} 0 1 0 {-2 * r},0"
        for x, y in zip(xs, ys, strict=True)
    )


def code(
    t: dict,
    x: float,
    y: float,
    size: float,
    runs,
    fill: str | None = None,
    extra: str = "",
    cls: str = "mono",
) -> str:
    """A line of monospace text (its spaces kept) from (color key or None, text) runs."""
    spans = "".join(
        escape(text.replace(" ", NBSP))
        if key is None
        else f'<tspan fill="{t[key]}">{escape(text.replace(" ", NBSP))}</tspan>'
        for key, text in runs
    )
    return f'<text class="{cls}" x="{num(x)}" y="{num(y)}" font-size="{size}" fill="{fill or t["ink"]}"{extra}>{spans}</text>'


def window(t: dict, x: float, y: float, w: float, h: float) -> list[str]:
    """A rounded inset panel."""
    return [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{t["surface"]}" stroke="{t["border"]}"/>'
    ]


def quiet():
    """Fits here are on toy data, so the warnings some of them raise aren't news."""
    warnings.simplefilter("ignore")


# ── The hero: the wordmark drawing itself ────────────────────────────────────────────────────

# The logo's outlines, traced from `assets/whittaker_logo_light.png` (in its own 1623 × 246
# space), with the counters of the a and the e among them
LOGO = (
    "227,198 27,198 18,192 7,176 6,171 118,10 122,10 125,12 148,46 150,53 70,169 70,175 78,185 94,183 196,40 250,39 253,40 254,44 163,177 161,182 164,185 178,183 319,43 329,39 377,39 380,40 382,44 380,47 232,196",
    "424,239 421,239 418,237 395,204 393,195 444,120 443,114 436,105 419,107 356,196 351,198 301,198 297,196 296,193 421,13 425,7 429,6 434,10 458,45 456,54 433,90 490,93 502,107 508,119 501,131",
    "524,227 521,227 517,224 498,196 493,188 494,181 556,94 561,92 613,93 615,96 613,102 529,222",
    "627,78 575,78 571,76 571,72 594,40 650,40 652,42 652,46 633,73",
    "749,239 745,239 739,232 719,203 718,196 773,115 776,106 735,105 730,107 641,234 638,238 634,239 629,236 606,203 605,199 606,193 664,110 660,105 636,105 634,103 635,100 642,93 677,91 711,43 717,39 767,39 772,41 773,44 771,48 744,87 749,92 789,91 827,40 884,40 886,43 885,47 856,90 885,93 886,95 885,98 877,105 846,105 841,109",
    "971,227 968,227 965,224 945,199 872,198 867,197 852,176 852,168 893,108 903,100 913,95 928,92 1060,93 1062,96 1060,102 975,224",
    "938,184 985,118 990,106 966,105 957,110 913,171 922,184",
    "1159,239 1153,237 1128,199 1129,193 1159,150 1150,136 1128,136 1087,194 1082,198 1030,198 1026,196 1025,194 1031,183 1149,13 1157,6 1163,10 1175,27 1187,44 1187,49 1141,121 1153,123 1160,120 1176,98 1185,92 1234,92 1238,94 1239,96 1239,99 1224,120 1212,131 1221,145 1219,155",
    "1366,198 1248,198 1241,195 1231,180 1228,175 1228,170 1268,110 1277,102 1289,95 1303,92 1437,93 1439,96 1438,100 1415,134 1403,144 1384,151 1307,151 1300,156 1290,171 1299,184 1314,185 1327,173 1342,166 1385,165 1388,168 1388,172 1373,193",
    "1340,138 1352,132 1368,106 1344,105 1336,108 1316,134 1320,139",
    "1452,198 1401,198 1397,196 1396,192 1465,94 1470,92 1611,92 1616,94 1617,99 1591,136 1578,146 1563,151 1526,151 1522,149 1522,147 1523,143 1547,107 1521,106 1458,194",
)
LOGO_SIZE = (1623, 246)


def outline(points: str, r: float = 5) -> tuple[str, float]:
    """A traced outline as a closed path with its corners rounded off, and its length."""
    p = [tuple(map(float, xy.split(","))) for xy in points.split()]
    n, d, length = len(p), [], 0.0
    for i in range(n):
        (ax, ay), (px, py), (bx, by) = p[i - 1], p[i], p[(i + 1) % n]
        la, lb = math.hypot(ax - px, ay - py), math.hypot(bx - px, by - py)
        ra, rb = min(r, la / 2), min(r, lb / 2)
        start, end = (
            (px + (ax - px) * ra / la, py + (ay - py) * ra / la),
            (px + (bx - px) * rb / lb, py + (by - py) * rb / lb),
        )
        d.append(
            f"{'M' if i == 0 else 'L'}{num(start[0])},{num(start[1])}Q{num(px)},{num(py)} {num(end[0])},{num(end[1])}"
        )
        length += lb
    return "".join(d) + "Z", length


def whittaker_curves(xs: np.ndarray, ys: np.ndarray, lambdas: list[float]):
    """P-spline fits of the points at each fixed smoothing parameter, and at the one GCV picks:
    each a (fit, standard error) pair on a fine grid."""
    data = {"x": xs, "y": ys}
    grid = {"x": np.linspace(xs.min(), xs.max(), 160)}
    out = []
    for lam in [*lambdas, None]:
        model = wk.GAM("y ~ s(x, bs='ps', k=30)")
        model.fit(data, smoothing_params=None if lam is None else [lam])
        pred = model.predict(grid, se=True)
        out.append((np.asarray(pred.values), np.asarray(pred.se)))
    return grid["x"], out


@cache
def hero_streams():
    """Two streams of noisy points across the panel (the homepage backdrop's), with their fits."""
    rng = np.random.default_rng(11)
    streams = []
    for base, waves in (
        (92, ((180, 0.6, 0.2), (71, 0.3, 1.7), (33, 0.14, 0.5))),
        (262, ((150, 0.55, 2.1), (83, 0.32, 0.3), (41, 0.18, 2.9))),
    ):
        xs = np.arange(-6, 968, 13.0)
        signal = sum(size * np.sin(xs / period + offset) for period, size, offset in waves)
        ys = base + 34 * signal + 11 * rng.normal(size=xs.size)
        streams.append((xs, ys, *whittaker_curves(xs, ys, [1e-4, 0.02, 5.0, 2000.0])))
    return streams


def hero(t: dict) -> str:
    W, H = 960, 340
    s = 0.37
    ox, oy = 480 - LOGO_SIZE[0] * s / 2, 44
    cycle = 16.0
    # Which fit each stream shows when: the GCV fit (index 4) between swings to a wiggly fit
    # (small smoothing parameters, 0 and 1) and a flat one (large ones, 2 and 3)
    order = [4, 1, 0, 1, 4, 2, 3, 2]
    slot = cycle / len(order)

    css = ""
    defs = [
        '<radialGradient id="hush" gradientUnits="userSpaceOnUse" cx="480" cy="160" r="520" '
        'gradientTransform="translate(480 160) scale(1 0.5) translate(-480 -160)">'
        '<stop offset="0.38" stop-color="#000"/><stop offset="0.9" stop-color="#fff"/></radialGradient>',
        f'<mask id="clearing"><rect width="{W}" height="{H}" fill="url(#hush)"/></mask>',
        f'<clipPath id="panel"><rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="13"/></clipPath>',
    ]
    body = ['<g clip-path="url(#panel)" mask="url(#clearing)">']
    for k, (xs, ys, grid, fits) in enumerate(hero_streams()):
        body.append(
            f'<path class="fade" d="{dots(xs, ys, 2.6)}" fill="{t["points"]}" fill-opacity="0.55" style="--t:{0.2 + k * 0.2:.1f}s"/>'
        )
        for j, (fit, se) in enumerate(fits):
            # (The streams swing out of step, half a cycle apart)
            spans = [
                ((i * slot + k * cycle / 2) % cycle, (i * slot + k * cycle / 2) % cycle + slot)
                for i, f in enumerate(order)
                if f == j
            ]
            spans = [
                span
                for on, off in spans
                for span in ([(on, off)] if off <= cycle else [(on, cycle), (0, off - cycle)])
            ]
            name = f"fit{k}{j}"
            css += shown(name, cycle, sorted(spans), fade=0.5)
            # (The GCV fit is the one that's there when nothing animates)
            still = "" if j == 4 else ' opacity="0"'
            body.append(
                f'<g class="loop"{still} {looped(name, cycle)}>'
                f'<path d="{area(grid, fit - 2 * se, fit + 2 * se)}" fill="{t["band"]}" fill-opacity="0.13"/>'
                f'<path d="{line(grid, fit)}" fill="none" stroke="{t["rose"]}" stroke-width="2.4" stroke-linecap="round" stroke-opacity="0.8"/></g>'
            )
    body.append("</g>")

    # The wordmark: each outline drawn in (over a soft halo), then filled
    body.append(
        f'<g transform="translate({num(ox)} {num(oy)}) scale({s})" stroke-linejoin="round" stroke-linecap="round">'
    )
    shapes = [outline(p) for p in LOGO]
    body.append(
        f'<path class="fade" d="{"".join(d for d, _ in shapes)}" fill="{t["logo_fill"]}" fill-rule="evenodd" '
        f'stroke="{t["logo_halo"]}" stroke-width="22" paint-order="stroke" style="--t:1.5s"/>'
    )
    for i, (d, length) in enumerate(shapes):
        body.append(
            f'<path class="draw" pathLength="1" d="{d}" fill="none" stroke="{t["logo_line"]}" stroke-width="7" '
            f'style="--t:{0.25 + i * 0.09:.2f}s;--d:{0.35 + length / 2600:.2f}s"/>'
        )
    body.append("</g>")

    body.append(
        f'<text class="rise" x="480" y="182" text-anchor="middle" font-size="19" font-weight="500" '
        f'fill="{t["muted"]}" style="--t:1.8s">Generalized additive models for Python, with the depth of R’s mgcv</text>'
    )
    facts = [
        ("18", "smooth bases"),
        ("18", "response families"),
        ("GCV, REML and ML", ""),
        ("VI and NUTS", "sampling"),
    ]
    spans = f'<tspan fill="{t["faint"]}">{NBSP * 2}·{NBSP * 2}</tspan>'.join(
        f'<tspan fill="{t["rose"]}" font-weight="700">{escape(a)}</tspan>'
        + (f"{NBSP}{escape(b)}" if b else "")
        for a, b in facts
    )
    body.append(
        f'<text class="rise" x="480" y="220" text-anchor="middle" font-size="14.5" font-weight="550" fill="{t["ink"]}" style="--t:2.0s">{spans}</text>'
    )
    pip = "pip install whittaker"
    w = len(pip) * 8.4 + 44
    body.append(
        f'<g class="rise" style="--t:2.2s"><rect x="{num(480 - w / 2)}" y="246" width="{num(w)}" height="34" rx="17" '
        f'fill="{t["surface"]}" stroke="{t["border"]}"/>'
        + code(t, 480, 268, 14, [("rose", "$ "), (None, pip)], extra=' text-anchor="middle"')
        + "</g>"
    )
    title = (
        "Whittaker: generalized additive models for Python, with the depth of R's mgcv. 18 smooth bases, "
        "18 response families, GCV, REML and ML smoothness selection, and VI and NUTS sampling. pip install whittaker."
    )
    return svg(t, W, H, title, css, defs, body)


# ── A model, one term at a time ──────────────────────────────────────────────────────────────


@cache
def co2_models():
    co2 = wk.load_dataset("co2")
    trend = wk.GAM("co2 ~ s(t)").fit(co2)
    full = wk.GAM("co2 ~ s(t) + s(month, bs='cc', k=12)").fit(co2)
    return co2, trend, full


def model(t: dict) -> str:
    W, H = 960, 450
    co2, trend, full = co2_models()
    tt, y = np.asarray(co2["t"]), np.asarray(co2["co2"])
    x0, x1, y0, y1 = 48, 600, 92, 392
    sx = Scale(tt.min(), tt.max(), x0, x1)
    sy = Scale(310, y.max() + 4, y1, y0)
    # The stages, each lit for its span of the cycle: the data, then each term
    cycle = 15.0
    data_on, trend_on, season_on, effects_on, hold = 0.6, 2.4, 4.6, 7.0, 13.2

    css = ""
    body = [
        f'<text class="fade" x="32" y="42" font-size="17" font-weight="650" fill="{t["ink"]}">A model, one term at a time</text>',
        f'<text class="fade" x="928" y="42" text-anchor="end" font-size="13" fill="{t["muted"]}">the co2 dataset: monthly CO₂ from 1958 to 1999</text>',
    ]
    # The formula, a term at a time
    # (The second term is a <tspan> of the same line, so it lines up in any font)
    css += shown("term2", cycle, [(season_on, hold)], prop="fill-opacity")
    runs = [
        (None, "wk."),
        ("rose", "GAM"),
        (None, '("co2 ~ '),
        ("rose", "s(t)"),
        ("ink", " + "),
        ("purple", "s(month, bs='cc', k=12)"),
        (None, '")'),
    ]
    formula = code(t, 32, 70, 13, runs, cls="mono fade")
    for key in ("ink", "purple"):
        formula = formula.replace(
            f'<tspan fill="{t[key]}">',
            f'<tspan class="loop" fill="{t[key]}" {looped("term2", cycle)}>',
        )
    body.append(formula)

    # The axes
    for v in range(320, 381, 20):
        yy = float(sy(v))
        body.append(
            f'<line x1="{x0}" y1="{num(yy)}" x2="{x1}" y2="{num(yy)}" stroke="{t["border"]}" stroke-dasharray="3 4"/>'
        )
        body.append(code(t, x0 - 8, yy + 4, 11, [(None, str(v))], t["faint"], ' text-anchor="end"'))
    for year in range(1960, 2000, 10):
        xx = float(sx(year))
        body.append(
            code(t, xx, y1 + 18, 11, [(None, str(year))], t["faint"], ' text-anchor="middle"')
        )

    # The data, the trend alone, and the two terms together
    css += traced("data", cycle, data_on, data_on + 1.4, hold)
    body.append(
        f'<path class="draw loop" pathLength="1" d="{line(sx(tt), sy(y))}" fill="none" stroke="{t["data"]}" stroke-width="1.6" '
        f"{looped('data', cycle)}/>"
    )
    tfit = np.asarray(trend.predict(co2).values)
    css += traced("trend", cycle, trend_on, trend_on + 1.2, hold)
    body.append(
        f'<path class="draw loop" pathLength="1" d="{line(sx(tt), sy(tfit))}" fill="none" stroke="{t["rose"]}" stroke-width="2.2" '
        f'stroke-linecap="round" {looped("trend", cycle)}/>'
    )
    ffit = np.asarray(full.predict(co2).values)
    css += traced("full", cycle, season_on, season_on + 1.8, hold)
    body.append(
        f'<path class="draw loop" pathLength="1" d="{line(sx(tt), sy(ffit))}" fill="none" stroke="{t["purple"]}" stroke-width="1.3" '
        f"{looped('full', cycle)}/>"
    )

    # A lens on three years, in the empty corner under the curve
    lo, hi = 1988.0, 1991.0
    near = (tt >= lo) & (tt <= hi)
    lx0, lx1, ly0, ly1 = 352, 592, 252, 380
    lsx = Scale(lo, hi, lx0 + 12, lx1 - 12)
    lsy = Scale(y[near].min() - 1, y[near].max() + 1, ly1 - 12, ly0 + 24)
    zx0, zx1 = float(sx(lo)), float(sx(hi))
    zy0, zy1 = float(sy(y[near].max() + 1)), float(sy(y[near].min() - 1))
    css += shown("lens", cycle, [(season_on + 1.4, hold)])
    body.append(f'<g class="loop" {looped("lens", cycle)}>')
    body.append(
        f'<rect x="{num(zx0)}" y="{num(zy0)}" width="{num(zx1 - zx0)}" height="{num(zy1 - zy0)}" rx="2" fill="none" stroke="{t["purple"]}" stroke-width="1.2"/>'
        f'<path d="M{num(zx0)},{num(zy1)} L{lx0},{ly0} M{num(zx1)},{num(zy1)} L{lx1},{ly0}" stroke="{t["purple"]}" stroke-opacity="0.35" stroke-dasharray="2 3"/>'
    )
    body += window(t, lx0, ly0, lx1 - lx0, ly1 - ly0)
    body.append(code(t, lx0 + 12, ly0 + 17, 10.5, [(None, f"{lo:.0f} to {hi:.0f}")], t["muted"]))
    body.append(
        f'<path d="{dots(lsx(tt[near]), lsy(y[near]), 2.4)}" fill="{t["points"]}" fill-opacity="0.75"/>'
    )
    fine = np.linspace(lo, hi, 200)
    # (The fit between the months, with the month as a continuous covariate)
    month = (fine - np.floor(fine)) * 12 + 0.5
    lens_fit = np.asarray(
        full.predict({"t": fine, "month": np.where(month > 12, month - 12, month)}).values
    )
    body.append(
        f'<path d="{line(lsx(fine), lsy(lens_fit))}" fill="none" stroke="{t["purple"]}" stroke-width="2"/>'
    )
    body.append("</g>")

    # The partial effects, each with its band and its effective degrees of freedom
    effects = full.partial_dependence(n_points=120)
    px0, px1 = 640, 928
    tops = (92, 252)
    for k, (pd, color, label) in enumerate(
        zip(effects, ("rose", "purple"), ("s(t)", "s(month, bs='cc')"), strict=True)
    ):
        top = tops[k]
        bx0, bx1, by0, by1 = px0, px1, top, top + 140
        grid = np.asarray(next(iter(pd.x.values())))
        esx = Scale(grid.min(), grid.max(), bx0 + 14, bx1 - 14)
        lo_, hi_ = float(np.min(pd.lower)), float(np.max(pd.upper))
        pad = (hi_ - lo_) * 0.08
        esy = Scale(lo_ - pad, hi_ + pad, by1 - 14, by0 + 34)
        name = f"effect{k}"
        css += shown(name, cycle, [(effects_on + k * 0.5, hold)])
        body.append(f'<g class="loop" {looped(name, cycle)}>')
        body += window(t, bx0, by0, bx1 - bx0, by1 - by0)
        body.append(code(t, bx0 + 14, by0 + 22, 12.5, [(color, label)]))
        chip = f"edf {pd.edf:.2f}"
        cw = len(chip) * 6.7 + 16
        body.append(
            f'<rect x="{num(bx1 - 12 - cw)}" y="{by0 + 9}" width="{num(cw)}" height="19" rx="9.5" fill="{t[color]}" fill-opacity="0.12"/>'
            + code(
                t,
                bx1 - 12 - cw / 2,
                by0 + 22.5,
                11,
                [(None, chip)],
                t[color],
                ' text-anchor="middle"',
            )
        )
        zero = float(esy(0))
        body.append(
            f'<line x1="{bx0 + 14}" y1="{num(zero)}" x2="{bx1 - 14}" y2="{num(zero)}" stroke="{t["border"]}"/>'
        )
        body.append(
            f'<path d="{area(esx(grid), esy(pd.lower), esy(pd.upper))}" fill="{t[color]}" fill-opacity="0.16"/>'
        )
        body.append(
            f'<path d="{line(esx(grid), esy(pd.effect))}" fill="none" stroke="{t[color]}" stroke-width="2.2" stroke-linecap="round"/>'
        )
        body.append("</g>")

    # What the summary says about it
    gof = full.goodness_of_fit()
    stats = [
        ("adj. R²", f"{gof.r_squared_adj:.4f}"),
        ("scale", f"{full.scale:.3f}"),
        ("AIC", f"{full.aic:.1f}"),
    ]
    css += shown("stats", cycle, [(effects_on + 1.2, hold)])
    runs = []
    for i, (k, v) in enumerate(stats):
        runs += ([("faint", "  ·  ")] if i else []) + [("muted", k + " "), (None, v)]
    body.append(
        code(
            t,
            px1,
            422,
            12,
            runs,
            extra=f' text-anchor="end" {looped("stats", cycle)}',
            cls="mono loop",
        )
    )

    title = (
        "Fitting co2 ~ s(t) + s(month, bs='cc', k=12) to the co2 dataset of monthly CO2 values: the data, then the smooth trend, "
        "then the seasonal cycle added, with a close-up of three years and each term's partial effect with its band "
        f"and effective degrees of freedom ({effects[0].edf:.2f} and {effects[1].edf:.2f})."
    )
    return svg(t, W, H, title, css, [], body)


# ── Every kind of smooth ─────────────────────────────────────────────────────────────────────

SHAPES = {
    "wave": lambda x: np.sin(2 * np.pi * x) + 0.5 * np.sin(5 * np.pi * x),
    "cycle": lambda x: np.sin(2 * np.pi * x) + 0.4 * np.cos(4 * np.pi * x),
    "doppler": lambda x: np.sin(1.5 / (x + 0.12)) * np.sqrt(x + 0.05),
    "rise": lambda x: 2 / (1 + np.exp(-12 * (x - 0.5))),
    "concave": lambda x: -3 * (x - 0.6) ** 2,
}
TILES = (
    ("s(x)", "Thin plate", ("curve", "tp", "wave", "")),
    ('s(x, bs="cr")', "Cubic", ("curve", "cr", "wave", "")),
    ('s(x, bs="ps")', "P-spline", ("curve", "ps", "wave", "")),
    ('s(x, bs="cc")', "Cyclic", ("curve", "cc", "cycle", "")),
    ('s(x, bs="ad")', "Adaptive", ("curve", "ad", "doppler", ", k=40")),
    ('s(x, bs="gp")', "Gaussian process", ("curve", "gp", "wave", "")),
    ('s(g, bs="re")', "Random effect", ("random",)),
    ('s(x, g, bs="fs")', "Factor smooth", ("factor",)),
    ("te(x1, x2)", "Tensor product", ("surface", "te(x1, x2)", "waves")),
    ('s(x, bs="mpi")', "Increasing", ("curve", "mpi", "rise", "")),
    ('s(x, bs="cv")', "Concave", ("curve", "cv", "concave", "")),
    ('s(x1, x2, bs="ds")', "Duchon", ("surface", "s(x1, x2, bs='ds')", "ripple")),
)


@cache
def tile_data(spec: tuple):
    """What a tile draws, in the unit square: ("curve", points, grid, fit, se), and so on."""
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0, 1, 160))
    noise = rng.normal(0, 1, 160)
    grid = np.linspace(0, 1, 90)
    kind = spec[0]
    if kind == "curve":
        _, bs, shape, k = spec
        y = SHAPES[shape](x) + (0.1 if shape == "doppler" else 0.25) * noise
        pred = (
            wk.GAM(f"y ~ s(x, bs='{bs}'{k})")
            .fit({"x": x, "y": y}, method="REML")
            .predict({"x": grid}, se=True)
        )
        return kind, x, y, grid, np.asarray(pred.values), np.asarray(pred.se)
    if kind == "random":
        levels = np.array(list("abcdefghij"))
        g = np.repeat(levels, 6)
        y = np.repeat(np.random.default_rng(5).normal(0, 1, 10), 6) + np.random.default_rng(
            6
        ).normal(0, 0.8, 60)
        fit = np.asarray(
            wk.GAM("y ~ s(g, bs='re')")
            .fit({"g": g, "y": y}, method="REML")
            .predict({"g": levels})
            .values
        )
        return kind, y, fit
    if kind == "factor":
        xx = np.tile(np.linspace(0, 1, 30), 4)
        g = np.repeat(np.array(list("abcd")), 30)
        y = np.sin(2 * np.pi * xx + np.repeat([0.0, 0.8, 1.6, 2.4], 30)) + rng.normal(0, 0.2, 120)
        model = wk.GAM("y ~ s(x, g, bs='fs')").fit({"x": xx, "g": g, "y": y})
        return (
            kind,
            grid,
            [
                np.asarray(model.predict({"x": grid, "g": np.full(grid.size, lv)}).values)
                for lv in "abcd"
            ],
        )
    r2 = np.random.default_rng(3)
    x1, x2 = r2.uniform(0, 1, 400), r2.uniform(0, 1, 400)
    if spec[2] == "waves":
        y = np.sin(2.4 * np.pi * x1) * np.cos(1.6 * np.pi * x2) + 0.6 * (x1 - x2)
    else:
        r = np.hypot(2 * (x1 - 0.5), x2 - 0.5)
        y = np.cos(9 * r) * np.exp(-2 * r)
    y = y + r2.normal(0, 0.2, 400)
    model = wk.GAM(f"y ~ {spec[1]}").fit({"x1": x1, "x2": x2, "y": y}, method="REML")
    nx, ny = 22, 10
    g1, g2 = np.meshgrid((np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny)
    fit = np.asarray(model.predict({"x1": g1.ravel(), "x2": g2.ravel()}).values)
    return kind, nx, ny, g1.ravel(), g2.ravel(), fit


def tile(t: dict, spec: tuple, x: float, y: float, w: float, h: float, at: float) -> list[str]:
    """A tile's drawing, in the box (x, y, w, h), drawn in from `at` seconds."""
    data = tile_data(spec)
    kind, pad = data[0], 10
    sx = Scale(0, 1, x + pad, x + w - pad)
    out = []
    if kind == "curve":
        _, px, py, grid, fit, se = data
        lo, hi = min(py.min(), (fit - 2 * se).min()), max(py.max(), (fit + 2 * se).max())
        sy = Scale(lo, hi, y + h - pad, y + pad)
        out.append(
            f'<path class="fade" d="{area(sx(grid), sy(fit - 2 * se), sy(fit + 2 * se))}" fill="{t["band"]}" fill-opacity="0.16" style="--t:{at + 0.5:.2f}s"/>'
        )
        out.append(
            f'<path class="fade" d="{dots(sx(px), sy(py), 1.6)}" fill="{t["points"]}" fill-opacity="0.5" style="--t:{at:.2f}s"/>'
        )
        out.append(
            f'<path class="draw" pathLength="1" d="{line(sx(grid), sy(fit))}" fill="none" stroke="{t["rose"]}" stroke-width="2" '
            f'stroke-linecap="round" style="--t:{at + 0.2:.2f}s;--d:0.9s"/>'
        )
    elif kind == "random":
        _, py, fit = data
        sy = Scale(py.min() - 0.2, py.max() + 0.2, y + h - pad, y + pad)

        def cx(i):
            return x + pad + 12 + i * (w - 2 * pad - 24) / 9

        out.append(
            f'<path class="fade" d="{dots([cx(i // 6) + (i % 6 - 2.5) * 1.6 for i in range(60)], sy(py), 1.6)}" fill="{t["points"]}" '
            f'fill-opacity="0.5" style="--t:{at:.2f}s"/>'
        )
        bars = "".join(
            f"M{num(cx(i) - 8)},{num(float(sy(v)))} H{num(cx(i) + 8)}" for i, v in enumerate(fit)
        )
        out.append(
            f'<path class="fade" d="{bars}" stroke="{t["rose"]}" stroke-width="2.2" stroke-linecap="round" style="--t:{at + 0.4:.2f}s"/>'
        )
    elif kind == "factor":
        _, grid, fits = data
        sy = Scale(-1.8, 1.8, y + h - pad, y + pad)
        for k, fit in enumerate(fits):
            out.append(
                f'<path class="draw" pathLength="1" d="{line(sx(grid), sy(fit))}" fill="none" stroke="{t["rose"] if k % 2 == 0 else t["purple"]}" '
                f'stroke-opacity="{1 - 0.18 * k:.2f}" stroke-width="2" stroke-linecap="round" style="--t:{at + 0.15 * k:.2f}s;--d:0.9s"/>'
            )
    else:
        _, nx, ny, g1, g2, fit = data
        top = np.abs(fit).max()
        cw, ch = (w - 2 * pad) / nx, (h - 2 * pad) / ny
        for sign, color in ((1, "rose"), (-1, "purple")):
            cells = "".join(
                f'<rect x="{num(float(sx(a)) - cw / 2)}" y="{num(y + h - pad - b * (h - 2 * pad) - ch / 2)}" width="{num(cw + 0.3)}" '
                f'height="{num(ch + 0.3)}" fill-opacity="{abs(v) / top:.2f}"/>'
                for a, b, v in zip(g1, g2, fit, strict=True)
                if np.sign(v) == sign
            )
            out.append(f'<g class="fade" fill="{t[color]}" style="--t:{at + 0.2:.2f}s">{cells}</g>')
    return out


def smooths(t: dict) -> str:
    W = 960
    cols, gap, tw, th = 4, 16, 212, 112
    top = 66
    rows = math.ceil(len(TILES) / cols)
    pitch = th + 48 + gap
    H = top + rows * pitch + 4
    cycle = 1.1 * len(TILES)

    css = ""
    body = [
        f'<text class="fade" x="32" y="42" font-size="17" font-weight="650" fill="{t["ink"]}">Every kind of smooth</text>',
        f'<text class="fade" x="928" y="42" text-anchor="end" font-size="13" fill="{t["muted"]}">each tile is a real fit, with its band</text>',
    ]
    for i, (term, name, spec) in enumerate(TILES):
        r, c = divmod(i, cols)
        x, y = 32 + c * (tw + gap), top + r * pitch
        at = 0.2 + 0.12 * i
        body.append(f'<g class="rise" style="--t:{at:.2f}s">')
        body.append(
            f'<rect x="{x}" y="{y}" width="{tw}" height="{th + 48}" rx="10" fill="{t["surface"]}" stroke="{t["border"]}"/>'
        )
        body.append("</g>")
        # (A spotlight goes round the tiles, one at a time)
        lit = f"lit{i}"
        css += shown(
            lit, cycle, [(i * cycle / len(TILES) + 0.3, (i + 1) * cycle / len(TILES))], fade=0.3
        )
        body.append(
            f'<rect class="loop" opacity="0" x="{x}" y="{y}" width="{tw}" height="{th + 48}" rx="10" fill="{t["rose"]}" fill-opacity="0.05" '
            f'stroke="{t["rose"]}" stroke-width="1.6" {looped(lit, cycle)}/>'
        )
        body += tile(t, spec, x, y, tw, th, at + 0.3)
        body.append(
            f'<g class="fade" style="--t:{at + 0.3:.2f}s"><line x1="{x}" y1="{y + th}" x2="{x + tw}" y2="{y + th}" stroke="{t["border"]}"/>'
            + f'<text x="{x + 12}" y="{y + th + 20}" font-size="12.5" font-weight="600" fill="{t["ink"]}">{escape(name)}</text>'
            + code(t, x + 12, y + th + 37, 11.5, [(None, term)], t["muted"])
            + "</g>"
        )
    title = (
        "A grid of twelve real fits, one for each kind of smooth: "
        + ", ".join(f"{name} ({term})" for term, name, _ in TILES)
        + "."
    )
    return svg(t, W, H, title, css, [], body)


# ── Four ways to draw a band ─────────────────────────────────────────────────────────────────

BANDS = (
    ("Mean", 'GAM("accel ~ s(times, k=20)")', "One width everywhere"),
    ("Location and scale", "GAMLSS(family=GaussianLS())", "The spread gets its own smooth"),
    ("Quantiles", "QuantileGAM(quantiles=[0.05, 0.5, 0.95])", "No distribution assumed"),
    ("Conformal", 'conformal_fit(method="cv+")', "Coverage from held-out errors"),
)


@cache
def band_fits():
    mc = wk.load_dataset("mcycle")
    grid = {"times": np.linspace(0, 57, 160)}
    out = []
    pred = (
        wk.GAM("accel ~ s(times, k=20)")
        .fit(mc, method="REML")
        .predict(grid, interval="prediction", level=0.9)
    )
    out.append((pred.values, pred.lower, pred.upper))
    ls = (
        wk.GAMLSS(
            formulas={"mu": "accel ~ s(times, k=20)", "sigma": "accel ~ s(times)"},
            family=wk.GaussianLS(),
        )
        .fit(mc)
        .predict(grid)
        .values
    )
    out.append((ls["mu"], ls["mu"] - 1.645 * ls["sigma"], ls["mu"] + 1.645 * ls["sigma"]))
    q = wk.QuantileGAM("accel ~ s(times, k=15)", quantiles=[0.05, 0.5, 0.95]).fit(mc).predict(grid)
    out.append((q[0.5].values, q[0.05].values, q[0.95].values))
    c = wk.conformal_fit("accel ~ s(times, k=20)", mc, method="cv+", level=0.9, seed=1).predict(
        grid
    )
    out.append((c.values, c.lower, c.upper))
    return mc, grid["times"], [tuple(np.asarray(a, dtype=float) for a in fit) for fit in out]


def bands(t: dict) -> str:
    W, H = 960, 420
    mc, grid, fits = band_fits()
    x0, x1, y0, y1 = 60, 584, 78, 372
    sx = Scale(0, 58, x0, x1)
    sy = Scale(-160, 110, y1, y0)
    cycle, each = 16.0, 4.0
    still = 1

    css = ""
    body = [
        f'<text class="fade" x="32" y="42" font-size="17" font-weight="650" fill="{t["ink"]}">Four ways to draw a band</text>',
        f'<text class="fade" x="928" y="42" text-anchor="end" font-size="13" fill="{t["muted"]}">90% bands on the mcycle dataset of simulated crash-test readings</text>',
    ]
    for v in range(-150, 101, 50):
        yy = float(sy(v))
        body.append(
            f'<line x1="{x0}" y1="{num(yy)}" x2="{x1}" y2="{num(yy)}" stroke="{t["border"]}" stroke-dasharray="3 4"/>'
        )
        body.append(code(t, x0 - 8, yy + 4, 11, [(None, str(v))], t["faint"], ' text-anchor="end"'))
    for ms in range(0, 60, 10):
        body.append(
            code(
                t,
                float(sx(ms)),
                y1 + 18,
                11,
                [(None, f"{ms} ms" if ms else "0")],
                t["faint"],
                ' text-anchor="middle"',
            )
        )

    for k, (mid, lower, upper) in enumerate(fits):
        name = f"band{k}"
        css += shown(
            name,
            cycle,
            [(k * each, (k + 1) * each - 0.4)] + ([(cycle, cycle)] if k == 0 else []),
            fade=0.5,
        )
        hidden = "" if k == still else ' opacity="0"'
        body.append(
            f'<g class="loop"{hidden} {looped(name, cycle)}>'
            f'<path d="{area(sx(grid), sy(lower), sy(upper))}" fill="{t["band"]}" fill-opacity="0.2"/>'
            f'<path d="{line(sx(grid), sy(lower))} {line(sx(grid), sy(upper))}" fill="none" stroke="{t["rose"]}" stroke-opacity="0.45" stroke-width="1"/>'
            f'<path d="{line(sx(grid), sy(mid))}" fill="none" stroke="{t["rose"]}" stroke-width="2.4" stroke-linecap="round"/></g>'
        )
    body.append(
        f'<path class="fade" d="{dots(sx(mc["times"]), sy(mc["accel"]), 2.6)}" fill="{t["points"]}" fill-opacity="0.7" style="--t:0.2s"/>'
    )

    # The four models, the one drawn lit
    cx, cw, ch, pitch, top = 612, 316, 76, 84, 74
    for k, (label, call, note) in enumerate(BANDS):
        y = top + k * pitch
        name = f"card{k}"
        css += shown(name, cycle, [(k * each, (k + 1) * each - 0.4)], fade=0.3)
        hidden = "" if k == still else ' opacity="0"'
        body.append(f'<g class="rise" style="--t:{0.3 + k * 0.08:.2f}s">')
        body.append(
            f'<rect x="{cx}" y="{y}" width="{cw}" height="{ch}" rx="10" fill="{t["surface"]}" stroke="{t["border"]}"/>'
        )
        body.append(
            f'<rect class="loop"{hidden} x="{cx}" y="{y}" width="{cw}" height="{ch}" rx="10" fill="{t["rose"]}" fill-opacity="0.06" '
            f'stroke="{t["rose"]}" stroke-width="1.6" {looped(name, cycle)}/>'
        )
        body.append(
            f'<text x="{cx + 16}" y="{y + 24}" font-size="14" font-weight="650" fill="{t["ink"]}">{escape(label)}</text>'
        )
        body.append(
            f'<text x="{cx + 16}" y="{y + 42}" font-size="12" fill="{t["muted"]}">{escape(note)}</text>'
        )
        body.append(code(t, cx + 16, y + 63, 11.5, [("rose", call)]))
        body.append("</g>")
    title = (
        "Four 90% bands on the mcycle dataset, each from its own model: a GAM's prediction interval (one width "
        "everywhere), a GAMLSS location-scale model, quantile regression, and conformal prediction."
    )
    return svg(t, W, H, title, css, [], body)


# ── A Bayesian fit ───────────────────────────────────────────────────────────────────────────

N_DRAWS = 48


@cache
def posterior_fit():
    fish = wk.load_dataset("fish")
    model = wk.GAM("count ~ s(temperature) + depth", family=wk.Poisson())
    model.fit(
        fish,
        method="MCMC",
        mcmc_options={"n_chains": 4, "n_samples": 500, "n_warmup": 500, "seed": 1},
    )
    temps = np.linspace(np.min(fish["temperature"]), np.max(fish["temperature"]), 120)
    depth = float(np.median(fish["depth"]))
    new = {"temperature": temps, "depth": np.full(temps.size, depth)}
    # Each draw's curve, from the coefficient draws and the prediction matrix
    X = predict_matrix(model._model_matrix, new)
    draws = model.posterior_samples(N_DRAWS, seed=3)
    curves = np.exp(X @ draws).T
    band = model.predict(new, interval="credible", level=0.95, seed=1)
    result = model.mcmc_result
    loo = model.loo(seed=1)
    names = model._model_matrix.column_names
    return fish, depth, temps, curves, band, result, loo, names


def posterior(t: dict) -> str:
    W, H = 960, 420
    fish, depth, temps, curves, band, result, loo, names = posterior_fit()
    x0, x1, y0, y1 = 60, 560, 78, 372
    sx = Scale(temps.min(), temps.max(), x0, x1)
    counts = np.asarray(fish["count"], dtype=float)
    top = max(counts.max(), float(np.max(band.upper))) * 1.05
    sy = Scale(0, top, y1, y0)
    cycle = 14.0
    every = 0.11
    first = 0.8
    done = first + N_DRAWS * every
    hold = cycle - 1.4

    css = ""
    body = [
        f'<text class="fade" x="32" y="42" font-size="17" font-weight="650" fill="{t["ink"]}">Bayesian smooths, sampled with NUTS</text>',
        code(
            t,
            928,
            42,
            12.5,
            [(None, "model.fit(fish, method="), ("str", '"MCMC"'), (None, ")")],
            t["muted"],
            ' text-anchor="end"',
            "mono fade",
        ),
    ]
    step = 5 if top < 40 else 10 if top < 80 else 20
    for v in range(0, int(top) + 1, step):
        yy = float(sy(v))
        body.append(
            f'<line x1="{x0}" y1="{num(yy)}" x2="{x1}" y2="{num(yy)}" stroke="{t["border"]}" stroke-dasharray="3 4"/>'
        )
        body.append(code(t, x0 - 8, yy + 4, 11, [(None, str(v))], t["faint"], ' text-anchor="end"'))
    for c in range(int(np.ceil(temps.min() / 5) * 5), int(temps.max()) + 1, 5):
        body.append(
            code(
                t,
                float(sx(c)),
                y1 + 18,
                11,
                [(None, f"{c} °C")],
                t["faint"],
                ' text-anchor="middle"',
            )
        )
    body.append(
        f'<path class="fade" d="{dots(sx(fish["temperature"]), sy(counts), 2.4)}" fill="{t["points"]}" '
        f'fill-opacity="0.55" style="--t:0.2s"/>'
    )

    # The draws, one at a time, then the band and the mean they make
    css += shown("credible", cycle, [(done, hold)], fade=0.6)
    body.append(
        f'<g class="loop" {looped("credible", cycle)}>'
        f'<path d="{area(sx(temps), sy(band.lower), sy(band.upper))}" fill="{t["band"]}" fill-opacity="0.2"/></g>'
    )
    for k, curve in enumerate(curves):
        name = f"draw{k}"
        on = first + k * every
        css += keyframes(
            name,
            cycle,
            [
                (0, "opacity: 0;"),
                (on, "opacity: 0;"),
                (on + 0.05, "opacity: 0.9;"),
                (on + 0.6, "opacity: 0.3;"),
                (hold, "opacity: 0.3;"),
                (hold + 0.5, "opacity: 0;"),
                (cycle, "opacity: 0;"),
            ],
        )
        body.append(
            f'<path class="loop" d="{line(sx(temps), sy(curve))}" fill="none" stroke="{t["rose"]}" stroke-width="1.2" '
            f'stroke-opacity="0.3" {looped(name, cycle)}/>'
        )
    css += traced("mean", cycle, done, done + 1.0, hold)
    body.append(
        f'<path class="draw loop" pathLength="1" d="{line(sx(temps), sy(band.values))}" fill="none" stroke="{t["rose"]}" '
        f'stroke-width="2.6" stroke-linecap="round" {looped("mean", cycle)}/>'
    )
    body.append(
        code(
            t,
            x1,
            y0 - 12,
            11,
            [(None, f"{N_DRAWS} posterior draws, 95% band, at depth {depth:.0f} m")],
            t["muted"],
            ' text-anchor="end"',
            "mono fade",
        )
    )

    # The chains, for the coefficient that varies most, with the diagnostics
    tx0, tx1, ty0, ty1 = 592, 928, 78, 236
    samples = result.samples
    j = names.index("depth")
    chains = samples[j].reshape(result.n_chains, -1)
    keep = chains[:, ::2]
    tsx = Scale(0, keep.shape[1] - 1, tx0 + 14, tx1 - 14)
    spread = keep.max() - keep.min()
    tsy = Scale(keep.min() - 0.05 * spread, keep.max() + 0.05 * spread, ty1 - 12, ty0 + 34)
    body.append('<g class="rise" style="--t:0.3s">')
    body += window(t, tx0, ty0, tx1 - tx0, ty1 - ty0)
    body.append(
        code(
            t,
            tx0 + 14,
            ty0 + 22,
            12,
            [(None, f"depth coefficient, {result.n_chains} chains × {result.n_samples}")],
            t["muted"],
        )
    )
    body.append("</g>")
    for k, chain in enumerate(keep):
        color = ("rose", "purple", "blue", "gold")[k % 4]
        body.append(
            f'<path class="draw" pathLength="1" d="{line(tsx(np.arange(chain.size)), tsy(chain))}" fill="none" stroke="{t[color]}" '
            f'stroke-width="1" stroke-opacity="0.7" stroke-linejoin="round" style="--t:{0.6 + k * 0.25:.2f}s;--d:2.4s"/>'
        )

    facts = [
        ("max R-hat", f"{np.max(result.r_hat):.3f}"),
        ("min ESS", f"{np.min(result.ess):,.0f}"),
        ("divergences", f"{result.n_divergent}"),
        ("ELPD (LOO)", f"{loo.elpd_loo:.1f} ± {loo.se_elpd_loo:.1f}"),
    ]
    for k, (label, value) in enumerate(facts):
        r, c = divmod(k, 2)
        bx, by, bw, bh = tx0 + c * 172, 252 + r * 62, 164, 52
        body.append(f'<g class="rise" style="--t:{3.0 + k * 0.12:.2f}s">')
        body.append(
            f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{t["surface"]}" stroke="{t["border"]}"/>'
        )
        body.append(
            f'<text x="{bx + 14}" y="{by + 20}" font-size="11.5" fill="{t["muted"]}">{escape(label)}</text>'
        )
        body.append(code(t, bx + 14, by + 40, 15, [(None, value)], extra=' font-weight="650"'))
        body.append("</g>")
    title = (
        f"A Poisson GAM of the fish dataset's counts against temperature, fitted with NUTS: {N_DRAWS} posterior draws of the curve, "
        f"their 95% credible band and mean, the {result.n_chains} chains' traces for one coefficient, and the diagnostics "
        f"(max R-hat {np.max(result.r_hat):.3f}, min ESS {np.min(result.ess):,.0f}, {result.n_divergent} divergences, "
        f"ELPD-LOO {loo.elpd_loo:.1f})."
    )
    return svg(t, W, H, title, css, [], body)


def main() -> None:
    quiet()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in (
        ("hero", hero),
        ("model", model),
        ("smooths", smooths),
        ("bands", bands),
        ("posterior", posterior),
    ):
        for theme, t in THEMES.items():
            path = OUT / f"{name}.{theme}.svg"
            path.write_text(draw(t), encoding="utf-8")
            print(
                f"wrote {path.relative_to(OUT.parent.parent)} ({path.stat().st_size / 1024:.1f} KB)"
            )


# (MCMC runs its chains in worker processes, which import this file again)
if __name__ == "__main__":
    main()
