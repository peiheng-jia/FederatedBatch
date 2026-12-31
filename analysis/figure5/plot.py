"""Create a standalone Figure 5 panel from its CSV file.

Run python plot.py D, python plot.py E or python plot.py F. SVG output uses the standard library.
Optional PNG output requires resvg-py and Pillow. For exact font widths use Arial.
"""

import argparse
import csv
import io
import math
import os
import statistics
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reference"
OUT = ROOT / "build"
W, H = 880, 662
L, R, T, B = 121, 850, 52, 563
AX = "#151515"
TEXT = "#131313"
TEAL = ("#467E82", "#30686D", "#D3E5E5")
RED = ("#D55445", "#BA443A", "#FADED8")
GRAY = ("#82868F", "#666C76", "#BABDC4")


def num(v):
    return f"{v:.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def attrs(**kw):
    return " ".join(
        k.replace("_", "-") + "=" + quoteattr(num(v)) for k, v in kw.items() if v is not None
    )


def put(tag, **kw):
    art.append("<" + tag + " " + attrs(**kw) + "/>")


def begin(name):
    art.append('<g id="' + name + '">')


def end():
    art.append("</g>")


def text(x, y, s, size=27, anchor="middle", color=TEXT, weight=400, angle=None):
    tr = None if angle is None else f"rotate({angle},{num(x)},{num(y)})"
    a = attrs(
        x=x,
        y=y,
        font_family="Arial, Helvetica, sans-serif",
        font_size=size,
        text_anchor=anchor,
        fill=color,
        font_weight=weight,
        transform=tr,
    )
    art.append("<text " + a + ">" + escape(str(s)) + "</text>")


def line(x1, y1, x2, y2, c=AX, w=2.4, dash=None):
    put("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=c, stroke_width=w, stroke_dasharray=dash)


def dot(x, y, r, color, edge="white", lw=1.4):
    put("circle", cx=x, cy=y, r=r, fill=color, stroke=edge, stroke_width=lw)


def box(x, y, width, height, fill, edge="none", lw=0):
    put("rect", x=x, y=y, width=width, height=height, fill=fill, stroke=edge, stroke_width=lw)


def dataname(panel):
    return {"D": "Fig5D_runs", "E": "Fig5E_relative", "F": "Fig5F_paired"}[panel]


def data(panel):
    with (DATA / (dataname(panel) + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def yaxis(low, high, ticks, label):
    def y(v):
        return B - (v - low) * (B - T) / (high - low)

    begin("axes")
    put(
        "polyline",
        points=f"{L},{T} {L},{B} {R},{B}",
        fill="none",
        stroke=AX,
        stroke_width=2.9,
        stroke_linecap="square",
    )
    for v in ticks:
        line(L - 9, y(v), L, y(v), AX, 2.8)
        text(L - 16, y(v) + 9, ("%.1f" % v).replace("-", "−"), 26.5, "end")
    text(37, (T + B) * 0.5, label, 29.5, angle=-90)
    end()
    return y


def xtick(x, lab, size=28):
    line(x, B, x, B + 9, AX, 2.8)
    text(x, B + 48, lab, size)


def spread(ys, step=12.8):
    if not ys:
        return []
    xs = []
    for i, y in enumerate(ys):
        possible = [0.0]
        for j, x in enumerate(xs):
            if abs(ys[j] - y) < step:
                a = math.sqrt(max(0, step * step - (ys[j] - y) ** 2))
                possible.extend([x + a, x - a])
        xs.append(
            next(
                z
                for z in sorted(possible, key=lambda z: (abs(z), -z))
                if all(math.hypot(z - x, y - ys[j]) >= step - 1e-5 for j, x in enumerate(xs))
            )
        )
    mn, mx = min(xs), max(xs)
    return [x - 0.5 * (mn + mx) for x in xs]


def runtime_svg():
    """Render mean wall times and matched run-level observations for Figure 5D."""
    runs = sorted(data("D"), key=lambda row: int(row["run"]))
    if [int(row["run"]) for row in runs] != [1, 2, 3]:
        raise ValueError("Expected exactly three paired repetitions")
    pairs = [(float(row["plaintext_s"]), float(row["aby3_s"])) for row in runs]
    if any(not math.isfinite(t) or not 0 < t < 2.85 for row in pairs for t in row):
        raise ValueError("Check units or rescale the fixed paper axis.")
    if any(
        not math.isclose(b / a, float(row["slowdown"]), rel_tol=1e-9)
        for (a, b), row in zip(pairs, runs)
    ):
        raise ValueError("Run-level slowdown does not match the paired measurements")
    # This is the mean of within-run ratios, not the ratio of mean times.
    ratio = statistics.mean(b / a for a, b in pairs)
    left, right, base = 121, 850, 563
    centers = (300, 668)
    axis = "#151515"
    buf = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="88mm" height="66.2mm" '
        'viewBox="0 0 880 662" role="img" aria-labelledby="title desc">',
        '<title id="title">Runtime of one local A/B interaction</title>',
        '<desc id="desc">Bars show arithmetic means. Dots show three matched runs, '
        "ordered from left to right within each method. "
        f"The mean of the three SPU / ABY3 to plaintext runtime ratios is {ratio:.1f}×.</desc>",
        '<rect width="880" height="662" fill="white"/>',
    ]
    add = buf.append

    def y(v):
        return base - 153 * v

    def line(x1, y1, x2, y2, width=2.7, color=axis):
        add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}"/>'
        )

    def label(x, h, content, size=28, weight=400, anchor="middle", rotate=False):
        transform = f' transform="rotate(-90 {x} {h})"' if rotate else ""
        add(
            f'<text x="{x}" y="{h}" text-anchor="{anchor}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{axis}"{transform}>'
            f"{escape(content)}</text>"
        )

    add('<g id="methods">')
    palette = (("Plaintext", "#A6C9C9", "#356F73"), ("SPU / ABY3", "#F5B0A5", "#C9493D"))
    for i, ((method, fill, edge), x, samples) in enumerate(zip(palette, centers, zip(*pairs))):
        mu = statistics.mean(samples)
        top = y(mu)
        add(f'<g id="method_{i}">')
        add(
            f'<rect x="{x - 85}" y="{top:.4f}" width="170" height="{base - top:.4f}" '
            f'fill="{fill}" stroke="{edge}" stroke-width="2.8"/>'
        )
        for j, t in enumerate(samples):
            # The same left-to-right order preserves run pairing across the two bars.
            add(
                f'<circle cx="{x + (j - 1) * 39}" cy="{y(t):.4f}" r="9.2" '
                f'fill="white" stroke="{edge}" stroke-width="3.3"/>'
            )
        label(x, round(y(max(samples)) - 27, 3), f"{mu:.3f}", 28)
        label(x, base + 49, method, 28)
        add("</g>")
    add("</g>")
    add('<g id="axes">')
    line(left, 83, left, base, 2.9)
    line(left - 1.45, base, right, base, 2.9)
    for k in range(7):
        v = k / 2
        line(left - 9, y(v), left, y(v))
        label(left - 17, y(v) + 9, f"{v:.1f}", 26.5, anchor="end")
    for x in centers:
        line(x, base, x, base + 9)
    label(36, 323, "Runtime (s)", 29.5, rotate=True)
    add("</g>")
    add('<g id="mean_paired_slowdown">')
    add('<path d="M300 90 V72 H668 V90" fill="none" stroke="#242424" stroke-width="2.5"/>')
    label(484, 53, f"{ratio:.1f}×", 31, 700)
    add("</g>")
    add("</svg>")
    return "\n".join(buf) + "\n"


def plot_E():
    records = data("E")
    if len(records) != 32:
        raise ValueError("Expected 32 rows for E")
    y = yaxis(-0.46, 0.46, [i * 0.2 for i in [-2, -1, 0, 1, 2]], "Pearson r − baseline r")
    line(L + 1, y(0), R, y(0), "#787D80", 2.2, "9 7")
    text((L + R) / 2, y(0) - 13, "Other-donor mean", 23.7, "middle", "#62686B")
    for j, (palette, label) in enumerate([(TEAL, "A/B (σ = 0)"), (RED, "A/B (σ = 2)")]):
        x = 266 + 252 * j
        dot(x, 34, 9.1, palette[0], palette[1], 1)
        text(x + 22, 43, label, 26.5, "start")
    for g, (metric, lab) in enumerate(
        [("cell", "Single-cell profiles"), ("donor_mean", "Donor mean profiles")]
    ):
        center = (L + R) / 2 + (-182 if g == 0 else 182)
        xtick(center, lab)
        rr = [r for r in records if r["profile"] == metric]
        if len(rr) != 16:
            raise ValueError("Expected 16 values per profile type")
        for j, (cond, palette) in enumerate([("r0", TEAL), ("r2", RED)]):
            vals = sorted(float(r[cond]) - float(r["r_other_mean"]) for r in rr)
            if min(vals) <= -0.45 or max(vals) >= 0.45:
                raise ValueError("Check E score range or expand the axis")
            x = center + (-70 if j == 0 else 70)
            ys = list(map(y, vals))
            offsets = spread(ys, 18.5)
            begin(metric + "_" + cond)
            for xoff, yy in zip(offsets, ys):
                dot(x + xoff, yy, 8.15, palette[0], "white", 1.05)
            ym = y(statistics.mean(vals))
            line(x - 50, ym, x + 50, ym, "#FFFFFF", 4.75)
            line(x - 50, ym, x + 50, ym, "#202223", 3.2)
            end()


def plot_F():
    records = data("F")
    pairs = [(float(r["sigma0"]), float(r["sigma2"])) for r in records]
    if len(pairs) != 16 or not all(-0.5 <= v <= 1 for pair in pairs for v in pair):
        raise ValueError("Check the 16 paired F scores or expand the plotting axis")
    y = yaxis(-0.5, 1.05, [-0.5, 0, 0.5, 1], "Centered cosine similarity")
    line(L + 1, y(0), R, y(0), "#919699", 2.1, "9 7")
    points = []
    for j, palette in enumerate([TEAL, RED]):
        x = [327, 644][j]
        vals = [p[j] for p in pairs]
        inds = sorted(range(16), key=lambda k: vals[k])
        ys = [y(vals[k]) for k in inds]
        offsets = spread(ys, 17.5)
        coords = {k: (x + dx, yy) for k, dx, yy in zip(inds, offsets, ys)}
        points.append(coords)
        q1, med, q3 = statistics.quantiles(vals, n=4, method="inclusive")
        begin("summary_" + str(j))
        w = 69
        x = [205, 766][j]
        for a, b in [(min(vals), q1), (max(vals), q3)]:
            line(x, y(a), x, y(b), palette[1], 2.45)
            line(x - 24, y(a), x + 24, y(a), palette[1], 2.45)
        box(x - w / 2, y(q3), w, y(q1) - y(q3), palette[2], palette[1], 2.7)
        line(x - w / 2, y(med), x + w / 2, y(med), palette[1], 3.4)
        xtick([270, 701][j], "A/B (σ = 0)" if j == 0 else "A/B (σ = 2)")
        end()
    begin("paired_scores")
    for i in range(16):
        line(*points[0][i], *points[1][i], "#C1C6C7", 1.8)
    for j, palette in enumerate([TEAL, RED]):
        for i in range(16):
            dot(*points[j][i], 8.3, palette[0], "white", 1.4)
    end()


def profile_svg(panel):
    global art
    title, desc = {
        "E": (
            "Reconstruction relative to the mean expression of the other donors",
            "For each of 16 Lung donors the baseline Pearson correlation is subtracted from the correlation of the decoder. Colored dots show seven-seed averages. Short horizontal bars show means across donors. Positive values indicate better reconstruction than the baseline.",
        ),
        "F": (
            "Paired centered cosine similarity of donor mean profiles",
            "Lines connect the two seven-seed mean scores for each of 16 Lung donors. Boxes show the interquartile range and median. All 16 scores decrease. The horizontal dashed line marks zero.",
        ),
    }[panel]
    if panel == "F" and not all(float(r["sigma0"]) > float(r["sigma2"]) for r in data("F")):
        desc = desc.replace(" All 16 scores decrease.", "")
    art = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / 10:g}mm" height="{H / 10:g}mm" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
        '<title id="title">' + escape(title) + "</title>",
        '<desc id="desc">' + escape(desc) + "</desc>",
    ]
    box(0, 0, W, H, "white")
    {"E": plot_E, "F": plot_F}[panel]()
    art.append("</svg>")
    return chr(10).join(art) + chr(10)


def render(panel, raster, preview):
    content = runtime_svg() if panel == "D" else profile_svg(panel)
    OUT.mkdir(exist_ok=True, parents=True)
    svg = OUT / ("Fig5D_runtime.svg" if panel == "D" else dataname(panel) + ".svg")
    svg.write_text(content, encoding="utf-8", newline=chr(10))
    if raster or preview:
        import resvg_py
        from PIL import Image

        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        opts = {}
        if (fonts / "arial.ttf").is_file():
            opts = dict(
                skip_system_fonts=True,
                font_files=[str(fonts / f) for f in ("arial.ttf", "arialbd.ttf")],
            )
        buf = resvg_py.svg_to_bytes(
            svg_path=str(svg), dpi=600, background="white", font_family="Arial", **opts
        )
        im = Image.open(io.BytesIO(buf)).convert("RGB")
        if raster:
            im.save(svg.with_suffix(".png"), dpi=(600, 600))
        if preview:
            for width in [880, 560]:
                im.resize((width, round(H * width / W)), Image.Resampling.LANCZOS).save(
                    OUT / f"check_{panel}_{width}.png"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", choices=["D", "E", "F"])
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    DATA, OUT = args.data, args.out
    render(args.panel, args.png, args.preview)
