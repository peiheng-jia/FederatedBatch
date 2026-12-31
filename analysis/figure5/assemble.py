"""Assemble the six FederatedBatch Figure 5 SVG panels into a vector PDF.

Install reportlab==4.4.9 for this optional step. Supply a folder containing
Arial regular and bold with --fonts if they are outside standard locations.
The renderer handles only the SVG elements and transforms in these six files.
"""

import argparse
import os
import re
from pathlib import Path
from xml.etree import ElementTree as ET

from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
PANELS = (
    ("Fig5A_membership.svg", "Membership inference attack"),
    ("Fig5B_reconstruction.svg", "Gene-expression reconstruction"),
    ("Fig5C_accounting.svg", "Differential privacy accounting"),
    ("Fig5D_runtime.svg", "Secure computation feasibility"),
    ("Fig5E_relative.svg", "Reconstruction relative to baseline"),
    ("Fig5F_paired.svg", "Donor mean profile similarity"),
)
NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[Ee][-+]?\d+)?"
RECT = ("x", "y", "width", "height")


def register_fonts(directory):
    folders = [
        Path.home() / ".local/share/fonts",
        Path.home() / ".fonts",
        Path("/usr/share/fonts/truetype/msttcorefonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
    ]
    if "WINDIR" in os.environ:
        folders.insert(0, Path(os.environ["WINDIR"]) / "Fonts")
    if directory:
        folders = [directory]
    for folder in folders:
        if not folder.is_dir():
            continue
        files = {p.name.lower(): p for p in folder.iterdir() if p.is_file()}
        regular = files.get("arial.ttf")
        bold = (
            files.get("arialbd.ttf") or files.get("arial bold.ttf") or files.get("arial_bold.ttf")
        )
        if regular and bold:
            pdfmetrics.registerFont(TTFont("AR", str(regular)))
            pdfmetrics.registerFont(TTFont("ARB", str(bold)))
            return
    raise FileNotFoundError("Use --fonts DIR with arial.ttf and arialbd.ttf (or Arial Bold.ttf).")


def numbers(value):
    return [float(v) for v in re.findall(NUMBER, value)]


def tag(node):
    return node.tag.split("}")[-1]


def svg_path(canvas, d):
    """Read the absolute move, line and cubic Bézier paths in the panel exports."""
    path = canvas.beginPath()
    tokens = iter(re.findall(NUMBER + r"|[A-Za-z]", d))
    op = None
    x = y = 0.0
    for token in tokens:
        if token.isalpha():
            op = token
            if op == "Z":
                path.close()
                op = None
                continue
            token = next(tokens)
        v = float(token)
        if op == "M":
            x, y = v, float(next(tokens))
            path.moveTo(x, y)
            op = "L"
        elif op == "C":
            coords = [v] + [float(next(tokens)) for _ in range(5)]
            x, y = coords[-2:]
            path.curveTo(*coords)
        elif op in ("L", "H", "V"):
            if op == "L":
                x, y = v, float(next(tokens))
            elif op == "H":
                x = v
            else:
                y = v
            path.lineTo(x, y)
        else:
            raise ValueError(f"Unsupported SVG path command {op!r}")
    return path


def label(canvas, text, font, size, x, y, anchor="start"):
    canvas.saveState()
    canvas.translate(x, y)
    canvas.scale(1, -1)
    canvas.setFont(font, size)
    fraction = {"middle": 0.5, "end": 1, "start": 0}[anchor]
    canvas.drawString(-fraction * pdfmetrics.stringWidth(text, font, size), 0, text)
    canvas.restoreState()


def transform(canvas, value):
    args = numbers(value)
    if value.startswith("matrix"):
        canvas.transform(*args)
    elif value.startswith("translate"):
        canvas.translate(*args)
    elif value.startswith("rotate"):
        angle, x, y = args
        canvas.translate(x, y)
        canvas.rotate(angle)
        canvas.translate(-x, -y)
    else:
        raise ValueError(f"Unsupported transform {value!r}")


def paint(canvas, node, clips, letter):
    kind = tag(node)
    if kind in ("defs", "title", "desc"):
        return
    attrs = node.attrib

    def val(key, default=0):
        return float(attrs.get(key, default))

    canvas.saveState()
    if "transform" in attrs:
        transform(canvas, attrs["transform"])
    if "clip-path" in attrs:
        clip = canvas.beginPath()
        clip.rect(*clips[attrs["clip-path"][5:-1]])
        canvas.clipPath(clip, stroke=0, fill=0)
    fill, stroke = attrs.get("fill", "#000000"), attrs.get("stroke", "none")
    solid, edge = int(fill != "none"), int(stroke != "none")
    if solid:
        canvas.setFillColor(HexColor(fill) if fill.startswith("#") else fill)
    if edge:
        canvas.setStrokeColor(HexColor(stroke) if stroke.startswith("#") else stroke)
    if "opacity" in attrs:
        canvas.setFillAlpha(val("opacity"))
        canvas.setStrokeAlpha(val("opacity"))
    canvas.setLineWidth(val("stroke-width", 1))
    canvas.setLineCap({"butt": 0, "round": 1, "square": 2}[attrs.get("stroke-linecap", "butt")])
    canvas.setLineJoin({"miter": 0, "round": 1, "bevel": 2}[attrs.get("stroke-linejoin", "miter")])
    if "stroke-dasharray" in attrs:
        canvas.setDash(numbers(attrs["stroke-dasharray"]))
    if kind in ("g", "svg"):
        for child in node:
            paint(canvas, child, clips, letter)
    elif kind == "text":
        face = "ARB" if attrs.get("font-weight") in ("700", "bold") else "AR"
        text = "".join(node.itertext()).replace("RemoteA/B", "Remote A/B")
        # Lift the six three-decimal labels above the boxplots in panel B.
        if letter == "B" and re.fullmatch(r"\d\.\d{3}", text):
            canvas.translate(3.3, -1.2)
        label(
            canvas,
            text,
            face,
            val("font-size"),
            val("x"),
            val("y"),
            attrs.get("text-anchor", "start"),
        )
    elif kind == "line":
        if edge:
            canvas.line(val("x1"), val("y1"), val("x2"), val("y2"))
    elif kind == "rect":
        # The PDF page already supplies the white background for panels D–F.
        if fill != "white" or val("width") < 800:
            canvas.rect(*(val(k) for k in RECT), stroke=edge, fill=solid)
    elif kind == "circle":
        canvas.circle(val("cx"), val("cy"), val("r"), stroke=edge, fill=solid)
    elif kind == "path":
        canvas.drawPath(svg_path(canvas, attrs["d"]), stroke=edge, fill=solid)
    elif kind == "polyline":
        coords = numbers(attrs["points"])
        path = canvas.beginPath()
        path.moveTo(*coords[:2])
        for i in range(2, len(coords), 2):
            path.lineTo(*coords[i : i + 2])
        canvas.drawPath(path, stroke=edge, fill=solid)
    else:
        raise ValueError(f"Unsupported SVG element {kind!r}")
    canvas.restoreState()


def assemble(panels, out, fonts=None):
    if out.suffix.lower() != ".pdf":
        raise ValueError("--out must be a PDF filename")
    register_fonts(fonts)
    out.parent.mkdir(exist_ok=True, parents=True)
    height = 601
    canvas = Canvas(
        str(out),
        pagesize=(180 * mm, height),
        pageCompression=1,
        invariant=1,
        initialFontName="AR",
        initialFontSize=8,
    )
    canvas.setTitle("Figure 5. Privacy evaluation and secure computation feasibility")
    canvas.setAuthor("FederatedBatch")
    canvas.setSubject(
        "Membership inference, reconstruction, privacy accounting, "
        "computation time and donor analyses"
    )
    canvas.setCreator("Vector figure assembly")
    canvas.translate(0, height)
    canvas.scale(1, -1)
    for i, (filename, title) in enumerate(PANELS):
        letter = "ABCDEF"[i]
        row, col = divmod(i, 2)
        left = (3.4, 260.3)[col]
        y = (13.7, 215.8, 412.7)[row]
        top = (21, 222, 421)[row] + (1.6 if letter in "BD" else 0)
        root = ET.parse(panels / filename).getroot()
        vx, vy, width, _ = numbers(root.attrib["viewBox"])
        scale = 246.6 / width
        clips = {
            c.attrib["id"]: tuple(float(c[0].attrib[key]) for key in RECT)
            for c in root.iter()
            if tag(c) == "clipPath"
        }
        canvas.saveState()
        canvas.setFillColorRGB(0.07, 0.07, 0.07)
        label(canvas, letter, "ARB", 10.6, left + 1.7, y)
        label(canvas, title, "ARB", 8.95, left + 16.5, y)
        canvas.translate(left, top)
        canvas.scale(scale, scale)
        canvas.translate(-vx, -vy)
        paint(canvas, root, clips, letter)
        canvas.restoreState()
    canvas.showPage()
    canvas.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panels",
        type=Path,
        default=ROOT / "expected",
        help="directory containing all six panel SVGs",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "build" / "Figure5.pdf", help="output PDF file"
    )
    parser.add_argument("--fonts", type=Path, help="directory with Arial regular and bold")
    args = parser.parse_args()
    assemble(args.panels, args.out, args.fonts)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
