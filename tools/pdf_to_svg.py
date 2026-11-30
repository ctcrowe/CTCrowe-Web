"""Convert the 1603 Parker St floor plan PDF into an SVG in real-world feet.

Usage (needs PyMuPDF: `pip install pymupdf`):
    python tools/pdf_to_svg.py path/to/1603ParkerSt.pdf house/1603-parker-existing.svg

How it works
- Every vector path in the PDF is copied into the SVG in its original draw order,
  so white wall fills still mask the lines they masked in the PDF.
- Coordinates are converted from PDF points to feet. The sheet says 1/8" = 1'-0"
  (9 pt per foot), but it was printed at 10/11 size: every dimension string
  (47', 50', 25', 13', 12') measures 90/11 = 8.1818 pt per foot. FT_PER_PT uses that.
- The origin (0, 0) is the house's northwest corner, the start of the 47'-0"
  and 25'-0" dimensions. x increases east, y increases south (SVG convention).
- Each path gets a layer class from its stroke color and weight:
    plan-heavy / plan-medium / plan-fine / plan-light  (gray line work)
    site        (blue: property lines, garage, shed)
    notes       (black: dimensions, leaders, text)
    fill        (white wall fills and masks)
- The sheet border, title ("1 FLOOR PLAN") and scale note are dropped.
"""
import sys
from xml.sax.saxutils import escape

import pymupdf

FT_PER_PT = 11 / 90           # measured: 90/11 PDF points per foot
ORIGIN_PT = (281.45, 283.23)  # house NW corner = start of the 47' and 25' dimensions
DECIMALS = 3                  # 0.001 ft = 1/83 inch

TITLE_TEXT = {"1", " ", "FLOOR PLAN", 'SCALE 1/8" = 1\'-0"'}


def ft(x, y):
    return (round((x - ORIGIN_PT[0]) * FT_PER_PT, DECIMALS),
            round((y - ORIGIN_PT[1]) * FT_PER_PT, DECIMALS))


def num(v):
    s = f"{v:.{DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def rgb(c):
    if not c:
        return "none"
    r, g, b = (round(v * 255) for v in c)
    return f"#{r:02x}{g:02x}{b:02x}"


def is_excluded(d):
    r = d["rect"]
    color = tuple(round(v, 2) for v in (d.get("color") or ()))
    # Sheet border: heavy black lines running along the page edges (x 55.6/1168.4, y 36/756).
    if color == (0.0, 0.0, 0.0) and max(r.width, r.height) > 700:
        return True
    # Title block (bottom left, below the PARKER STREET label): bar, divider line.
    if r.y0 > 630 and r.x1 < 600:
        return True
    return False


def layer_for(d):
    if d["type"] == "f":
        fill = tuple(round(v, 2) for v in (d.get("fill") or ()))
        return "fill" if fill == (1.0, 1.0, 1.0) else "notes"
    color = tuple(round(v, 2) for v in (d.get("color") or ()))
    w = round(d.get("width") or 0, 2)
    if color == (0.0, 0.0, 0.5):
        return "site"
    if color == (0.0, 0.0, 0.0):
        return "notes"
    if color == (0.75, 0.75, 0.75):
        return "plan-light"
    if w >= 1.0:
        return "plan-heavy"
    if w >= 0.6:
        return "plan-medium"
    return "plan-fine"


def path_data(items):
    parts, cur = [], None
    for it in items:
        kind = it[0]
        if kind == "l":
            a, b = ft(*it[1]), ft(*it[2])
            if cur != a:
                parts.append(f"M{num(a[0])} {num(a[1])}")
            parts.append(f"L{num(b[0])} {num(b[1])}")
            cur = b
        elif kind == "re":
            r = it[1]
            (x0, y0), (x1, y1) = ft(r.x0, r.y0), ft(r.x1, r.y1)
            parts.append(f"M{num(x0)} {num(y0)}H{num(x1)}V{num(y1)}H{num(x0)}Z")
            cur = None
        elif kind == "c":
            a, c1, c2, b = (ft(*p) for p in it[1:5])
            if cur != a:
                parts.append(f"M{num(a[0])} {num(a[1])}")
            parts.append("C" + " ".join(f"{num(p[0])} {num(p[1])}" for p in (c1, c2, b)))
            cur = b
        elif kind == "qu":
            q = it[1]
            pts = [ft(p.x, p.y) for p in (q.ul, q.ur, q.lr, q.ll)]
            parts.append("M" + "L".join(f"{num(x)} {num(y)}" for x, y in pts) + "Z")
            cur = None
    return "".join(parts)


def style_key(d):
    layer = layer_for(d)
    if d["type"] == "f":
        return (layer, "f", rgb(d.get("fill")), None, d.get("closePath"))
    return (layer, d["type"], rgb(d.get("color")), round((d.get("width") or 0) * FT_PER_PT, 4),
            rgb(d.get("fill")) if "f" in d["type"] else "none")


def path_attrs(key):
    layer, kind, color, width, fill = key
    if kind == "f":
        return f'class="{layer}" fill="{color}" stroke="none"'
    return (f'class="{layer}" fill="{fill}" stroke="{color}" stroke-width="{num(width) if width >= 0.001 else "0.001"}"')


def convert(pdf_path, svg_path):
    page = pymupdf.open(pdf_path)[0]
    drawings = [d for d in page.get_drawings() if not is_excluded(d)]

    # Merge runs of consecutive paths with identical style (keeps draw order).
    runs = []
    for d in drawings:
        key = style_key(d)
        data = path_data(d["items"])
        if not data:
            continue
        if runs and runs[-1][0] == key:
            runs[-1][1].append(data)
        else:
            runs.append((key, [data]))

    texts = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"] in TITLE_TEXT and span["bbox"][1] > 630:
                    continue
                if not span["text"].strip():
                    continue
                x, y = ft(*span["origin"])
                dx, dy = line["dir"]
                size = span["size"] * FT_PER_PT
                italic = ' font-style="italic"' if span["flags"] & 2 else ""
                rot = "" if (dx, dy) == (1.0, 0.0) else f' transform="rotate(-90 {num(x)} {num(y)})"'
                texts.append(f'<text x="{num(x)}" y="{num(y)}" font-size="{num(size)}"{italic}{rot}>'
                             f'{escape(span["text"].strip())}</text>')

    # Content bounds in feet, with a small margin.
    xs, ys = [], []
    for d in drawings:
        r = d["rect"]
        for x, y in (ft(r.x0, r.y0), ft(r.x1, r.y1)):
            xs.append(x); ys.append(y)
    margin = 4
    minx, miny = min(xs) - margin, min(ys) - margin
    w, h = max(xs) - min(xs) + 2 * margin, max(ys) - min(ys) + 2 * margin

    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{num(minx)} {num(miny)} {num(w)} {num(h)}"'
        ' data-units="ft" data-origin="house NW corner" data-source="1603ParkerSt.pdf"'
        ' stroke-linecap="round" stroke-linejoin="round">',
        '  <title>1603 Parker St, existing floor plan</title>',
        '  <desc>Generated by tools/pdf_to_svg.py. Units are feet; origin is the house NW corner; '
        'x east, y south.</desc>',
        '  <g id="drawing">',
    ]
    for key, datas in runs:
        out.append(f'    <path {path_attrs(key)} d="{"".join(datas)}"/>')
    out.append('  </g>')
    out.append('  <g id="labels" class="notes" fill="#000" '
               'font-family="\'Arial Narrow\', Arial, sans-serif">')
    out += [f"    {t}" for t in texts]
    out.append('  </g>')
    out.append('</svg>')

    with open(svg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {svg_path}: {len(drawings)} paths in {len(runs)} runs, {len(texts)} labels, "
          f"viewBox {num(minx)} {num(miny)} {num(w)} {num(h)} ft")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], sys.argv[2])
