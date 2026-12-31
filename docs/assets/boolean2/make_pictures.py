#!/usr/bin/env python3
"""Writes the six pictures of docs/Boolean2.md as SVG, next to this file.

Hand-made pictures of one small example: A is a square with a square hole, B is
a four-sided shape whose top edge runs a hair below A's top edge. They are
drawn for clarity and are not output of the library.
"""
import os

OUT = os.path.dirname(os.path.abspath(__file__))
W, H = 1200, 620
BG = "#f6f5f1"
INK = "#1f2328"
GREY = "#57606a"
LIGHT = "#d0d4d9"
CA = "#1f6feb"  # input A
CB = "#d4670b"  # input B
CR = "#1a7f37"  # result
FONT = "DejaVu Sans, Liberation Sans, Arial, sans-serif"

S, OX, OY = 74.0, 30.0, 600.0


def X(x):
    return OX + x * S


def Y(y):
    return OY - y * S


# The example. B's top edge is a hair below A's top edge.
TOP_B = 5.92
A = [(1, 1), (7, 1), (7, 6), (1, 6)]
HOLE = [(2, 4), (2, 5), (3, 5), (3, 4)]
B = [(4, 3), (10, 2), (11, TOP_B), (5, TOP_B)]
X1 = (7, 2.5)  # A's right side with B's bottom edge
X2 = (7, TOP_B)  # A's right side with B's top edge
STRIPS = [1.0, 2.25, 3.5, 4.75, 6.0]


class Svg:
    def __init__(self, title):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
            "<defs>",
        ]
        for name, color in [("ink", INK), ("grey", GREY), ("res", CR), ("a", CA), ("b", CB)]:
            self.parts.append(
                f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="9" refY="5" '
                f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>'
            )
        self.parts.append("</defs>")
        self.parts.append(f'<rect width="{W}" height="{H}" fill="{BG}"/>')
        self.text(40, 54, title, size=32, weight="bold")

    def add(self, s):
        self.parts.append(s)

    def line(self, x0, y0, x1, y1, color=INK, width=3, dash=None, arrow=None, opacity=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#arr-{arrow})"' if arrow else ""
        self.add(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" opacity="{opacity}"{d}{m}/>'
        )

    def path(self, pts, color=INK, width=3, fill="none", dash=None, close=False, arrow=None,
             opacity=1, fill_opacity=1):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + (" Z" if close else "")
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#arr-{arrow})"' if arrow else ""
        self.add(
            f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="{fill}" '
            f'fill-opacity="{fill_opacity}" stroke-linejoin="round" stroke-linecap="round" '
            f'opacity="{opacity}"{ds}{m}/>'
        )

    def raw_path(self, d, color=INK, width=3, arrow=None, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#arr-{arrow})"' if arrow else ""
        self.add(f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none" '
                 f'stroke-linecap="round"{ds}{m}/>')

    def rect(self, x, y, w, h, color=INK, width=2, fill="none", dash=None, opacity=1, rx=0):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'stroke="{color}" stroke-width="{width}" fill="{fill}" opacity="{opacity}"{ds}/>'
        )

    def dot(self, x, y, r=7, color=INK, fill=None, width=2.5):
        f = color if fill is None else fill
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{f}" stroke="{color}" '
                 f'stroke-width="{width}"/>')

    def circle(self, x, y, r, color=INK, width=2.5, dash=None, fill="none", fill_opacity=1):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" '
                 f'fill-opacity="{fill_opacity}" stroke="{color}" stroke-width="{width}"{ds}/>')

    def text(self, x, y, s, size=24, color=INK, anchor="start", weight="normal", halo=True):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        h = (f' stroke="{BG}" stroke-width="6" stroke-linejoin="round" paint-order="stroke"'
             if halo else "")
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{h}>{s}</text>'
        )

    def save(self, name):
        self.parts.append("</svg>")
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join(self.parts) + "\n")


def px(pts):
    return [(X(x), Y(y)) for x, y in pts]


def draw_inputs(g, width=4, fill=True, opacity=1, labels=True):
    fa = 0.10 if fill else 0
    g.path(px(A), CA, width, fill=CA, fill_opacity=fa, close=True, opacity=opacity)
    g.path(px(HOLE), CA, width, fill=BG, close=True, opacity=opacity)
    g.path(px(B), CB, width, fill=CB, fill_opacity=fa, close=True, opacity=opacity)
    if labels:
        g.text(X(1.25), Y(1.3), "A", 30, CA, weight="bold")
        g.text(X(9.55), Y(3.1), "B", 30, CB, weight="bold")


def picture_grid():
    g = Svg("1. An integer copy of each vertex on a grid")
    draw_inputs(g)
    pts = sorted(A + HOLE + B)
    offsets = {
        (1, 1): (-26, 26), (1, 6): (-26, -10), (2, 4): (-24, 24), (2, 5): (-24, -10),
        (3, 4): (12, 24), (3, 5): (12, -10), (4, 3): (-30, 8), (5, TOP_B): (-6, 32),
        (7, 1): (10, 26), (7, 6): (2, -14), (10, 2): (10, 28), (11, TOP_B): (28, 8),
    }
    for i, p in enumerate(pts):
        color = CB if p in B else CA
        g.dot(X(p[0]), Y(p[1]), 7, color)
        dx, dy = offsets[p]
        g.text(X(p[0]) + dx, Y(p[1]) + dy, str(i), 22, INK, anchor="middle")
    g.text(X(7.3), Y(5.38), "B's top edge runs a hair", 21)
    g.text(X(7.3), Y(5.38) + 27, "below A's top edge.", 21)
    g.text(X(1), 588, "Points get ids in the order of x, then y.", 24)
    # The magnifier.
    cx, cy, cell = 1035, 282, 60
    g.rect(cx - 2 * cell, cy - 2 * cell, 4 * cell, 4 * cell, GREY, 2, fill="#ffffff")
    for k in range(-1, 2):
        g.line(cx + k * cell, cy - 2 * cell, cx + k * cell, cy + 2 * cell, LIGHT, 2)
        g.line(cx - 2 * cell, cy + k * cell, cx + 2 * cell, cy + k * cell, LIGHT, 2)
    for kx in range(-1, 2):
        for ky in range(-1, 2):
            g.dot(cx + kx * cell, cy + ky * cell, 3, GREY)
    # B's vertex 6 as its original double, with its two edges, and its integer
    # copy on the nearest grid point, at most half a step away.
    ox, oy = cx + 20, cy - 17
    g.line(ox, oy, ox + (cy - 2 * cell - oy) * -0.3425, cy - 2 * cell, CB, 4)
    g.line(ox, oy, cx + 2 * cell, oy + (cx + 2 * cell - ox) / 6.0, CB, 4)
    g.rect(cx - 8, cy - 8, 16, 16, INK, 2, fill=INK)
    g.dot(ox, oy, 7, CB, fill="#ffffff")
    g.circle(X(4), Y(3), 14, GREY, 2)
    g.text(cx, cy - 2 * cell - 42, "magnified very far: a step", 20, anchor="middle")
    g.text(cx, cy - 2 * cell - 16, "is about 1e-16 of the size", 20, anchor="middle")
    lx, ly = cx - 2 * cell + 2, cy + 2 * cell + 34
    g.rect(lx, ly - 15, 16, 16, INK, 2, fill=INK)
    g.text(lx + 28, ly, "integer copy, at most", 20)
    g.text(lx + 28, ly + 26, "half a step away,", 20)
    g.text(lx + 28, ly + 52, "used for decisions", 20)
    g.dot(lx + 8, ly + 91, 7, CB, fill="#ffffff")
    g.text(lx + 28, ly + 98, "output keeps the", 20)
    g.text(lx + 28, ly + 124, "original double", 20)
    g.save("boolean2-1-grid.svg")


def picture_crossings():
    g = Svg("3. Decide each pair of edges exactly")
    draw_inputs(g)
    for p in (X1, X2):
        g.circle(X(p[0]), Y(p[1]), 15, INK, 3, fill="#ffffff")
        g.dot(X(p[0]), Y(p[1]), 5, INK)
    g.text(X(7.35), Y(1.42), "A crossing is kept as", 21)
    g.text(X(7.35), Y(1.42) + 27, "its two edges, not as", 21)
    g.text(X(7.35), Y(1.42) + 54, "a rounded position.", 21)
    g.line(X(7.9), Y(1.75), X(7.22), Y(2.36), INK, 2.5, arrow="ink")
    g.text(X(1), 588, "Any pair, in any order, on any thread: the answers agree.", 24)
    # Panel: four signs.
    x0, y0 = 875, 90
    g.rect(x0, y0, 300, 290, GREY, 2, fill="#ffffff", rx=8)
    a, b = (x0 + 45, y0 + 150), (x0 + 255, y0 + 60)
    c, d = (x0 + 100, y0 + 35), (x0 + 205, y0 + 175)
    g.line(a[0], a[1], b[0], b[1], CA, 4)
    g.line(c[0], c[1], d[0], d[1], CB, 4)
    for p, name, dx, dy, col in [(a, "a", -6, 30, CA), (b, "b", 4, -14, CA),
                                 (c, "c", -22, 6, CB), (d, "d", 20, 14, CB)]:
        g.dot(p[0], p[1], 6, col)
        g.text(p[0] + dx, p[1] + dy, name, 22, col, anchor="middle", weight="bold", halo=False)
    g.text(x0 + 150, y0 + 216, "c, d on two sides of ab", 20, anchor="middle", halo=False)
    g.text(x0 + 150, y0 + 242, "a, b on two sides of cd", 20, anchor="middle", halo=False)
    g.text(x0 + 150, y0 + 274, "-> they cross", 21, anchor="middle", weight="bold", halo=False)
    # Panel: an end on an edge.
    y1 = y0 + 305
    g.rect(x0, y1, 300, 205, GREY, 2, fill="#ffffff", rx=8)
    a, b = (x0 + 45, y1 + 105), (x0 + 255, y1 + 55)
    c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    g.line(a[0], a[1], b[0], b[1], CA, 4)
    g.line(c[0], c[1], c[0] + 62, y1 + 16, CB, 4)
    g.dot(a[0], a[1], 6, CA)
    g.dot(b[0], b[1], 6, CA)
    g.dot(c[0], c[1], 7, CB)
    g.text(a[0] - 4, a[1] + 28, "a", 22, CA, anchor="middle", weight="bold", halo=False)
    g.text(b[0] + 6, b[1] + 28, "b", 22, CA, anchor="middle", weight="bold", halo=False)
    g.text(c[0] - 4, c[1] + 30, "c", 22, CB, anchor="middle", weight="bold", halo=False)
    g.text(x0 + 150, y1 + 160, "sign is 0: c is on ab", 20, anchor="middle", halo=False)
    g.text(x0 + 150, y1 + 190, "-> ab is cut at c", 21, anchor="middle", weight="bold", halo=False)
    g.save("boolean2-3-crossings.svg")


def picture_split():
    g = Svg("4. Cut each edge, then sort around each point")
    # Left: A's right side, laid flat.
    g.text(60, 120, "A's right side, laid flat, with the points found on it:", 24)
    xa, xb, y = 80, 720, 230
    t1, t2 = 0.30, 0.984
    xs = [xa, xa + (xb - xa) * t1, xa + (xb - xa) * t2, xb]
    g.line(xa, y, xb, y, CA, 5)
    names = ["8", "crossing 1", "crossing 2", "9"]
    for i, x in enumerate(xs):
        is_cross = i in (1, 2)
        if is_cross:
            g.circle(x, y, 13, INK, 3, fill="#ffffff")
            g.dot(x, y, 4, INK)
        else:
            g.dot(x, y, 8, CA)
    g.text(xs[0], y - 26, "8", 22, anchor="middle")
    g.text(xs[1], y - 26, "crossing 1", 22, anchor="middle")
    g.text(xs[2] - 16, y - 26, "crossing 2", 22, anchor="end")
    g.text(xs[3] + 8, y - 26, "9", 22, anchor="middle")
    g.text(xs[0], y + 44, "0", 22, GREY, anchor="middle")
    g.text(xs[1], y + 44, "3/10", 22, GREY, anchor="middle")
    g.text(xs[2] - 16, y + 44, "123/125", 22, GREY, anchor="end")
    g.text(xs[3] + 8, y + 44, "1", 22, GREY, anchor="middle")
    g.text(60, y + 100, "Places along the edge are fractions of integers,", 24)
    g.text(60, y + 132, "so they sort without rounding.", 24)
    # The pieces.
    yp = 462
    gap = 10
    g.text(60, yp - 44, "Cut at each point:", 24)
    g.line(xs[0], yp, xs[1] - gap, yp, CA, 5)
    g.line(xs[1] + gap, yp, xs[2] - gap, yp, CA, 5)
    g.line(xs[2] + 4, yp, xs[3] + 2, yp, CA, 5)
    g.text((xs[0] + xs[1]) / 2, yp + 38, "piece", 22, anchor="middle")
    g.text((xs[1] + xs[2]) / 2, yp + 38, "piece", 22, anchor="middle")
    g.text(xs[3] + 6, yp + 96, "a very short piece: step 6 deals with it", 22, anchor="end")
    g.line(xs[3] - 22, yp + 70, xs[3] - 2, yp + 14, INK, 2.5, arrow="ink")
    # Right: around crossing 1.
    cx, cy, r = 985, 320, 130
    g.rect(800, 90, 370, 500, GREY, 2, fill="#ffffff", rx=8)
    g.text(985, 130, "Around crossing 1", 24, anchor="middle")
    ends = [((r, -r / 6.0), CB, "1"), ((0, r * 0.9), CA, "2"), ((-r, r / 6.0), CB, "3"),
            ((0, -r * 0.9), CA, "4")]
    for (dx, dy), col, name in ends:
        g.line(cx, cy, cx + dx, cy - dy, col, 5)
        lx = cx + dx * 1.16
        ly = cy - dy * 1.16 + 9
        g.text(lx, ly, name, 26, INK, anchor="middle", weight="bold")
    g.circle(cx, cy, 13, INK, 3, fill="#ffffff")
    g.dot(cx, cy, 4, INK)
    # The turn arrow, counter-clockwise from just after straight down.
    rr = 62
    g.raw_path(f"M{cx + 14:.1f},{cy + rr:.1f} A{rr},{rr} 0 1 0 {cx - 14:.1f},{cy + rr:.1f}",
               INK, 2.5, arrow="ink")
    g.text(985, 520, "Pieces sorted counter-clockwise", 22, anchor="middle")
    g.text(985, 548, "by the exact sign of a turn.", 22, anchor="middle")
    g.save("boolean2-4-split.svg")


def picture_winding():
    g = Svg("5. Winding numbers, and a walk to each separate part")
    band = "#e3e6ea"
    # The strip of the hole's first point, in the order of x, then y.
    g.rect(X(0.15), Y(4.75), X(11.6) - X(0.15), Y(3.5) - Y(4.75), LIGHT, 0, fill=band)
    g.path(px(A), CA, 0, fill=CR, fill_opacity=0.10, close=True)
    g.path(px(B), CB, 0, fill=CR, fill_opacity=0.10, close=True)
    g.path(px(HOLE), CA, 0, fill=band, close=True)
    # Pieces that the union drops.
    dropped = [((7, 2.5), (7, TOP_B), CA), ((4, 3), (7, 2.5), CB), ((4, 3), (5, TOP_B), CB),
               ((5, TOP_B), (7, TOP_B), CB)]
    for p, q, col in dropped:
        g.line(X(p[0]), Y(p[1]), X(q[0]), Y(q[1]), col, 3, dash="3 9")
    outline = [(1, 1), (7, 1), X1, (10, 2), (11, TOP_B), X2, (7, 6), (1, 6)]
    g.path(px(outline), CR, 6, close=True)
    g.path(px(HOLE), CR, 6, close=True)
    for p, s in [((5.9, 1.3), "1"), ((5.9, 5.0), "2"), ((9.0, 2.75), "1"), ((2.5, 4.36), "0"),
                 ((9.6, 0.75), "0")]:
        g.text(X(p[0]), Y(p[1]), s, 34, INK, anchor="middle", weight="bold")
    # The walk to the hole's first point.
    level = 3.40
    g.path([(X(0.2), Y(level)), (X(1.88), Y(level)), (X(1.88), Y(3.90))], INK, 3.5, dash="10 7",
           arrow="ink")
    g.dot(X(2), Y(4), 8, INK)
    g.dot(X(1), Y(level), 6, INK, fill="#ffffff")
    g.text(X(0.55), Y(level) + 32, "0", 26, INK, anchor="middle", weight="bold")
    g.text(X(1.45), Y(level) + 32, "1", 26, INK, anchor="middle", weight="bold")
    g.text(X(1.2), Y(2.25), "The walk crosses one edge", 21)
    g.text(X(1.2), Y(2.25) + 27, "of A: the hole starts from 1.", 21)
    g.text(X(7.2), Y(3.98), "strip of the hole's first point", 20, GREY)
    # Legend.
    lx, ly = 905, 130
    g.line(lx, ly, lx + 50, ly, CR, 6)
    g.text(lx + 64, ly + 8, "kept for a union:", 21)
    g.text(lx + 64, ly + 35, "one filled side", 21)
    g.line(lx, ly + 83, lx + 50, ly + 83, CB, 3, dash="3 9")
    g.line(lx, ly + 97, lx + 50, ly + 97, CA, 3, dash="3 9")
    g.text(lx + 64, ly + 98, "dropped", 21)
    g.text(lx, ly + 170, "Crossing a piece", 21)
    g.text(lx, ly + 197, "changes the winding", 21)
    g.text(lx, ly + 224, "by its count (1 or -1).", 21)
    g.text(lx, ly + 278, "Pieces that connect", 21)
    g.text(lx, ly + 305, "pass it on from point", 21)
    g.text(lx, ly + 332, "to point. Only a", 21)
    g.text(lx, ly + 359, "separate part needs", 21)
    g.text(lx, ly + 386, "a walk.", 21)
    g.save("boolean2-5-winding.svg")


def picture_cleanup():
    g = Svg("6. Cleanup at the end: one snap pass")
    r = 62
    tint = "#57606a"

    def reach(cx, cy):
        g.circle(cx, cy, r, GREY, 2.5, dash="8 7", fill=tint, fill_opacity=0.10)

    def panel(x0, title, after):
        g.rect(x0, 84, 500, 430, GREY, 2, fill="#ffffff", rx=8)
        g.text(x0 + 250, 118, title, 23, anchor="middle", halo=False)
        # Above: a vertex near an earlier vertex.
        cx, cy = x0 + 250, 232
        vx, vy = cx, cy - 40  # A's corner, above the crossing
        left, right = (x0 + 16, vy), (x0 + 484, cy)
        if not after:
            reach(cx, cy)
            g.path([left, (vx, vy), (cx, cy), right], CR, 6)
            g.dot(vx, vy, 8, CR)
            g.dot(cx, cy, 8, CR)
            g.text(vx - 76, vy - 16, "corner of A", 20, anchor="end", halo=False)
            g.text(cx + 72, cy + 30, "crossing", 20, halo=False)
            g.text(cx + 72, cy - 34, "cleanup length", 20, GREY, halo=False)
        else:
            g.path([left, (vx, vy), (cx, cy)], GREY, 3, dash="4 8")
            g.path([left, (cx, cy), right], CR, 6)
            g.dot(cx, cy, 8, CR)
            g.dot(vx, vy, 7, GREY, fill="#ffffff")
            g.text(cx + 16, cy - 26, "the corner becomes", 20, halo=False)
            g.text(cx + 16, cy + 32, "the crossing", 20, halo=False)
        g.line(x0 + 30, 318, x0 + 470, 318, LIGHT, 2)
        # Below: an edge near a vertex of another contour.
        ax, ay = x0 + 250, 420
        ey = ay - 30  # the edge passes this far above the vertex
        if not after:
            reach(ax, ay)
            g.line(x0 + 16, ey, x0 + 484, ey, CR, 6)
        else:
            g.line(x0 + 16, ey, x0 + 484, ey, GREY, 3, dash="4 8")
            g.path([(x0 + 16, ey), (ax, ay), (x0 + 484, ey)], CR, 6)
        g.path([(ax - 62, ay + 78), (ax, ay), (ax + 62, ay + 78)], CR, 6)
        g.dot(ax, ay, 8, CR)
        if not after:
            g.text(x0 + 24, ey + 48, "an edge passes", 20, halo=False)
            g.text(x0 + 24, ey + 74, "near a vertex", 20, halo=False)
        else:
            g.text(x0 + 24, ey + 58, "the edge is bent", 20, halo=False)
            g.text(x0 + 24, ey + 84, "through it", 20, halo=False)

    panel(40, "exact result, zoomed far in", False)
    panel(660, "after the cleanup", True)
    g.line(556, 290, 644, 290, INK, 4, arrow="ink")
    g.text(600, 268, "snap", 24, anchor="middle")
    g.text(40, 556, "Cleanup length = 1e-12 x the largest coordinate. Then the result is arranged once more.",
           23)
    g.text(40, 590, "Nothing further than two lengths from the exact boundary changes.", 23)
    g.save("boolean2-6-cleanup.svg")


def picture_strips():
    g = Svg("2. Strips find the pairs worth testing")
    hot = 1  # the strip whose boxes are drawn
    for i in range(4):
        fill = "#dde1e6" if i == hot else ("#eceef0" if i % 2 == 0 else BG)
        g.rect(X(0.15), Y(STRIPS[i + 1]), X(11.6) - X(0.15), Y(STRIPS[i]) - Y(STRIPS[i + 1]),
               LIGHT, 0, fill=fill)
    for s in STRIPS:
        g.line(X(0.15), Y(s), X(11.6), Y(s), LIGHT, 2)
    m = 0.09

    def box(i, xa, xb, col, strong=True):
        y0, y1 = STRIPS[i], STRIPS[i + 1]
        dash = "" if strong else ' stroke-dasharray="5 5"'
        g.add(f'<rect x="{X(xa - m):.1f}" y="{Y(y1) + 4:.1f}" width="{X(xb + m) - X(xa - m):.1f}" '
              f'height="{Y(y0) - Y(y1) - 8:.1f}" fill="{col}" fill-opacity="{0.22 if strong else 0.10}" '
              f'stroke="{INK if strong else GREY}" stroke-width="{3 if strong else 2}"{dash}/>')

    def left_edge(y):  # B's left edge
        return 4 + (y - 3) / (TOP_B - 3)

    def right_edge(y):  # B's right edge
        return 10 + (y - 2) / (TOP_B - 2)

    y0, y1 = STRIPS[hot], STRIPS[hot + 1]
    box(hot, 1, 1, CA)
    box(hot, 4, 4 + (3 - y0) * 6, CB)
    box(hot, 4, left_edge(y1), CB)
    box(hot, 7, 7, CA)
    box(hot, right_edge(y0), right_edge(y1), CB)
    # The narrow boxes of B's left edge in the strips above.
    box(2, left_edge(STRIPS[2]), left_edge(STRIPS[3]), CB, strong=False)
    box(3, left_edge(STRIPS[3]), left_edge(TOP_B), CB, strong=False)
    g.path(px(A), CA, 3.5, close=True)
    g.path(px(HOLE), CA, 3.5, close=True)
    g.path(px(B), CB, 3.5, close=True)
    # Labels.
    g.text(X(7.45), Y(1.5), "These boxes overlap:", 21)
    g.text(X(7.45), Y(1.5) + 27, "step 3 tests this pair.", 21)
    g.line(X(7.8), Y(1.82), X(7.25), Y(2.33), INK, 2.5, arrow="ink")
    g.text(X(1.3), Y(1.5), "Far from the others in x:", 21)
    g.text(X(1.3), Y(1.5) + 27, "never tested against them.", 21)
    g.line(X(1.6), Y(1.82), X(1.17), Y(2.33), INK, 2.5, arrow="ink")
    g.text(X(3.2), 118, "A steep edge has a narrow box in each strip.", 21)
    g.line(X(4.55), 126, X(4.72), Y(6) + 2, INK, 2.5, arrow="ink")
    g.text(X(1.35), Y(3.0), "one strip and", 20, GREY)
    g.text(X(1.35), Y(3.0) + 25, "its boxes", 20, GREY)
    g.text(X(0.2), 588, "Each strip sorts its boxes by x. Threads share the strips.", 24)
    # Inset: an overfull strip is halved.
    x0, yy = 905, 90
    g.rect(x0, yy, 270, 420, GREY, 2, fill="#ffffff", rx=8)
    g.text(x0 + 135, yy + 34, "A strip with a deep", 21, anchor="middle", halo=False)
    g.text(x0 + 135, yy + 60, "stack of boxes", 21, anchor="middle", halo=False)
    top, hgt = yy + 80, 120
    g.rect(x0 + 20, top, 230, hgt, LIGHT, 2, fill="#e3e6ea")
    for k in range(8):
        yb = top + 12 + k * 13.5
        g.line(x0 + 32 + (k % 3) * 8, yb, x0 + 238 - (k % 2) * 10, yb, INK, 3)
    g.line(x0 + 120, top + hgt + 8, x0 + 120, top + hgt + 44, INK, 3, arrow="ink")
    g.text(x0 + 136, top + hgt + 34, "is cut", 21, halo=False)
    top2 = top + hgt + 54
    for j in range(4):
        g.rect(x0 + 20, top2 + j * 30, 230, 30, LIGHT, 2, fill="#e3e6ea" if j % 2 == 0 else "#ffffff")
    for k in range(8):
        yb = top2 + 8 + k * 15
        g.line(x0 + 32 + (k % 3) * 8, yb, x0 + 238 - (k % 2) * 10, yb, INK, 3)
    g.text(x0 + 135, top2 + 152, "until the stack is low.", 21, anchor="middle", halo=False)
    g.save("boolean2-2-strips.svg")


if __name__ == "__main__":
    picture_grid()
    picture_crossings()
    picture_split()
    picture_winding()
    picture_cleanup()
    picture_strips()
    print("wrote 6 svg files to", OUT)
