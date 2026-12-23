#!/usr/bin/env python3
"""Paints "The Cat Clearly Did Not Knock Over That Mug" -> entry.png

Offline authoring tool (Pillow + numpy).  The competition entrypoint, main.py,
only copies the PNG this script bakes, so the shipped run stays pure stdlib and
byte-identical.

The painting is assembled as masks (rasterised with ImageDraw at 2x) composited
into a float32 RGB buffer with gradients, procedural fur/wood texture and a
directional light model, then downscaled to 1024x1024 with LANCZOS.

    python3 tools/render.py
"""

from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- canvas ----

OUT_PX = 1024          # delivered size
SS = 2                 # supersample factor
S = OUT_PX * SS        # working size
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# working coordinates are expressed in 1024-space and scaled on rasterise
YY, XX = (np.mgrid[0:S, 0:S].astype(np.float32) + 0.5) / SS

LIGHT = (0.62, -0.78)   # key light direction (from upper right)


def hx(s: str) -> np.ndarray:
    s = s.lstrip("#")
    return np.array([int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


# ------------------------------------------------------------- rasterise ----

def rasterize(fn, blur: float = 0.0) -> np.ndarray:
    """Run `fn(draw)` on a fresh mask and return it as float32 0..1."""
    img = Image.new("L", (S, S), 0)
    fn(ImageDraw.Draw(img))
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur * SS))
    return np.asarray(img, dtype=np.float32) / 255.0


def sp(pts):
    return [(float(x) * SS, float(y) * SS) for x, y in pts]


def ell_pts(cx, cy, rx, ry, ang=0.0, n=256):
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    out = []
    for i in range(n):
        t = 2.0 * math.pi * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        out.append((cx + x * ca - y * sa, cy + x * sa + y * ca))
    return out


def m_ellipse(cx, cy, rx, ry, ang=0.0, blur=0.0):
    return rasterize(lambda d: d.polygon(sp(ell_pts(cx, cy, rx, ry, ang)), fill=255), blur)


def m_poly(pts, blur=0.0):
    return rasterize(lambda d: d.polygon(sp(pts), fill=255), blur)


def m_path(pts, width, blur=0.0, caps=True):
    def go(d):
        d.line(sp(pts), fill=255, width=max(1, int(width * SS)), joint="curve")
        if caps:
            r = width / 2.0
            for x, y in (pts[0], pts[-1]):
                d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=255)
    return rasterize(go, blur)


def spline(pts, n=24, closed=False):
    """Catmull-Rom through `pts`; `n` samples per segment."""
    p = list(pts)
    if closed:
        ctrl = [p[-1]] + p + [p[0], p[1]]
    else:
        ctrl = [p[0]] + p + [p[-1]]
    out = []
    for i in range(len(ctrl) - 3):
        p0, p1, p2, p3 = ctrl[i:i + 4]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append((
                0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t
                       + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
                0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t
                       + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
            ))
    if not closed:
        out.append(p[-1])
    return out


def taper(pts, w0, w1, power=1.0):
    """Polygon outline of a stroke along `pts` tapering from w0 to w1."""
    n = len(pts)
    left, right = [], []
    for i, (x, y) in enumerate(pts):
        a = pts[max(0, i - 1)]
        b = pts[min(n - 1, i + 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln, dx / ln
        t = (i / (n - 1)) ** power if n > 1 else 0.0
        w = (w0 + (w1 - w0) * t) / 2.0
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    return left + right[::-1]


def m_taper(pts, w0, w1, blur=0.0, power=1.0):
    return m_poly(taper(pts, w0, w1, power), blur)


# -------------------------------------------------------------- blending ----

def _alpha(m, a):
    return np.clip(m * a, 0.0, 1.0)[..., None]


def paint(cv, m, color, a=1.0):
    al = _alpha(m, a)
    return cv * (1.0 - al) + color * al


def mul(cv, m, color, a=1.0):
    al = _alpha(m, a)
    return cv * (1.0 - al) + cv * color * al


def screen(cv, m, color, a=1.0):
    al = _alpha(m, a)
    return cv * (1.0 - al) + (1.0 - (1.0 - cv) * (1.0 - color)) * al


def blur_arr(a, r):
    img = Image.fromarray(np.clip(a * 255.0, 0, 255).astype(np.uint8), "L")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(r * SS)), np.float32) / 255.0


# ----------------------------------------------------------------- fields ----

def vgrad(y0, y1, c0, c1):
    t = np.clip((YY - y0) / float(y1 - y0), 0.0, 1.0)[..., None]
    return c0 * (1.0 - t) + c1 * t


def hgrad(x0, x1, c0, c1):
    t = np.clip((XX - x0) / float(x1 - x0), 0.0, 1.0)[..., None]
    return c0 * (1.0 - t) + c1 * t


def radial(cx, cy, r, soft=1.0):
    d = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2) / float(r)
    return np.clip(1.0 - d ** soft, 0.0, 1.0)


def fbm(seed, base=6, octaves=5, persistence=0.52, aniso=(1.0, 1.0)):
    rng = np.random.default_rng(seed)
    acc = np.zeros((S, S), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        c = base * (2 ** o)
        h = max(2, int(round(c / aniso[0])))
        w = max(2, int(round(c / aniso[1])))
        a = (rng.random((h, w)) * 255).astype(np.uint8)
        im = Image.fromarray(a, "L").resize((S, S), Image.BICUBIC)
        acc += amp * (np.asarray(im, np.float32) / 255.0)
        tot += amp
        amp *= persistence
    return acc / tot


def shade_field(mask, light=LIGHT, soft=30.0):
    """+1 on the lit rim, -1 on the shadow rim, ~0 deep inside the form."""
    b = blur_arr(mask, soft)
    gy, gx = np.gradient(b)
    lit = -(gx * light[0] + gy * light[1])
    m = float(np.abs(lit).max()) or 1.0
    return np.clip(lit / (m * 0.42), -1.0, 1.0)


def volume(cv, mask, lightc, darkc, kl=0.55, kd=0.5, soft=30.0, light=LIGHT):
    f = shade_field(mask, light, soft)
    cv = screen(cv, np.clip(f, 0, 1) * mask, lightc, kl)
    cv = mul(cv, np.clip(-f, 0, 1) * mask, darkc, kd)
    return cv


# ----------------------------------------------------------------- palette --

WALL_DK = hx("#4E2718")
WALL_LT = hx("#C98A50")
GLOW = hx("#FFF4D6")
WOOD_DK = hx("#7A4826")
WOOD_LT = hx("#D59C5C")
WOOD_EDGE = hx("#F2C488")
FRONT_DK = hx("#24130D")

FUR = hx("#E07C28")
FUR_LT = hx("#FFCE86")
FUR_DK = hx("#7C3610")
FUR_STRIPE = hx("#98430F")
CREAM = hx("#FFF3E0")
CREAM_DK = hx("#B98F66")
RIM = hx("#FFE3AE")

EYE_OUT = hx("#2A4718")
EYE_MID = hx("#93C84C")
EYE_IN = hx("#E8F7AC")
EYE_LINE = hx("#36190B")
PUPIL = hx("#120B10")
NOSE = hx("#E2928A")
PINK = hx("#DE8E80")

MUG = hx("#F6C63C")
MUG_LT = hx("#FFF0AC")
MUG_DK = hx("#A06712")
GLAZE = hx("#FFF9E8")

COF_DK = hx("#33190C")
COF_MD = hx("#5A2E14")
COF_LT = hx("#9A5A26")
COF_SPEC = hx("#FFE2B0")


# ------------------------------------------------------------- the scene ----

# counter geometry
COUNTER_BACK = 672.0
COUNTER_EDGE = 884.0
EDGE_BOT = 900.0

# cat geometry
HC = (432.0, 392.0)      # head centre
HRX, HRY = 176.0, 162.0


def background(cv):
    t = np.clip(0.18 + 0.52 * (XX / 1024.0) + 0.40 * (1.0 - YY / 700.0), 0.0, 1.0)[..., None]
    cv[:] = WALL_DK * (1.0 - t) + WALL_LT * t

    # window light pouring in from the upper right
    cv[:] = screen(cv, radial(910, 70, 560, 1.6), GLOW, 0.78)
    cv[:] = screen(cv, radial(760, 150, 300, 2.0), GLOW, 0.45)

    # suggestion of a window frame, far out of focus
    for x0, x1 in ((742, 762), (928, 952)):
        cv[:] = mul(cv, m_poly([(x0, -20), (x1 - 14, -20), (x1, 520), (x0 - 10, 520)], blur=22.0),
                    hx("#9A6B3F"), 0.30)
    cv[:] = mul(cv, m_poly([(640, 236), (1044, 196), (1044, 224), (640, 266)], blur=20.0),
                hx("#9A6B3F"), 0.26)

    # hanging plant, top left, heavily defocused
    rng = np.random.default_rng(7)
    stem = spline([(36, -30), (92, 50), (118, 148), (96, 214)], n=18)
    cv[:] = mul(cv, m_taper(stem, 9, 4, blur=11.0), hx("#5A6634"), 0.34)
    for i in range(12):
        t = 0.12 + 0.86 * (i / 11.0)
        px, py = stem[int(t * (len(stem) - 1))]
        ang = -70 + 150 * rng.random()
        L = 42 + 44 * rng.random()
        side = -1 if i % 2 else 1
        leaf = m_ellipse(px + side * L * 0.5, py + 10 + 18 * rng.random(),
                         L, 14 + 8 * rng.random(), ang, blur=10.0)
        cv[:] = mul(cv, leaf, hx("#4E5C2C"), 0.34)

    # soft shelf + jars on the left
    cv[:] = mul(cv, m_poly([(-20, 318), (300, 300), (300, 330), (-20, 352)], blur=16.0),
                hx("#7E5431"), 0.42)
    for cx, w, h in ((56, 34, 62), (132, 28, 46), (208, 38, 54)):
        cv[:] = mul(cv, m_poly([(cx - w, 306 - h), (cx + w, 306 - h), (cx + w * 0.9, 312), (cx - w * 0.9, 312)],
                               blur=14.0), hx("#8C6136"), 0.34)
        cv[:] = screen(cv, m_ellipse(cx + w * 0.35, 306 - h * 0.7, w * 0.3, h * 0.35, blur=14.0),
                       GLOW, 0.30)

    # warm bokeh
    rng = np.random.default_rng(21)
    for _ in range(18):
        bx = 330 + 700 * rng.random()
        by = 20 + 420 * rng.random()
        r = 16 + 46 * rng.random()
        cv[:] = screen(cv, m_ellipse(bx, by, r, r, blur=r * 0.35), GLOW,
                       0.07 + 0.13 * rng.random())

    # air haze near the wall/counter junction
    cv[:] = screen(cv, np.clip(1.0 - np.abs(YY - 660) / 150.0, 0, 1) * 0.6, GLOW, 0.22)
    return cv


def counter(cv):
    top = m_poly([(-20, COUNTER_BACK - 4), (1044, COUNTER_BACK - 14), (1044, EDGE_BOT + 4), (-20, EDGE_BOT + 4)])
    g = vgrad(COUNTER_BACK, EDGE_BOT, WOOD_DK, WOOD_LT)
    g = g * (0.86 + 0.26 * np.clip(XX / 1024.0, 0, 1))[..., None]
    cv[:] = paint(cv, top, np.clip(g, 0, 1))

    # wood grain
    grain = fbm(11, base=4, octaves=5, aniso=(1.0, 26.0))
    cv[:] = mul(cv, top * np.clip((grain - 0.42) * 1.9, 0, 1), hx("#7A4A28"), 0.42)
    cv[:] = screen(cv, top * np.clip((0.54 - grain) * 1.6, 0, 1), hx("#FFD9A0"), 0.20)

    rng = np.random.default_rng(5)
    for _ in range(9):
        y = COUNTER_BACK + 12 + (EDGE_BOT - COUNTER_BACK - 24) * rng.random()
        pts = spline([(-40, y), (240, y + 6 * rng.random() - 3), (560, y + 8 * rng.random() - 4),
                      (860, y + 6 * rng.random() - 3), (1060, y)], n=10)
        cv[:] = mul(cv, m_taper(pts, 2.5, 2.0, blur=1.4) * top, hx("#86542C"), 0.34)

    # dark junction at the wall
    cv[:] = mul(cv, m_poly([(-20, COUNTER_BACK - 24), (1044, COUNTER_BACK - 34),
                            (1044, COUNTER_BACK + 16), (-20, COUNTER_BACK + 26)], blur=11.0),
                hx("#5C3318"), 0.5)

    # front bevel then the counter face falling away
    cv[:] = paint(cv, m_poly([(-20, COUNTER_EDGE - 2), (1044, COUNTER_EDGE - 12),
                              (1044, EDGE_BOT - 8), (-20, EDGE_BOT + 2)], blur=1.0),
                  WOOD_EDGE, 0.85)
    face = m_poly([(-20, EDGE_BOT - 6), (1044, EDGE_BOT - 16), (1044, 1044), (-20, 1044)])
    cv[:] = paint(cv, face, vgrad(EDGE_BOT, 1024, hx("#92562C"), hx("#4A2A18")))
    cv[:] = mul(cv, face * np.clip((grain - 0.45) * 1.7, 0, 1), hx("#6B3C1E"), 0.40)
    cv[:] = screen(cv, m_poly([(-20, EDGE_BOT - 4), (1044, EDGE_BOT - 14),
                               (1044, EDGE_BOT + 10), (-20, EDGE_BOT + 20)], blur=3.0),
                   hx("#FFE0AE"), 0.35)
    return cv


def cat_masks():
    """Silhouette pieces of the cat, in paint order."""
    haunch = m_ellipse(476, 754, 200, 106)
    torso = m_ellipse(452, 638, 170, 148)
    chest = m_ellipse(448, 700, 146, 126)
    shl = m_ellipse(314, 636, 64, 60)
    shr = m_ellipse(594, 642, 62, 58)
    body = np.maximum.reduce([haunch, torso, chest, shl, shr])

    head = m_ellipse(HC[0], HC[1], HRX, HRY)
    cheekl = m_ellipse(282, 458, 68, 62)
    cheekr = m_ellipse(584, 458, 68, 62)
    jaw = m_ellipse(HC[0], 492, 140, 86)
    earl = m_poly(spline([(296, 300), (268, 168), (330, 206), (390, 254)], closed=True), blur=1.0)
    earr = m_poly(spline([(570, 298), (596, 166), (534, 204), (476, 250)], closed=True), blur=1.0)
    head = np.maximum.reduce([head, cheekl, cheekr, jaw, earl, earr])
    return body, head, earl, earr


def fur_fringe(cv, mask, color, seed=61, amount=0.75, reach=4.0):
    """Break a silhouette with a speckled band so it reads as fur, not vector."""
    band = np.clip(blur_arr(mask, reach) - mask, 0, 1)
    hf = fbm(seed, base=96, octaves=3, persistence=0.6, aniso=(1.0, 2.4))
    tufts = band * np.clip((hf - 0.46) * 4.0, 0, 1)
    return paint(cv, tufts, color, amount)


def cat(cv):
    body, head, earl, earr = cat_masks()

    # shadow thrown back onto the wall, away from the window light
    wall_shadow = np.roll(blur_arr(np.maximum(body, head), 17.0), (-26, -156), axis=(0, 1))
    wall_shadow = wall_shadow * np.clip((COUNTER_BACK + 6 - YY) / 24.0, 0, 1)
    cv[:] = mul(cv, wall_shadow, hx("#5E2C14"), 0.36)

    # contact + cast shadow on the counter
    cv[:] = mul(cv, m_ellipse(426, 850, 272, 46, blur=24.0), hx("#4A2109"), 0.5)
    cv[:] = mul(cv, m_ellipse(440, 844, 196, 22, blur=7.0), hx("#331704"), 0.55)

    fur = fbm(3, base=5, octaves=6, aniso=(1.0, 7.0))

    # ---- body -------------------------------------------------------------
    cv[:] = fur_fringe(cv, body, FUR * 0.82 + FUR_DK * 0.18, 61, 0.8, 4.5)
    g = vgrad(500, 870, FUR, FUR_DK)
    g = g * 0.66 + hgrad(240, 660, FUR_DK * 0.62 + FUR * 0.38, FUR_LT * 0.4 + FUR * 0.6) * 0.34
    cv[:] = paint(cv, body, np.clip(g, 0, 1))
    cv[:] = volume(cv, body, RIM, FUR_DK, kl=0.4, kd=0.62, soft=46.0)
    cv[:] = mul(cv, body * np.clip((fur - 0.47) * 1.7, 0, 1), hx("#AE4F15"), 0.34)
    cv[:] = screen(cv, body * np.clip((0.5 - fur) * 1.6, 0, 1), FUR_LT, 0.24)

    # tabby stripes over the back and flank
    stripes = [
        [(330, 520), (380, 506), (430, 512)],
        [(298, 578), (366, 560), (432, 570)],
        [(572, 560), (516, 544), (468, 552)],
        [(592, 620), (532, 604), (484, 612)],
        [(610, 684), (556, 672), (510, 680)],
        [(286, 648), (344, 636), (398, 646)],
        [(300, 714), (358, 706), (410, 714)],
        [(318, 776), (372, 770), (420, 776)],
        [(616, 748), (560, 740), (514, 748)],
    ]
    for i, st in enumerate(stripes):
        pts = spline(st, n=16)
        w = 32 if i % 2 == 0 else 26
        cv[:] = mul(cv, m_taper(pts, w, w * 0.45, blur=4.0) * body, FUR_STRIPE, 0.66)

    # white chest bib, narrow enough to leave the ginger flanks reading
    bib = m_poly(spline([(448, 556), (502, 616), (510, 696), (488, 756), (448, 776),
                         (410, 756), (388, 696), (396, 616)], closed=True), blur=6.0)
    cv[:] = paint(cv, bib * body, CREAM, 0.95)
    cv[:] = mul(cv, bib * body * np.clip((fur - 0.5) * 1.5, 0, 1), CREAM_DK, 0.34)
    cv[:] = mul(cv, m_ellipse(448, 566, 96, 44, blur=16.0) * body, hx("#8A5428"), 0.45)
    cv[:] = volume(cv, bib * body, RIM, CREAM_DK, kl=0.2, kd=0.42, soft=22.0)

    # ---- front legs and neatly folded paws ---------------------------------
    legl = m_poly(spline([(366, 700), (420, 694), (434, 756), (436, 812),
                          (370, 816), (356, 756)], closed=True), blur=3.0)
    legr = m_poly(spline([(474, 702), (528, 696), (540, 758), (542, 814),
                          (476, 818), (464, 758)], closed=True), blur=3.0)
    pawl = m_ellipse(398, 822, 58, 34)
    pawr = m_ellipse(506, 824, 58, 34)
    legs = np.maximum.reduce([legl, legr, pawl, pawr])
    cv[:] = fur_fringe(cv, legs, CREAM_DK * 0.6 + CREAM * 0.4, 67, 0.7, 3.5)
    cv[:] = paint(cv, legs, CREAM, 0.96)
    cv[:] = volume(cv, legs, RIM, CREAM_DK, kl=0.3, kd=0.5, soft=18.0)
    # shadow where the legs meet the chest, and the gap between them
    cv[:] = mul(cv, m_ellipse(452, 690, 70, 40, blur=14.0) * legs, hx("#9A6E46"), 0.55)
    cv[:] = mul(cv, m_taper([(452, 700), (452, 806)], 16, 24, blur=7.0) * legs, hx("#A47A50"), 0.5)
    # toe lines
    for x in (376, 398, 420):
        cv[:] = mul(cv, m_taper([(x, 806), (x, 840)], 6, 5, blur=1.8) * pawl, CREAM_DK, 0.6)
    for x in (484, 506, 528):
        cv[:] = mul(cv, m_taper([(x, 808), (x, 842)], 6, 5, blur=1.8) * pawr, CREAM_DK, 0.6)

    # the telltale: coffee on the right paw
    stain = m_poly(spline([(486, 808), (524, 814), (538, 828), (520, 842),
                           (486, 844), (470, 826)], closed=True), blur=3.0)
    cv[:] = paint(cv, stain * pawr, COF_MD, 0.82)
    cv[:] = mul(cv, blur_arr(stain, 5.0) * pawr, hx("#A87450"), 0.4)
    cv[:] = paint(cv, m_poly(spline([(512, 838), (522, 852), (515, 864), (505, 852)],
                                    closed=True), blur=1.6), COF_DK, 0.88)
    cv[:] = screen(cv, m_ellipse(500, 820, 10, 5, blur=2.0), COF_SPEC, 0.45)

    # ---- tail curling around the front -------------------------------------
    tpts = spline([(296, 716), (266, 786), (296, 842), (364, 864), (428, 854)], n=22)
    tail = m_taper(tpts, 58, 30, blur=2.0)
    cv[:] = fur_fringe(cv, tail, FUR * 0.8 + FUR_DK * 0.2, 71, 0.7, 3.5)
    cv[:] = paint(cv, tail, np.clip(vgrad(760, 890, FUR, FUR_DK * 0.7 + FUR * 0.3), 0, 1))
    cv[:] = volume(cv, tail, RIM, FUR_DK, kl=0.42, kd=0.55, soft=16.0)
    for i in range(4):
        t = 0.22 + 0.19 * i
        j = int(t * (len(tpts) - 1))
        a, b = tpts[max(0, j - 4)], tpts[min(len(tpts) - 1, j + 4)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy) or 1
        nx, ny = -dy / ln, dx / ln
        px, py = tpts[j]
        ring = m_taper([(px + nx * 40, py + ny * 40), (px - nx * 40, py - ny * 40)], 20, 20, blur=3.0)
        cv[:] = mul(cv, ring * tail, FUR_STRIPE, 0.55)
    tip = m_ellipse(424, 854, 30, 22, -10, blur=4.0) * tail
    cv[:] = paint(cv, tip, CREAM, 0.9)

    # ---- head ---------------------------------------------------------------
    cv[:] = mul(cv, m_ellipse(HC[0], 556, 160, 70, blur=20.0) * body, FUR_DK, 0.42)

    # ears first so the head covers their bases
    cv[:] = fur_fringe(cv, np.maximum(earl, earr), FUR * 0.8 + FUR_DK * 0.2, 73, 0.7, 3.5)
    for ear, ipts in ((earl, [(302, 288), (278, 196), (378, 256)]),
                      (earr, [(564, 286), (588, 194), (488, 252)])):
        cv[:] = paint(cv, ear, np.clip(vgrad(170, 320, FUR_LT, FUR), 0, 1))
        inner = m_poly(spline(ipts, closed=True), blur=5.0)
        cv[:] = paint(cv, inner * ear, PINK, 0.82)
        cv[:] = mul(cv, m_poly(spline([(ipts[0][0], ipts[0][1] + 6), (ipts[1][0], ipts[1][1] + 40),
                                       (ipts[2][0], ipts[2][1] + 10)], closed=True), blur=8.0) * ear,
                    hx("#9A5340"), 0.4)
        cv[:] = volume(cv, ear, RIM, FUR_DK, kl=0.5, kd=0.45, soft=14.0)

    cv[:] = fur_fringe(cv, head, FUR * 0.84 + FUR_DK * 0.16, 79, 0.8, 5.0)
    hg = vgrad(240, 560, FUR_LT * 0.42 + FUR * 0.58, FUR)
    hg = hg * 0.55 + hgrad(230, 660, FUR * 0.5 + FUR_DK * 0.5, FUR_LT * 0.55 + FUR * 0.45) * 0.45
    cv[:] = paint(cv, head, np.clip(hg, 0, 1))
    cv[:] = volume(cv, head, RIM, FUR_DK, kl=0.45, kd=0.56, soft=40.0)
    cv[:] = mul(cv, head * np.clip((fur - 0.48) * 1.6, 0, 1), hx("#B25418"), 0.3)
    cv[:] = screen(cv, head * np.clip((0.5 - fur) * 1.5, 0, 1), FUR_LT, 0.22)

    # forehead "M" and cheek bars
    for st, w in (([(380, 232), (370, 296), (384, 344)], 22),
                  ([(432, 224), (432, 290), (432, 338)], 26),
                  ([(484, 232), (494, 296), (480, 344)], 22),
                  ([(330, 262), (312, 318), (322, 358)], 18),
                  ([(534, 260), (552, 316), (542, 356)], 18)):
        cv[:] = mul(cv, m_taper(spline(st, n=14), w, w * 0.5, blur=4.0) * head, FUR_STRIPE, 0.46)
    for st in ([(288, 416), (246, 434), (222, 458)],
               [(292, 458), (248, 480), (228, 506)],
               [(578, 414), (620, 432), (644, 456)],
               [(574, 456), (618, 478), (636, 504)]):
        cv[:] = mul(cv, m_taper(spline(st, n=12), 17, 8, blur=3.5) * head, FUR_STRIPE, 0.42)

    # muzzle
    muzzle = np.maximum.reduce([
        m_ellipse(394, 504, 62, 46, blur=5.0),
        m_ellipse(472, 504, 62, 46, blur=5.0),
        m_ellipse(433, 546, 50, 36, blur=6.0)])
    cv[:] = paint(cv, muzzle * head, CREAM, 0.95)
    cv[:] = mul(cv, m_ellipse(433, 520, 96, 46, blur=12.0) * head * (1 - muzzle * 0.65),
                hx("#B2611F"), 0.3)
    cv[:] = volume(cv, muzzle * head, RIM, CREAM_DK, kl=0.3, kd=0.44, soft=18.0)

    eyes(cv, head)

    # nose
    nose = m_poly(spline([(433, 496), (411, 470), (455, 470)], closed=True), blur=1.5)
    cv[:] = paint(cv, nose, NOSE, 0.95)
    cv[:] = screen(cv, m_ellipse(426, 476, 9, 5, blur=2.0), hx("#FFD9CE"), 0.6)
    cv[:] = mul(cv, m_taper(spline([(411, 470), (433, 496), (455, 470)], n=12), 4, 4, blur=1.2),
                hx("#7E3B30"), 0.5)
    # mouth: tiny innocent smile
    cv[:] = mul(cv, m_taper([(433, 496), (433, 514)], 5, 5, blur=1.0), hx("#5F2A12"), 0.6)
    for a, b, c in (((433, 514), (410, 528), (388, 516)), ((433, 514), (456, 528), (478, 516))):
        cv[:] = mul(cv, m_taper(spline([a, b, c], n=14), 6, 4, blur=1.2), hx("#5F2A12"), 0.6)

    # whisker dots + whiskers
    rng = np.random.default_rng(13)
    for sx in (-1, 1):
        for i in range(3):
            for j in range(2):
                dx = 433 + sx * (20 + 15 * i)
                dy = 492 + 13 * j + 3 * rng.random()
                cv[:] = mul(cv, m_ellipse(dx, dy, 3.2, 2.8, blur=1.0), hx("#AE7E56"), 0.5)
    whisk = [
        [(396, 496), (290, 464), (182, 442)],
        [(396, 506), (286, 500), (172, 500)],
        [(398, 516), (294, 532), (194, 560)],
        [(470, 496), (576, 464), (684, 444)],
        [(470, 506), (580, 500), (694, 502)],
        [(468, 516), (572, 534), (672, 564)],
    ]
    for w in whisk:
        pts = spline(w, n=18)
        cv[:] = mul(cv, m_taper(pts, 4.5, 2.0, blur=1.2), hx("#6B3E22"), 0.26)
        cv[:] = screen(cv, m_taper(pts, 3.2, 1.6, blur=0.9), CREAM, 0.7)

    # rim light hugging the lit edge of the whole cat
    whole = np.maximum.reduce([body, head, tail])
    rimband = np.clip(shade_field(whole, LIGHT, 9.0), 0, 1) * whole
    cv[:] = screen(cv, rimband, RIM, 0.72)
    cv[:] = screen(cv, np.clip(shade_field(whole, LIGHT, 20.0), 0, 1) * whole, hx("#FFD489"), 0.3)
    return cv


def almond(cx, cy, side, k=1.0):
    """Feline eye outline; `side` is -1 for the left eye, +1 for the right."""
    pts = [(-66, -4), (-42, -46), (2, -60), (46, -40), (64, 6),
           (40, 48), (0, 58), (-44, 44)]
    return spline([(cx + side * x * k, cy + y * k) for x, y in pts], closed=True)


def eyes(cv, head):
    cy = 404.0
    for cx, side in ((348.0, -1), (518.0, 1)):
        # pale tabby spectacles, then a soft socket
        cv[:] = screen(cv, m_ellipse(cx, cy + 4, 92, 86, blur=16.0) * head, CREAM, 0.42)
        cv[:] = mul(cv, m_ellipse(cx, cy + 10, 84, 76, blur=13.0) * head, hx("#8E4A1C"), 0.26)

        eye = m_poly(almond(cx, cy, side), blur=0.8)
        ring = np.clip(m_poly(almond(cx, cy, side, 1.09), blur=0.8) - eye, 0, 1)

        cv[:] = paint(cv, eye, EYE_OUT)
        iris = np.clip(radial(cx, cy - 6, 70, 1.5), 0, 1) * eye
        cv[:] = paint(cv, iris, np.clip(vgrad(cy - 60, cy + 58, EYE_MID * 1.14, EYE_MID * 0.66), 0, 1), 0.95)
        for i in range(18):
            t = 2 * math.pi * i / 18
            x0, y0 = cx + math.cos(t) * 20, cy + math.sin(t) * 20
            x1, y1 = cx + math.cos(t) * 62, cy + math.sin(t) * 58
            cv[:] = screen(cv, m_taper([(x0, y0), (x1, y1)], 6, 2, blur=1.8) * eye, EYE_IN, 0.14)

        # pupils rolled up and pointedly away from the evidence on the right
        px, py = cx - 15, cy - 21
        cv[:] = screen(cv, m_ellipse(px, py, 44, 40, blur=10.0) * eye, EYE_IN, 0.4)
        cv[:] = paint(cv, m_ellipse(px, py, 25, 31, 0, blur=1.0), PUPIL, 0.97)
        cv[:] = mul(cv, m_ellipse(px, py, 33, 38, 0, blur=6.0) * eye, hx("#4C6B22"), 0.45)

        # catchlights: a big window one, a small bounce one
        cv[:] = screen(cv, m_ellipse(px - 16, py - 23, 18, 16, 0, blur=1.6), hx("#FFFFFF"), 0.96)
        cv[:] = screen(cv, m_ellipse(px + 20, py + 18, 8, 7, 0, blur=1.2), hx("#FFFFFF"), 0.72)
        cv[:] = screen(cv, m_ellipse(cx, cy + 34, 38, 8, 0, blur=5.0) * eye, hx("#FFFFFF"), 0.28)

        # lid shadow across the top of the globe
        cv[:] = mul(cv, m_ellipse(cx, cy - 56, 70, 34, blur=9.0) * eye, hx("#2C4418"), 0.55)

        # thin liner, heavier on the upper lid
        cv[:] = paint(cv, ring, EYE_LINE, 0.88)
        cv[:] = paint(cv, ring * np.clip((cy - 2 - YY) / 40.0, 0, 1), EYE_LINE, 0.95)
        cv[:] = mul(cv, m_taper(spline([(cx - side * 72, cy - 18), (cx - side * 30, cy - 58),
                                        (cx + side * 30, cy - 54), (cx + side * 66, cy - 10)], n=16),
                                9, 5, blur=2.0), hx("#4A2410"), 0.7)

        # brow tuft lifted in protest of innocence
        cv[:] = screen(cv, m_taper(spline([(cx - side * 66, cy - 78), (cx - side * 10, cy - 96),
                                           (cx + side * 54, cy - 82)], n=14), 14, 7, blur=7.0) * head,
                       RIM, 0.4)
    return cv


def mug_and_spill(cv):
    M = (666.0, 800.0)     # mouth centre
    B = (858.0, 754.0)     # base centre
    rM, rB = 82.0, 74.0
    dx, dy = B[0] - M[0], B[1] - M[1]
    ln = math.hypot(dx, dy)
    ux, uy = dx / ln, dy / ln
    nx, ny = -uy, ux
    ang = math.degrees(math.atan2(ny, nx))

    # ---- the puddle, spreading out of the mouth -----------------------------
    clip_edge = np.clip((890.0 - YY) / 3.0, 0, 1)
    pud = m_poly(spline([(556, 852), (524, 868), (530, 890), (580, 906), (660, 916),
                         (752, 918), (844, 910), (898, 894), (918, 868), (900, 840),
                         (838, 818), (762, 802), (694, 794), (642, 800), (600, 818),
                         (572, 836)], closed=True), blur=2.5) * clip_edge
    cv[:] = mul(cv, blur_arr(pud, 8.0), hx("#5A2C10"), 0.5)
    cv[:] = paint(cv, pud, np.clip(vgrad(794, 914, hx("#4A2310"), hx("#1C0D07")), 0, 1), 0.97)
    cv[:] = volume(cv, pud, COF_SPEC, hx("#140804"), kl=0.3, kd=0.5, soft=14.0)
    # only a whisper of bounced warmth, or the coffee stops reading as dark
    cv[:] = screen(cv, m_ellipse(690, 862, 150, 26, -4, blur=20.0) * pud, hx("#8A4A1E"), 0.22)
    # a hairline of translucent film where the wood shows through the edge
    edge = np.clip(pud - m_poly(spline([(562, 856), (532, 870), (538, 888), (586, 902),
                                        (662, 910), (752, 912), (840, 904), (892, 890),
                                        (910, 868), (892, 844), (832, 824), (758, 810),
                                        (692, 802), (646, 808), (606, 824), (578, 840)],
                                       closed=True), blur=3.0), 0, 1)
    cv[:] = screen(cv, edge, hx("#8A4A1C"), 0.3)
    # a specular line along the lit boundary: this is what reads as liquid
    cv[:] = screen(cv, edge * np.clip(shade_field(pud, LIGHT, 7.0), 0, 1), COF_SPEC, 0.75)
    # the window, reflected hard and narrow in the gloss
    cv[:] = screen(cv, m_ellipse(760, 848, 104, 7, -5, blur=3.0) * pud, COF_SPEC, 0.85)
    cv[:] = screen(cv, m_ellipse(596, 868, 54, 5, -8, blur=2.5) * pud, COF_SPEC, 0.72)
    cv[:] = screen(cv, m_ellipse(868, 872, 26, 4, -4, blur=2.0) * pud, COF_SPEC, 0.6)
    cv[:] = screen(cv, m_ellipse(690, 884, 72, 4, -2, blur=2.5) * pud, hx("#FFC978"), 0.5)
    cv[:] = screen(cv, m_ellipse(820, 862, 44, 4, -6, blur=2.0) * pud, COF_SPEC, 0.45)
    cv[:] = screen(cv, m_ellipse(498, 872, 36, 4, -10, blur=2.0) * pud, COF_SPEC, 0.5)

    # ---- the cascade over the counter edge -----------------------------------
    fallL = spline([(588, 876), (600, 930), (590, 986), (604, 1032)], n=16)
    fallR = spline([(772, 876), (784, 936), (770, 988), (780, 1032)], n=16)
    sheet = m_poly(fallL + fallR[::-1], blur=2.0)
    cv[:] = mul(cv, blur_arr(sheet, 9.0), hx("#4A2210"), 0.45)
    cv[:] = paint(cv, sheet, np.clip(vgrad(876, 1024, hx("#4E2611"), hx("#190B05")), 0, 1), 0.97)
    cv[:] = volume(cv, sheet, COF_SPEC, hx("#130702"), kl=0.45, kd=0.4, soft=12.0)
    for x, w, a in ((614, 9, 0.75), (672, 16, 0.85), (740, 8, 0.6)):
        pts = spline([(x, 888), (x + 8, 946), (x, 1000), (x + 6, 1032)], n=14)
        cv[:] = screen(cv, m_taper(pts, w, w * 0.62, blur=2.5) * sheet, COF_SPEC, a)
    # the bright lip where the stream bends over the edge
    cv[:] = paint(cv, m_poly(spline([(584, 876), (660, 888), (730, 886), (778, 876),
                                     (778, 906), (584, 906)], closed=True), blur=2.0),
                  hx("#2E1609"), 0.85)
    cv[:] = screen(cv, m_taper(spline([(588, 880), (672, 890), (776, 880)], n=18), 9, 9, blur=2.5),
                   COF_SPEC, 0.8)
    # stray droplets flung off the stream
    rng = np.random.default_rng(31)
    for _ in range(9):
        dx_ = 568 + 220 * rng.random()
        dy_ = 908 + 110 * rng.random()
        rr = 4 + 7 * rng.random()
        drop = m_ellipse(dx_, dy_, rr, rr * 1.5, blur=1.2)
        cv[:] = paint(cv, drop, hx("#381C0B"), 0.92)
        cv[:] = screen(cv, m_ellipse(dx_ - rr * 0.3, dy_ - rr * 0.5, rr * 0.4, rr * 0.5, blur=1.0),
                       COF_SPEC, 0.55)

    # ---- pawprints leading away from the evidence ----------------------------
    prints = [(628, 796, -16, 0.9), (578, 780, -20, 0.68), (536, 766, -22, 0.46)]
    for px, py, pa, pal in prints:
        cv[:] = paint(cv, m_ellipse(px, py, 20, 14, pa, blur=1.6), hx("#32170A"), pal)
        for k in range(4):
            t = -0.70 + 0.46 * k
            tx = px + math.sin(t) * 24
            ty = py - 16 - math.cos(t) * 6
            cv[:] = paint(cv, m_ellipse(tx, ty, 7.0, 6.0, pa, blur=1.3), hx("#32170A"), pal * 0.95)

    # a few flicked droplets hugging the pool, no further
    for sx_, sy_, rr in ((538, 842, 5.0), (512, 858, 3.6), (566, 824, 4.2), (498, 876, 3.0)):
        cv[:] = paint(cv, m_ellipse(sx_, sy_, rr, rr * 0.8, blur=1.1), hx("#3A1C0B"), 0.78)
        cv[:] = screen(cv, m_ellipse(sx_ - rr * 0.3, sy_ - rr * 0.35, rr * 0.4, rr * 0.3, blur=1.0),
                       COF_SPEC, 0.45)

    # ---- the mug itself -------------------------------------------------------
    cv[:] = mul(cv, m_ellipse((M[0] + B[0]) / 2 + 6, 838, 140, 36, -12, blur=18.0),
                hx("#3E1C0C"), 0.5)

    # handle: a full ring behind the body, so daylight shows through the hole
    hcx, hcy = B[0] - nx * 62 - ux * 4, B[1] - ny * 62 - uy * 4
    handle = np.clip(m_ellipse(hcx, hcy, 66, 60, ang - 90, blur=0.8)
                     - m_ellipse(hcx, hcy, 42, 36, ang - 90, blur=1.2), 0, 1)
    cv[:] = mul(cv, blur_arr(handle, 5.0), hx("#6B4418"), 0.35)
    cv[:] = paint(cv, handle, MUG)
    cv[:] = volume(cv, handle, MUG_LT, MUG_DK, kl=0.6, kd=0.55, soft=8.0)

    # body: a slightly tapered cylinder between the two caps
    body = np.maximum.reduce([
        m_poly([(M[0] + nx * rM, M[1] + ny * rM), (B[0] + nx * rB, B[1] + ny * rB),
                (B[0] - nx * rB, B[1] - ny * rB), (M[0] - nx * rM, M[1] - ny * rM)]),
        m_ellipse(B[0], B[1], 28, rB, ang - 90),
        m_ellipse(M[0], M[1], 34, rM, ang - 90)])
    cv[:] = paint(cv, body, MUG)
    cv[:] = volume(cv, body, MUG_LT, MUG_DK, kl=0.62, kd=0.6, soft=26.0)
    # long specular running down the top of the cylinder
    sx0, sy0 = M[0] - nx * rM * 0.56, M[1] - ny * rM * 0.56
    sx1, sy1 = B[0] - nx * rB * 0.56, B[1] - ny * rB * 0.56
    cv[:] = screen(cv, m_taper([(sx0 + ux * 30, sy0 + uy * 30), (sx1 - ux * 26, sy1 - uy * 26)],
                               22, 13, blur=7.0) * body, GLAZE, 0.6)
    # warm bounce off the counter along the underside
    cv[:] = screen(cv, m_taper([(M[0] + nx * rM * 0.84 + ux * 28, M[1] + ny * rM * 0.84 + uy * 28),
                                (B[0] + nx * rB * 0.84 - ux * 24, B[1] + ny * rB * 0.84 - uy * 24)],
                               16, 10, blur=9.0) * body, hx("#FFB45C"), 0.34)
    # glazed foot ring at the base
    cv[:] = screen(cv, m_ellipse(B[0] - ux * 20, B[1] - uy * 20, 8, rB * 0.96, ang - 90, blur=3.0) * body,
                   GLAZE, 0.4)
    cv[:] = mul(cv, m_ellipse(B[0] + ux * 4, B[1] + uy * 4, 10, rB * 0.9, ang - 90, blur=4.0) * body,
                MUG_DK, 0.3)

    # mouth: bright ceramic rim, pale glazed interior, coffee still inside
    cv[:] = paint(cv, m_ellipse(M[0], M[1], 36, rM, ang - 90, blur=1.0), GLAZE, 0.96)
    inner = m_ellipse(M[0] - ux * 4, M[1] - uy * 4, 27, rM * 0.80, ang - 90, blur=1.2)
    cv[:] = paint(cv, inner, np.clip(vgrad(740, 850, hx("#F6E6C4"), hx("#9A6838")), 0, 1))
    cv[:] = mul(cv, m_ellipse(M[0] - ux * 14, M[1] - uy * 14, 22, rM * 0.7, ang - 90, blur=9.0),
                hx("#8A5E34"), 0.5)
    # the last of the coffee pooled at the low lip of the mouth
    cv[:] = paint(cv, m_ellipse(M[0] + nx * 26, M[1] + ny * 26, 17, rM * 0.52, ang - 90, blur=3.0) * inner,
                  hx("#35190A"), 0.92)
    cv[:] = screen(cv, m_ellipse(M[0] + nx * 22, M[1] + ny * 22, 6, rM * 0.3, ang - 90, blur=3.0) * inner,
                   COF_SPEC, 0.4)
    # the tongue of coffee still running out onto the counter
    tongue = m_poly(spline([(M[0] + nx * 20 - 6, M[1] + ny * 20), (640, 828), (628, 848),
                            (652, 856), (676, 840), (M[0] + nx * 56, M[1] + ny * 56)],
                           closed=True), blur=3.0)
    cv[:] = paint(cv, tongue, hx("#3A1D0C"), 0.9)
    cv[:] = screen(cv, m_taper(spline([(650, 824), (638, 842), (648, 852)], n=12), 7, 4, blur=3.0),
                   COF_SPEC, 0.35)

    # ---- steam, because the spill is still hot --------------------------------
    for sp_, w, a in (([(706, 790), (682, 732), (710, 674), (688, 618)], 26, 0.2),
                      ([(800, 796), (822, 736), (794, 678), (816, 626)], 22, 0.17),
                      ([(752, 792), (742, 742), (762, 698)], 18, 0.13)):
        pts = spline(sp_, n=20)
        cv[:] = screen(cv, m_taper(pts, w, 3, blur=9.0), hx("#FFF2D8"), a)
    return cv


def grade(cv):
    # bloom
    lum = cv[..., 0] * 0.3 + cv[..., 1] * 0.59 + cv[..., 2] * 0.11
    hi = np.clip((lum - 0.82) * 3.4, 0, 1)
    glow = blur_arr(hi, 16.0)
    cv[:] = np.clip(cv + glow[..., None] * hx("#FFE9C0") * 0.20, 0, 1)

    # warm grade + S-curve for punch
    cv[:] = np.clip(cv * np.array([1.04, 0.995, 0.95], np.float32), 0, 1)
    cv[:] = cv * 0.58 + (cv * cv * (3.0 - 2.0 * cv)) * 0.42

    # vignette
    d = np.sqrt(((XX - 512) / 700.0) ** 2 + ((YY - 512) / 700.0) ** 2)
    cv[:] = cv * np.clip(1.0 - 0.34 * d ** 2.1, 0, 1)[..., None]

    return cv


def render():
    cv = np.zeros((S, S, 3), np.float32)
    background(cv)
    counter(cv)
    cat(cv)
    mug_and_spill(cv)
    grade(cv)
    img = Image.fromarray((np.clip(cv, 0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")
    return img.resize((OUT_PX, OUT_PX), Image.LANCZOS)


def main():
    img = render()
    out = os.path.join(ROOT, "entry.png")
    img.save(out, "PNG", optimize=True, compress_level=9)
    img.resize((300, 300), Image.LANCZOS).save(os.path.join(ROOT, "preview_300.png"), "PNG")
    print("wrote %s  %dx%d  %d bytes" % (out, img.width, img.height, os.path.getsize(out)))


if __name__ == "__main__":
    main()
