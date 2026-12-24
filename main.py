"""Wet Paw Alibi — deterministic 1024x1024 editorial illustration generator.

Stage 2 revision: true Porter-Duff alpha compositing, smooth vector ribbon
strokes (zero beading), seamless plump cat anatomy, stronger innocent denial
expression, organic coffee splashes, cleaner dripping paw separation, and
enriched teal / orange / cherry-red / espresso contrast.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image, ImageChops, ImageDraw, ImageFilter

# Output specification
OUTPUT_SIZE = 1024
SCALE = 1  # Direct 1024x1024 render for ultra-fast, low-memory execution
CANVAS = OUTPUT_SIZE * SCALE
SEED = 20261224

# Palette — crisp teal wall / pale cream table / marmalade cat / cherry-red mug / espresso
WALL_DARK = (14, 52, 66, 255)
WALL_MID = (24, 84, 98, 255)
WALL_BOTTOM = (18, 66, 78, 255)
WALL_STRIPE = (16, 62, 74, 80)

TABLE_TOP = (246, 234, 214, 255)
TABLE_MID = (236, 218, 192, 255)
TABLE_BOT = (218, 196, 166, 255)
TABLE_GRAIN = (190, 162, 128, 52)

CAT_ORANGE_HI = (255, 174, 82, 255)
CAT_ORANGE_LIGHT = (248, 148, 46, 255)
CAT_ORANGE = (236, 120, 26, 255)
CAT_ORANGE_SHADE = (202, 86, 16, 255)
CAT_ORANGE_DEEP = (164, 62, 12, 255)
CAT_STRIPE = (176, 64, 12, 215)
CAT_STRIPE_SOFT = (178, 68, 14, 155)
CAT_CREAM = (255, 247, 234, 255)
CAT_CREAM_SHADE = (234, 214, 188, 255)
CAT_OUTLINE = (68, 28, 14, 255)
EAR_PINK = (242, 148, 134, 255)
EAR_PINK_DEEP = (212, 102, 92, 255)
BLUSH_RGB = (238, 104, 96)
NOSE_PINK = (232, 102, 98, 255)
EYE_SCLERA = (255, 253, 248, 255)
EYE_IRIS_OUTER = (44, 122, 70, 255)
EYE_IRIS_INNER = (116, 200, 110, 255)
EYE_PUPIL = (20, 16, 26, 255)

MUG_RED_BRIGHT = (240, 62, 52, 255)
MUG_RED = (208, 26, 26, 255)
MUG_RED_SHADE = (144, 14, 18, 255)
MUG_RED_DEEP = (94, 10, 14, 255)
MUG_RIM_CREAM = (250, 240, 226, 255)
MUG_RIM_SHADE = (208, 190, 170, 255)
MUG_INSIDE_DARK = (40, 15, 8, 255)
MUG_OUTLINE = (64, 12, 14, 255)

COFFEE_DEEP = (30, 12, 5, 255)
COFFEE_MID = (58, 25, 10, 255)
COFFEE_EDGE = (130, 66, 26, 255)
COFFEE_CREMA = (182, 112, 54, 255)
COFFEE_SPEC = (255, 246, 232, 255)

Point = tuple[float, float]
RGBA = tuple[int, int, int, int]


def S(v: float) -> float:
    return v * SCALE


def sp(pts: Sequence[Point]) -> list[Point]:
    return [(x * SCALE, y * SCALE) for x, y in pts]


def new_layer() -> Image.Image:
    return Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))


# Reusable scratch layer for zero-allocation bbox-cropped compositing
_SCRATCH: Image.Image | None = None
_SCRATCH_DRAW: ImageDraw.ImageDraw | None = None


def _get_scratch() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    global _SCRATCH, _SCRATCH_DRAW
    if _SCRATCH is None or _SCRATCH.size != (CANVAS, CANVAS):
        _SCRATCH = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
        _SCRATCH_DRAW = ImageDraw.Draw(_SCRATCH)
    return _SCRATCH, _SCRATCH_DRAW


def blur_layer(layer: Image.Image, radius: float) -> Image.Image:
    """Fast visually-equivalent Gaussian blur via automatic downsampling for large radii."""
    r = radius * SCALE
    if r <= 0.0:
        return layer
    w, h = layer.size
    if r >= 4.0 and min(w, h) >= 32:
        factor = min(8, max(2, int(r // 2.5)))
        sw = max(4, w // factor)
        sh = max(4, h // factor)
        small = layer.resize((sw, sh), Image.Resampling.BILINEAR)
        small = small.filter(ImageFilter.GaussianBlur(radius=r / factor))
        return small.resize((w, h), Image.Resampling.BILINEAR)
    return layer.filter(ImageFilter.GaussianBlur(radius=r))


def paint_over(
    target: Image.Image,
    draw_fn: Callable[[ImageDraw.ImageDraw], None],
    alpha_scale: float = 1.0,
    blur: float = 0.0,
    mask: Image.Image | None = None,
) -> None:
    """Safely composite RGBA shapes onto target using true Porter-Duff alpha_composite.

    Uses a single reusable scratch buffer and crops tightly to the drawn bbox
    (+ blur padding) to minimize allocations and speed up filtering by 10-100x.
    """
    ov, draw = _get_scratch()
    draw_fn(draw)
    bbox = ov.getbbox()
    if bbox is None:
        return

    bx0, by0, bx1, by1 = bbox
    pad = int(math.ceil(blur * SCALE * 3.0)) + 2 if blur > 0 else 0
    cx0 = max(0, bx0 - pad)
    cy0 = max(0, by0 - pad)
    cx1 = min(CANVAS, bx1 + pad)
    cy1 = min(CANVAS, by1 + pad)

    patch = ov.crop((cx0, cy0, cx1, cy1))
    # Clear only the dirty bbox on the reusable scratch layer
    ov.paste((0, 0, 0, 0), bbox)

    if blur > 0:
        patch = blur_layer(patch, blur)
    if alpha_scale < 0.999:
        scale = alpha_scale
        patch.putalpha(patch.getchannel("A").point(lambda p: int(p * scale)))
    if mask is not None:
        mpatch = mask.crop((cx0, cy0, cx1, cy1))
        patch.putalpha(ImageChops.multiply(patch.getchannel("A"), mpatch.getchannel("A")))
    target.alpha_composite(patch, (cx0, cy0))


def composite_masked(base: Image.Image, paint: Image.Image, mask: Image.Image) -> None:
    """Composite paint onto base clipped cleanly to mask's tight bounding box."""
    bbox = mask.getbbox()
    if bbox is None:
        return
    p_crop = paint.crop(bbox)
    m_crop = mask.crop(bbox)
    p_crop.putalpha(ImageChops.multiply(p_crop.getchannel("A"), m_crop.getchannel("A")))
    base.alpha_composite(p_crop, (bbox[0], bbox[1]))


def catmull_rom_closed(points: Sequence[Point], samples_per_seg: int = 16) -> list[Point]:
    n = len(points)
    if n < 3:
        return list(points)
    out: list[Point] = []
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                2.0 * p1[0]
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                2.0 * p1[1]
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    return out


def catmull_rom_open(points: Sequence[Point], samples_per_seg: int = 14) -> list[Point]:
    n = len(points)
    if n < 3:
        return list(points)
    ext = [
        (2 * points[0][0] - points[1][0], 2 * points[0][1] - points[1][1]),
        *points,
        (2 * points[-1][0] - points[-2][0], 2 * points[-1][1] - points[-2][1]),
    ]
    out: list[Point] = []
    for i in range(1, n):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                2.0 * p1[0]
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                2.0 * p1[1]
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(points[-1])
    return out


def ellipse_pts(cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0, n: int = 56) -> list[Point]:
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    return [
        (
            cx + rx * math.cos(2.0 * math.pi * i / n) * ca - ry * math.sin(2.0 * math.pi * i / n) * sa,
            cy + rx * math.cos(2.0 * math.pi * i / n) * sa + ry * math.sin(2.0 * math.pi * i / n) * ca,
        )
        for i in range(n)
    ]


def ribbon_polygon(pts: Sequence[Point], w_start: float, w_end: float, w_mid: float | None = None) -> list[Point]:
    """Build a silky smooth closed polygon ribbon along pts with rounded caps (no beading!)."""
    if len(pts) < 2:
        return list(pts)
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = max(cum[-1], 1e-6)

    left: list[Point] = []
    right: list[Point] = []
    normals: list[Point] = []
    radii: list[float] = []
    for i, (x, y) in enumerate(pts):
        p_prev = pts[max(0, i - 1)]
        p_next = pts[min(len(pts) - 1, i + 1)]
        dx = p_next[0] - p_prev[0]
        dy = p_next[1] - p_prev[1]
        length = max(math.hypot(dx, dy), 1e-6)
        nx, ny = -dy / length, dx / length
        t = cum[i] / total
        if w_mid is None:
            w = w_start + (w_end - w_start) * t
        else:
            # Quadratic Bezier width profile for lush tapered strokes
            u = 1.0 - t
            w = u * u * w_start + 2.0 * u * t * w_mid + t * t * w_end
        r = max(0.5, 0.5 * w)
        normals.append((nx, ny))
        radii.append(r)
        left.append((x + nx * r, y + ny * r))
        right.append((x - nx * r, y - ny * r))

    # Rounded end caps
    cap_end: list[Point] = []
    enx, eny = normals[-1]
    ex, ey = pts[-1]
    er = radii[-1]
    base_ang = math.atan2(eny, enx)
    for k in range(1, 7):
        a = base_ang - math.pi * k / 7.0
        cap_end.append((ex + math.cos(a) * er, ey + math.sin(a) * er))

    cap_start: list[Point] = []
    snx, sny = normals[0]
    sx, sy = pts[0]
    sr = radii[0]
    base_ang = math.atan2(-sny, -snx)
    for k in range(1, 7):
        a = base_ang - math.pi * k / 7.0
        cap_start.append((sx + math.cos(a) * sr, sy + math.sin(a) * sr))

    return [*left, *cap_end, *reversed(right), *cap_start]


def draw_ribbon(
    target: Image.Image,
    pts: Sequence[Point],
    w_start: float,
    w_end: float,
    color: RGBA,
    w_mid: float | None = None,
    blur: float = 0.0,
) -> None:
    """Draw a smooth anti-aliased tapered ribbon composited cleanly with alpha."""
    if len(pts) < 2:
        return
    poly = ribbon_polygon(pts, w_start, w_end, w_mid)
    solid = (color[0], color[1], color[2], 255)
    alpha_scale = color[3] / 255.0
    paint_over(target, lambda d: d.polygon(poly, fill=solid), alpha_scale=alpha_scale, blur=blur)


def draw_closed_outline(target: Image.Image, pts: Sequence[Point], width: float, color: RGBA) -> None:
    """Draw a silky smooth closed outline on an isolated layer (zero vertex bumps)."""
    if len(pts) < 3:
        return
    solid = (color[0], color[1], color[2], 255)
    alpha_scale = color[3] / 255.0
    w_int = max(1, int(round(width)))
    r = width * 0.5

    def _draw(d: ImageDraw.ImageDraw) -> None:
        d.line([*pts, pts[0]], fill=solid, width=w_int, joint="curve")
        for x, y in pts[::2]:
            d.ellipse((x - r, y - r, x + r, y + r), fill=solid)

    paint_over(target, _draw, alpha_scale=alpha_scale, blur=0.35 if SCALE == 1 else 0.0)


def draw_open_stroke(target: Image.Image, pts: Sequence[Point], width: float, color: RGBA) -> None:
    draw_ribbon(target, pts, width, width, color)


def make_vertical_gradient(
    width: int,
    height: int,
    stops: Sequence[tuple[float, RGBA]],
) -> Image.Image:
    col = Image.new("RGBA", (1, height))
    px = col.load()
    for y in range(height):
        t = y / max(1, height - 1)
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t0 <= t <= t1:
                u = (t - t0) / max(1e-6, t1 - t0)
                px[0, y] = tuple(int(c0[k] + (c1[k] - c0[k]) * u) for k in range(4))
                break
    return col.resize((width, height), Image.Resampling.BILINEAR)


def draw_radial_glow(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rgb: tuple[int, int, int],
    peak_alpha: int,
    blur_radius: float = 24.0,
) -> Image.Image:
    # Render smooth radial glow at 1/8 resolution then upscale — ~64x faster, identical look!
    ds = 8
    sw, sh = max(16, CANVAS // ds), max(16, CANVAS // ds)
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    scx, scy = cx / ds, cy / ds
    srx, sry = rx / ds, ry / ds
    steps = 22
    for i in range(steps, 0, -1):
        frac = i / steps
        alpha = int(peak_alpha * ((1.0 - frac) ** 1.7))
        d.ellipse((scx - srx * frac, scy - sry * frac, scx + srx * frac, scy + sry * frac), fill=(*rgb, alpha))
    img = img.filter(ImageFilter.GaussianBlur(radius=(blur_radius * SCALE) / ds))
    return img.resize((CANVAS, CANVAS), Image.Resampling.BILINEAR)


def make_splat_polygon(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    rng: random.Random,
    lobes: int = 8,
    wobble: float = 0.24,
) -> list[Point]:
    """Generate an organic asymmetrical liquid splash blob (not a stiff circle/oval!)."""
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    ctrl: list[Point] = []
    for i in range(lobes):
        t = 2.0 * math.pi * i / lobes
        r_mult = 1.0 + rng.uniform(-wobble, wobble)
        if i % 3 == 0:
            r_mult += wobble * 0.65
        lx = rx * r_mult * math.cos(t)
        ly = ry * r_mult * math.sin(t)
        ctrl.append((S(cx + lx * ca - ly * sa), S(cy + lx * sa + ly * ca)))
    return catmull_rom_closed(ctrl, 10)


def build_background(rng: random.Random) -> Image.Image:
    bg = new_layer()
    horizon = int(S(594))

    wall = make_vertical_gradient(
        CANVAS,
        horizon + int(S(6)),
        [(0.0, WALL_DARK), (0.48, WALL_MID), (1.0, WALL_BOTTOM)],
    )
    bg.paste(wall, (0, 0))

    # Subtle wainscoting stripes on teal wall
    paint_over(
        bg,
        lambda d: [d.rectangle((S(x), 0, S(x + 44), horizon), fill=(16, 62, 74, 255)) for x in range(0, 1024, 96)],
        alpha_scale=0.36,
        blur=1.5,
    )

    # Soft aqua-teal spotlight glow behind the orange cat for instant thumbnail pop
    bg.alpha_composite(draw_radial_glow(S(380), S(330), S(430), S(360), (76, 168, 178), 140, blur_radius=34))
    # Subtle warm secondary bounce near upper-right steam zone
    bg.alpha_composite(draw_radial_glow(S(780), S(490), S(210), S(220), (54, 128, 136), 65, blur_radius=28))

    # Soft diagonal window light shaft entering upper-left (motivates cat's gaze!)
    paint_over(
        bg,
        lambda d: (
            d.polygon(sp([(-60, 0), (300, 0), (610, 610), (110, 610)]), fill=(214, 246, 236, 255)),
        ),
        alpha_scale=0.11,
        blur=38,
    )
    paint_over(
        bg,
        lambda d: (
            d.polygon(sp([(20, 0), (155, 0), (420, 610), (225, 610)]), fill=(246, 250, 230, 255)),
        ),
        alpha_scale=0.09,
        blur=30,
    )

    # Subtle baseboard trim behind table edge
    paint_over(bg, lambda d: d.rectangle((0, horizon - int(S(24)), CANVAS, horizon), fill=(16, 56, 68, 255)))
    paint_over(
        bg,
        lambda d: d.line((0, horizon - int(S(24)), CANVAS, horizon - int(S(24))), fill=(64, 136, 148, 255), width=int(S(3))),
        alpha_scale=0.55,
    )
    paint_over(
        bg,
        lambda d: d.rectangle((0, horizon - int(S(8)), CANVAS, horizon + int(S(2))), fill=(10, 34, 42, 255)),
        alpha_scale=0.58,
    )

    # Pale warm cream tabletop for huge contrast with dark coffee, paw-prints & red mug
    table = make_vertical_gradient(
        CANVAS,
        CANVAS - horizon,
        [(0.0, TABLE_TOP), (0.45, TABLE_MID), (1.0, TABLE_BOT)],
    )
    bg.paste(table, (0, horizon))

    # Subtle wood grain & perspective plank lines
    def _draw_grain(d: ImageDraw.ImageDraw) -> None:
        for y in range(612, 1020, 24):
            phase = rng.uniform(0.0, math.tau)
            amp = rng.uniform(1.0, 2.8)
            pts = [(S(x), S(y + math.sin(x * 0.0075 + phase) * amp)) for x in range(-20, 1060, 110)]
            d.line(catmull_rom_open(pts, 10), fill=(182, 152, 118, 255), width=int(S(rng.uniform(1.2, 2.4))))
        for px0, px1 in ((60, -50), (355, 295), (735, 815)):
            d.line(sp([(px0, 594), (px1, 1024)]), fill=(170, 142, 108, 255), width=int(S(2.0)))

    paint_over(bg, _draw_grain, alpha_scale=0.23, blur=1.6)

    # Soft diffused sunlight sheen washing gently across the left table (NO hard diagonal edge!)
    paint_over(
        bg,
        lambda d: d.ellipse((S(-120), S(590), S(570), S(1080)), fill=(255, 250, 238, 255)),
        alpha_scale=0.34,
        blur=48,
    )

    # Crisp table edge highlight
    paint_over(
        bg,
        lambda d: d.line((0, horizon, CANVAS, horizon), fill=(255, 248, 234, 255), width=int(S(3.5))),
        alpha_scale=0.88,
    )
    paint_over(
        bg,
        lambda d: d.line((0, horizon + int(S(3.5)), CANVAS, horizon + int(S(3.5))), fill=(176, 144, 108, 255), width=int(S(2.5))),
        alpha_scale=0.45,
    )
    return bg


def draw_cat_tail(layer: Image.Image) -> None:
    """Prim curled tabby tail wrapping neatly around the cat's left haunch."""
    tail_pts = catmull_rom_closed(
        sp([
            (182, 660),
            (116, 646),
            (62, 682),
            (46, 750),
            (74, 812),
            (146, 838),
            (242, 834),
            (284, 810),
            (278, 772),
            (236, 760),
            (168, 766),
            (126, 742),
            (132, 706),
            (172, 692),
        ]),
        samples_per_seg=14,
    )
    mask = new_layer()
    ImageDraw.Draw(mask).polygon(tail_pts, fill=(255, 255, 255, 255))

    paint = new_layer()
    ImageDraw.Draw(paint).polygon(tail_pts, fill=CAT_ORANGE)
    # Soft bottom shadow & luminous top highlight
    paint_over(paint, lambda d: d.ellipse((S(28), S(742), S(296), S(870)), fill=CAT_ORANGE_SHADE), alpha_scale=0.72, blur=10)
    draw_ribbon(
        paint,
        catmull_rom_open(sp([(162, 654), (96, 672), (66, 728), (94, 788), (176, 808)]), 12),
        S(20),
        S(14),
        (255, 178, 86, 175),
        blur=5,
    )
    # Clean tabby rings
    for spts in [
        [(108, 642), (118, 676), (104, 706)],
        [(48, 706), (92, 722), (124, 714)],
        [(44, 764), (92, 762), (126, 746)],
        [(90, 822), (128, 790), (154, 760)],
        [(162, 844), (184, 798), (190, 756)],
    ]:
        draw_ribbon(paint, catmull_rom_open(sp(spts), 10), S(21), S(11), CAT_STRIPE)

    # Cream tip
    paint_over(paint, lambda d: d.ellipse((S(236), S(758), S(294), S(828)), fill=CAT_CREAM))
    composite_masked(layer, paint, mask)
    draw_closed_outline(layer, tail_pts, S(5.5), CAT_OUTLINE)


def draw_cat_body_and_legs(layer: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Plump sitting orange tabby body with plush chest bib and seamless prim front legs."""
    body_pts = catmull_rom_closed(
        sp([
            (238, 442),
            (168, 530),
            (122, 644),
            (128, 756),
            (192, 824),
            (316, 832),
            (464, 828),
            (542, 780),
            (560, 676),
            (538, 550),
            (494, 442),
            (376, 418),
        ]),
        samples_per_seg=14,
    )
    body_mask = new_layer()
    ImageDraw.Draw(body_mask).polygon(body_pts, fill=(255, 255, 255, 255))

    paint = new_layer()
    ImageDraw.Draw(paint).polygon(body_pts, fill=CAT_ORANGE)

    # Soft directional body volume shading (NO muddy alpha holes!)
    paint_over(paint, lambda d: d.ellipse((S(62), S(520), S(320), S(868)), fill=CAT_ORANGE_SHADE), alpha_scale=0.68, blur=18)
    paint_over(paint, lambda d: d.ellipse((S(120), S(600), S(268), S(824)), fill=CAT_ORANGE_DEEP), alpha_scale=0.45, blur=16)

    # Warm sunlit rim lights on left contour and right mug-side shoulder
    draw_ribbon(paint, catmull_rom_open(sp([(188, 514), (144, 618), (138, 718), (170, 782)]), 12), S(16), S(10), (255, 206, 134, 150), blur=5)
    draw_ribbon(paint, catmull_rom_open(sp([(498, 474), (534, 578), (548, 678), (532, 756)]), 12), S(20), S(12), (255, 192, 108, 175), blur=5)

    # Tabby flank stripes
    for spts in [
        [(138, 572), (206, 554), (258, 566)],
        [(118, 636), (194, 620), (252, 636)],
        [(122, 704), (194, 688), (242, 704)],
        [(542, 562), (492, 550), (460, 564)],
        [(558, 628), (506, 616), (474, 632)],
        [(556, 696), (512, 686), (486, 700)],
    ]:
        draw_ribbon(paint, catmull_rom_open(sp(spts), 10), S(22), S(10), CAT_STRIPE)

    # Lush bright cream chest bib (extends cleanly behind upper front legs!)
    bib_pts = catmull_rom_closed(
        sp([
            (286, 444),
            (254, 512),
            (244, 586),
            (258, 668),
            (286, 722),
            (336, 742),
            (388, 748),
            (440, 738),
            (484, 706),
            (504, 632),
            (504, 536),
            (474, 448),
            (384, 424),
        ]),
        samples_per_seg=12,
    )
    paint_over(paint, lambda d: d.polygon([(x, y + S(12)) for x, y in bib_pts], fill=(138, 54, 14, 255)), alpha_scale=0.35, blur=9)
    paint_over(paint, lambda d: d.polygon(bib_pts, fill=CAT_CREAM))
    # Subtle soft contour shadow on left side of bib & under chin
    paint_over(paint, lambda d: d.ellipse((S(212), S(470), S(320), S(740)), fill=CAT_CREAM_SHADE), alpha_scale=0.52, blur=12)
    paint_over(paint, lambda d: d.ellipse((S(214), S(390), S(544), S(506)), fill=(138, 66, 32, 255)), alpha_scale=0.28, blur=12)

    composite_masked(layer, paint, body_mask)
    draw_closed_outline(layer, body_pts, S(6.0), CAT_OUTLINE)

    # --- SEAMLESS PRIM FRONT LEGS (no flat horizontal seam, natural curved fluff!) ---
    # Viewer's left leg (spotless clean angel paw)
    left_leg_pts = catmull_rom_closed(
        sp([
            (292, 650),
            (280, 718),
            (276, 774),
            (272, 814),
            (292, 836),
            (334, 840),
            (374, 832),
            (386, 804),
            (382, 748),
            (380, 686),
            (376, 650),
            (334, 646),
        ]),
        samples_per_seg=12,
    )
    # Viewer's right leg (THE GUILTY COFFEE-DRENCHED PAW!)
    right_leg_pts = catmull_rom_closed(
        sp([
            (398, 648),
            (394, 702),
            (396, 750),
            (392, 806),
            (408, 836),
            (454, 840),
            (496, 832),
            (508, 802),
            (498, 750),
            (486, 694),
            (476, 648),
            (436, 644),
        ]),
        samples_per_seg=12,
    )

    # Soft dividing crease shadow between tucked front legs
    paint_over(layer, lambda d: d.ellipse((S(370), S(652), S(408), S(844)), fill=(120, 74, 42, 255)), alpha_scale=0.34, blur=6)

    for is_right, leg_pts in ((False, left_leg_pts), (True, right_leg_pts)):
        lmask = new_layer()
        ImageDraw.Draw(lmask).polygon(leg_pts, fill=(255, 255, 255, 255))
        lp = new_layer()
        # Clean bright cream socks rising naturally into soft orange outer leg fur!
        ImageDraw.Draw(lp).polygon(leg_pts, fill=CAT_CREAM)

        if not is_right:
            # Subtle orange tabby cuff along outer edge fading cleanly into chest bib!
            paint_over(lp, lambda d: d.polygon(catmull_rom_closed(sp([(262, 650), (336, 650), (344, 720), (262, 726)]), 10), fill=CAT_ORANGE), alpha_scale=0.92, blur=8)
            paint_over(lp, lambda d: d.ellipse((S(246), S(640), S(316), S(855)), fill=CAT_CREAM_SHADE), alpha_scale=0.58, blur=9)
            draw_ribbon(lp, catmull_rom_open(sp([(276, 672), (312, 676), (338, 670)]), 8), S(14), S(6), CAT_STRIPE_SOFT, blur=1.0)
            draw_ribbon(lp, catmull_rom_open(sp([(274, 706), (310, 710), (334, 704)]), 8), S(12), S(5), CAT_STRIPE_SOFT, blur=1.0)
            # Soft seamless white chest-fluff top transition
            paint_over(lp, lambda d: d.ellipse((S(284), S(620), S(396), S(672)), fill=CAT_CREAM), alpha_scale=0.98, blur=10)
        else:
            paint_over(lp, lambda d: d.polygon(catmull_rom_closed(sp([(442, 648), (508, 648), (512, 716), (434, 708)]), 10), fill=CAT_ORANGE), alpha_scale=0.92, blur=8)
            paint_over(lp, lambda d: d.ellipse((S(382), S(640), S(424), S(855)), fill=CAT_CREAM_SHADE), alpha_scale=0.52, blur=9)
            draw_ribbon(lp, catmull_rom_open(sp([(492, 670), (460, 674), (436, 668)]), 8), S(14), S(6), CAT_STRIPE_SOFT, blur=1.0)
            draw_ribbon(lp, catmull_rom_open(sp([(496, 702), (462, 706), (438, 700)]), 8), S(12), S(5), CAT_STRIPE_SOFT, blur=1.0)
            paint_over(lp, lambda d: d.ellipse((S(384), S(618), S(482), S(672)), fill=CAT_CREAM), alpha_scale=0.98, blur=10)

        composite_masked(layer, lp, lmask)

        # Crisp outline strictly along sides & rounded toes — open seamless top!
        n_pts = len(leg_pts)
        arc_pts = leg_pts[int(n_pts * 0.05) : int(n_pts * 0.87)]
        draw_ribbon(layer, arc_pts, S(5.5), S(5.5), CAT_OUTLINE)

        if not is_right:
            for tx in (306, 334, 358):
                draw_ribbon(
                    layer,
                    catmull_rom_open(sp([(tx, 804), (tx - 2, 822), (tx + 3, 836)]), 6),
                    S(4.2),
                    S(3.4),
                    CAT_OUTLINE,
                )

    right_paw_mask = new_layer()
    ImageDraw.Draw(right_paw_mask).polygon(right_leg_pts, fill=(255, 255, 255, 255))
    return body_mask, right_paw_mask


def draw_cat_head(layer: Image.Image) -> Image.Image:
    """Huge adorable orange tabby head with iconic innocent 'Who, me?' denial."""
    left_ear = catmull_rom_closed(sp([(184, 224), (164, 92), (194, 54), (242, 70), (314, 140)]), 14)
    right_ear = catmull_rom_closed(sp([(432, 138), (498, 62), (546, 48), (578, 86), (566, 218)]), 14)

    for is_right, ear_pts in ((False, left_ear), (True, right_ear)):
        emask = new_layer()
        ImageDraw.Draw(emask).polygon(ear_pts, fill=(255, 255, 255, 255))
        ep = new_layer()
        ImageDraw.Draw(ep).polygon(ear_pts, fill=CAT_ORANGE)
        if is_right:
            paint_over(ep, lambda d: d.polygon(sp([(518, 44), (588, 68), (580, 226), (528, 206)]), fill=CAT_ORANGE_LIGHT), alpha_scale=0.85, blur=6)
            inner = catmull_rom_closed(sp([(458, 142), (506, 82), (538, 76), (554, 112), (542, 196)]), 10)
            inner2 = catmull_rom_closed(sp([(486, 146), (514, 96), (536, 100), (538, 176)]), 8)
            tuft = catmull_rom_closed(sp([(472, 142), (512, 126), (504, 152), (528, 146), (518, 174), (468, 178)]), 6)
        else:
            paint_over(ep, lambda d: d.polygon(sp([(154, 80), (206, 46), (208, 226), (160, 226)]), fill=CAT_ORANGE_SHADE), alpha_scale=0.72, blur=6)
            inner = catmull_rom_closed(sp([(206, 196), (190, 110), (204, 78), (236, 86), (288, 144)]), 10)
            inner2 = catmull_rom_closed(sp([(216, 178), (212, 104), (236, 102), (266, 148)]), 8)
            tuft = catmull_rom_closed(sp([(258, 146), (226, 132), (234, 156), (212, 154), (224, 180), (270, 182)]), 6)
        paint_over(ep, lambda d: d.polygon(inner, fill=EAR_PINK))
        paint_over(ep, lambda d: d.polygon(inner2, fill=EAR_PINK_DEEP), alpha_scale=0.75, blur=3)
        paint_over(ep, lambda d: d.polygon(tuft, fill=CAT_CREAM))
        composite_masked(layer, ep, emask)
        draw_closed_outline(layer, ear_pts, S(6.0), CAT_OUTLINE)

    # Plump fluffy head silhouette (softer rounded cheek tufts!)
    head_pts = catmull_rom_closed(
        sp([
            (374, 116),
            (268, 134),
            (194, 192),
            (158, 268),
            (136, 314),
            (154, 344),
            (146, 376),
            (196, 424),
            (284, 466),
            (378, 474),
            (476, 462),
            (558, 418),
            (608, 372),
            (594, 338),
            (618, 304),
            (592, 256),
            (552, 182),
            (476, 128),
        ]),
        samples_per_seg=14,
    )
    head_mask = new_layer()
    ImageDraw.Draw(head_mask).polygon(head_pts, fill=(255, 255, 255, 255))

    hp = new_layer()
    ImageDraw.Draw(hp).polygon(head_pts, fill=CAT_ORANGE)

    # Rich luminous marmalade facial shading (zero alpha holes!)
    paint_over(hp, lambda d: d.ellipse((S(96), S(200), S(320), S(496)), fill=CAT_ORANGE_SHADE), alpha_scale=0.52, blur=24)
    paint_over(hp, lambda d: d.ellipse((S(250), S(96), S(590), S(320)), fill=CAT_ORANGE_HI), alpha_scale=0.45, blur=24)
    # Warm sunlit crown & right-cheek rim light
    draw_ribbon(
        hp,
        catmull_rom_open(sp([(444, 130), (526, 168), (582, 244), (602, 300)]), 10),
        S(18),
        S(10),
        (255, 212, 132, 165),
        blur=4,
    )

    # Crisp marmalade forehead "M" tabby stripes
    for mpts in [
        [(374, 122), (375, 174), (374, 206)],
        [(334, 126), (344, 174), (348, 202)],
        [(416, 124), (406, 172), (400, 198)],
        [(290, 144), (312, 180), (324, 204)],
        [(458, 140), (434, 178), (422, 202)],
    ]:
        draw_ribbon(hp, catmull_rom_open(sp(mpts), 10), S(20), S(9), CAT_STRIPE)

    # Cheek tabby markings
    for cpts in [
        [(162, 266), (204, 274), (228, 286)],
        [(150, 314), (194, 316), (222, 322)],
        [(586, 260), (546, 270), (522, 282)],
        [(596, 306), (552, 310), (524, 318)],
    ]:
        draw_ribbon(hp, catmull_rom_open(sp(cpts), 10), S(16), S(7), CAT_STRIPE)

    # Bright fluffy cream muzzle pad
    muzzle_pts = catmull_rom_closed(
        sp([
            (374, 324),
            (322, 344),
            (254, 384),
            (266, 434),
            (324, 466),
            (380, 472),
            (442, 464),
            (494, 428),
            (500, 380),
            (428, 342),
        ]),
        samples_per_seg=12,
    )
    paint_over(hp, lambda d: d.polygon(muzzle_pts, fill=CAT_CREAM))
    # Subtle soft chin shadow
    paint_over(hp, lambda d: d.ellipse((S(310), S(434), S(448), S(486)), fill=CAT_CREAM_SHADE), alpha_scale=0.68, blur=8)

    # Bright rosy innocent blush ovals under both eyes!
    paint_over(
        hp,
        lambda d: (
            d.ellipse((S(186), S(348), S(278), S(400)), fill=(*BLUSH_RGB, 255)),
            d.ellipse((S(472), S(342), S(564), S(394)), fill=(*BLUSH_RGB, 255)),
        ),
        alpha_scale=0.58,
        blur=12,
    )

    composite_masked(layer, hp, head_mask)
    draw_closed_outline(layer, head_pts, S(6.2), CAT_OUTLINE)

    # --- HUGE ROUND GLOSSY EYES (STRONG SIDE-EYE AWAY TO UPPER-LEFT!) ---
    eye_specs = [
        # (cx, cy, rx, ry, gaze_dx, gaze_dy)
        (292, 294, 66, 70, -21, -13),
        (458, 288, 66, 70, -21, -13),
    ]
    for cx, cy, rx, ry, gdx, gdy in eye_specs:
        # Soft warm socket contour shadow
        paint_over(
            layer,
            lambda d, cx=cx, cy=cy, rx=rx, ry=ry: d.ellipse(
                (S(cx - rx - 7), S(cy - ry - 6), S(cx + rx + 7), S(cy + ry + 6)),
                fill=(136, 52, 16, 255),
            ),
            alpha_scale=0.32,
            blur=7,
        )

        epoly = ellipse_pts(S(cx), S(cy), S(rx), S(ry))
        emask = new_layer()
        ImageDraw.Draw(emask).polygon(epoly, fill=(255, 255, 255, 255))

        epaint = new_layer()
        ImageDraw.Draw(epaint).polygon(epoly, fill=EYE_SCLERA)
        # Soft cool top lid cast shadow inside sclera
        paint_over(
            epaint,
            lambda d, cx=cx, cy=cy, rx=rx, ry=ry: d.ellipse(
                (S(cx - rx - 10), S(cy - ry - 26), S(cx + rx + 10), S(cy - ry + 26)),
                fill=(186, 198, 206, 255),
            ),
            alpha_scale=0.45,
            blur=7,
        )

        ix, iy = cx + gdx, cy + gdy
        ir_r = 45
        paint_over(epaint, lambda d, ix=ix, iy=iy: d.ellipse((S(ix - ir_r), S(iy - ir_r), S(ix + ir_r), S(iy + ir_r)), fill=EYE_IRIS_OUTER))
        paint_over(epaint, lambda d, ix=ix, iy=iy: d.ellipse((S(ix - ir_r + 5), S(iy - ir_r + 9), S(ix + ir_r - 5), S(iy + ir_r - 3)), fill=EYE_IRIS_INNER))
        paint_over(
            epaint,
            lambda d, ix=ix, iy=iy: d.ellipse((S(ix - ir_r - 2), S(iy - ir_r - 8), S(ix + ir_r + 2), S(iy - 2)), fill=(28, 76, 42, 255)),
            alpha_scale=0.42,
            blur=4,
        )
        # Massive innocent black pupil
        pr = 31
        paint_over(epaint, lambda d, ix=ix, iy=iy: d.ellipse((S(ix - pr), S(iy - pr), S(ix + pr), S(iy + pr)), fill=EYE_PUPIL))
        # Sparkling Puss-in-Boots catchlights
        paint_over(
            epaint,
            lambda d, ix=ix, iy=iy: (
                d.ellipse((S(ix - 21), S(iy - 23), S(ix + 1), S(iy - 1)), fill=(255, 255, 255, 255)),
                d.ellipse((S(ix + 9), S(iy + 10), S(ix + 21), S(iy + 22)), fill=(255, 255, 255, 240)),
                d.ellipse((S(ix - 24), S(iy + 6), S(ix - 17), S(iy + 13)), fill=(255, 255, 255, 200)),
            ),
        )

        composite_masked(layer, epaint, emask)
        draw_closed_outline(layer, epoly, S(4.8), CAT_OUTLINE)
        # Smooth exact-contour upper eyelid sweep (zero glasses-frame corners!)
        lid_pts = [
            (S(cx + rx * math.cos(math.radians(a))), S(cy + ry * math.sin(math.radians(a)) - 1.2))
            for a in range(-162, -16, 4)
        ]
        draw_ribbon(layer, lid_pts, S(4.5), S(5.5), (50, 20, 10, 255), w_mid=S(11.0))

    # --- RAISED, SOFT PLEADING INNOCENT EYEBROWS ("Who, me??") ---
    lbrow = catmull_rom_open(sp([(218, 208), (254, 180), (308, 170), (344, 182)]), 10)
    rbrow = catmull_rom_open(sp([(526, 200), (490, 174), (436, 166), (402, 178)]), 10)
    draw_ribbon(layer, lbrow, S(6.5), S(10.5), CAT_OUTLINE, w_mid=S(11.0))
    draw_ribbon(layer, rbrow, S(6.5), S(10.5), CAT_OUTLINE, w_mid=S(11.0))

    # --- NOSE & PRIM LITTLE "ω" MOUTH ---
    nose_pts = catmull_rom_closed(sp([(352, 356), (376, 352), (400, 356), (384, 380), (376, 384), (368, 380)]), 10)
    paint_over(layer, lambda d: d.polygon(nose_pts, fill=NOSE_PINK))
    paint_over(layer, lambda d: d.ellipse((S(363), S(356), S(380), S(366)), fill=(255, 206, 202, 255)), alpha_scale=0.72)
    draw_closed_outline(layer, nose_pts, S(3.8), CAT_OUTLINE)

    lmouth = catmull_rom_open(sp([(376, 384), (374, 405), (355, 419), (336, 411)]), 10)
    rmouth = catmull_rom_open(sp([(376, 384), (378, 405), (397, 417), (416, 407)]), 10)
    draw_open_stroke(layer, lmouth, S(4.8), CAT_OUTLINE)
    draw_open_stroke(layer, rmouth, S(4.8), CAT_OUTLINE)

    # Whisker follicle dots
    paint_over(
        layer,
        lambda d: [
            d.ellipse((S(dx - 3.2), S(dy - 3.2), S(dx + 3.2), S(dy + 3.2)), fill=(166, 110, 76, 255))
            for dx, dy in ((310, 388), (326, 396), (306, 408), (442, 384), (426, 392), (446, 404))
        ],
        alpha_scale=0.65,
    )

    # Crisp curving cream whiskers
    whiskers = [
        [(296, 386), (206, 366), (112, 364)],
        [(292, 400), (196, 400), (104, 418)],
        [(298, 414), (210, 428), (134, 464)],
        [(456, 382), (552, 360), (640, 356)],
        [(460, 396), (556, 392), (646, 406)],
        [(452, 410), (540, 426), (610, 458)],
    ]
    for wpts in whiskers:
        curve = catmull_rom_open(sp(wpts), 12)
        aa = 0.45 if SCALE == 1 else 0.0
        draw_ribbon(layer, curve, S(5.6), S(2.8), (88, 44, 24, 145), blur=aa)
        draw_ribbon(layer, curve, S(3.4), S(1.6), (255, 250, 240, 250), blur=aa)

    return head_mask


def draw_coffee_spill_and_mug(layer: Image.Image) -> None:
    """Enlarged freshly toppled cherry-red ceramic mug spilling silky hot espresso."""
    # --- 1. ORGANIC GLOSSY ESPRESSO PUDDLE ---
    puddle_pts = catmull_rom_closed(
        sp([
            (674, 658),
            (626, 680),
            (588, 728),
            (604, 774),
            (658, 804),
            (726, 838),
            (812, 858),
            (906, 846),
            (976, 802),
            (998, 738),
            (964, 678),
            (902, 646),
            (818, 636),
            (730, 644),
        ]),
        samples_per_seg=14,
    )
    pmask = new_layer()
    ImageDraw.Draw(pmask).polygon(puddle_pts, fill=(255, 255, 255, 255))

    # Subtle wet amber edge bleed outside puddle
    paint_over(layer, lambda d: d.polygon(puddle_pts, fill=(138, 72, 32, 255)), alpha_scale=0.55, blur=3.5)

    pp = new_layer()
    ImageDraw.Draw(pp).polygon(puddle_pts, fill=COFFEE_EDGE)
    inset_pts = [(S(795) + (x - S(795)) * 0.94, S(742) + (y - S(742)) * 0.91) for x, y in puddle_pts]
    paint_over(pp, lambda d: d.polygon(inset_pts, fill=COFFEE_MID))
    deep_pts = [(S(760) + (x - S(760)) * 0.72, S(728) + (y - S(728)) * 0.68) for x, y in puddle_pts]
    paint_over(pp, lambda d: d.polygon(deep_pts, fill=COFFEE_DEEP))

    # Silky smooth crema swirls (ZERO beading!)
    draw_ribbon(
        pp,
        catmull_rom_open(sp([(658, 712), (682, 764), (760, 796), (854, 784)]), 14),
        S(10),
        S(2),
        (190, 118, 56, 130),
        w_mid=S(14),
        blur=1.5,
    )
    draw_ribbon(
        pp,
        catmull_rom_open(sp([(740, 822), (836, 840), (924, 816)]), 14),
        S(7),
        S(2),
        (182, 110, 50, 115),
        w_mid=S(11),
        blur=1.5,
    )

    # Warm cherry-red ceramic bounce shimmer reflected inside the fresh dark espresso!
    paint_over(pp, lambda d: d.ellipse((S(696), S(656), S(920), S(748)), fill=(214, 54, 40, 255)), alpha_scale=0.38, blur=14)

    # Crisp window specular crescent reflections on liquid surface
    paint_over(
        pp,
        lambda d: (
            d.polygon(catmull_rom_closed(sp([(632, 742), (656, 732), (684, 750), (652, 766)]), 10), fill=COFFEE_SPEC),
            d.polygon(catmull_rom_closed(sp([(892, 792), (948, 764), (964, 778), (906, 810)]), 10), fill=COFFEE_SPEC),
            d.ellipse((S(762), S(812), S(788), S(824)), fill=COFFEE_SPEC),
        ),
        alpha_scale=0.80,
    )
    composite_masked(layer, pp, pmask)

    # Scattered small fresh coffee splash dots around puddle
    for dx, dy, rx, ry in (
        (574, 710, 9.5, 6.0),
        (558, 736, 5.2, 3.8),
        (596, 808, 10.5, 6.5),
        (632, 824, 6.0, 4.2),
        (736, 872, 7.5, 5.0),
        (878, 878, 9.5, 5.8),
        (964, 846, 7.5, 4.8),
        (990, 672, 6.5, 4.5),
        (628, 642, 6.5, 4.2),
    ):
        paint_over(
            layer,
            lambda d, dx=dx, dy=dy, rx=rx, ry=ry: (
                d.ellipse((S(dx - rx), S(dy - ry), S(dx + rx), S(dy + ry)), fill=COFFEE_MID),
                d.ellipse((S(dx - rx * 0.48), S(dy - ry * 0.52), S(dx - rx * 0.02), S(dy - ry * 0.08)), fill=COFFEE_SPEC),
            ),
        )

    # Grounded contact shadow beneath the toppled mug
    paint_over(layer, lambda d: d.ellipse((S(686), S(640), S(976), S(726)), fill=(26, 10, 5, 255)), alpha_scale=0.62, blur=12)

    # --- 2. ENLARGED CHERRY-RED CERAMIC MUG (TOPPLED ON ITS SIDE!) ---
    handle_outer = catmull_rom_closed(
        sp([
            (768, 496),
            (772, 420),
            (836, 386),
            (906, 412),
            (932, 480),
            (918, 548),
            (886, 542),
            (896, 482),
            (876, 438),
            (836, 424),
            (806, 448),
            (806, 498),
        ]),
        samples_per_seg=12,
    )
    hmask = new_layer()
    ImageDraw.Draw(hmask).polygon(handle_outer, fill=(255, 255, 255, 255))
    hp = new_layer()
    ImageDraw.Draw(hp).polygon(handle_outer, fill=MUG_RED)
    hhl = catmull_rom_open(sp([(788, 446), (828, 400), (886, 416), (912, 470)]), 12)
    draw_ribbon(hp, hhl, S(14), S(9), MUG_RED_BRIGHT, w_mid=S(16))
    draw_ribbon(hp, hhl, S(6), S(3), (255, 192, 180, 210), w_mid=S(7))
    composite_masked(layer, hp, hmask)
    draw_closed_outline(layer, handle_outer, S(5.5), MUG_OUTLINE)

    barrel_pts = catmull_rom_closed(
        sp([
            (730, 484),
            (848, 496),
            (950, 520),
            (974, 566),
            (968, 646),
            (930, 692),
            (824, 698),
            (708, 684),
            (684, 640),
            (688, 542),
        ]),
        samples_per_seg=12,
    )
    bmask = new_layer()
    ImageDraw.Draw(bmask).polygon(barrel_pts, fill=(255, 255, 255, 255))
    bp = new_layer()
    ImageDraw.Draw(bp).polygon(barrel_pts, fill=MUG_RED)

    # Smooth curved underside shading
    paint_over(bp, lambda d: d.polygon(catmull_rom_closed(sp([(680, 616), (824, 632), (982, 624), (982, 720), (678, 720)]), 10), fill=MUG_RED_SHADE), alpha_scale=0.90, blur=8)
    paint_over(bp, lambda d: d.polygon(catmull_rom_closed(sp([(680, 664), (824, 676), (968, 664), (968, 722), (678, 722)]), 10), fill=MUG_RED_DEEP), alpha_scale=0.88, blur=6)

    # Silky curved ceramic gloss bar (ZERO beading!)
    gloss_band = catmull_rom_closed(sp([(748, 510), (928, 538), (934, 564), (744, 536)]), 10)
    paint_over(bp, lambda d: d.polygon(gloss_band, fill=MUG_RED_BRIGHT))
    draw_ribbon(
        bp,
        catmull_rom_open(sp([(760, 522), (848, 534), (918, 548)]), 12),
        S(11),
        S(6),
        (255, 224, 214, 225),
        w_mid=S(13),
    )
    # Soft warm bounce strip along lower ceramic belly
    draw_ribbon(
        bp,
        catmull_rom_open(sp([(746, 672), (838, 682), (914, 672)]), 10),
        S(8),
        S(6),
        (232, 92, 78, 125),
        blur=2.5,
    )
    composite_masked(layer, bp, bmask)
    draw_closed_outline(layer, barrel_pts, S(6.0), MUG_OUTLINE)

    # Thick elliptical cream-rimmed mug mouth facing viewer-left into spill
    rim_outer = ellipse_pts(S(712), S(586), S(45), S(102), angle_deg=6)
    rim_inner = ellipse_pts(S(718), S(586), S(32), S(87), angle_deg=6)
    paint_over(layer, lambda d: d.polygon(rim_outer, fill=MUG_RIM_CREAM))
    draw_closed_outline(layer, rim_outer, S(5.5), MUG_OUTLINE)

    imask = new_layer()
    ImageDraw.Draw(imask).polygon(rim_inner, fill=(255, 255, 255, 255))
    ip = new_layer()
    ImageDraw.Draw(ip).polygon(rim_inner, fill=MUG_RIM_SHADE)
    paint_over(ip, lambda d: d.ellipse((S(694), S(512), S(778), S(676)), fill=MUG_INSIDE_DARK))
    # Remaining tilted espresso pool inside mouth
    paint_over(
        ip,
        lambda d: d.polygon(catmull_rom_closed(sp([(678, 586), (730, 598), (764, 628), (744, 680), (688, 670)]), 10), fill=COFFEE_DEEP),
    )
    draw_ribbon(ip, catmull_rom_open(sp([(692, 600), (724, 610), (748, 626)]), 10), S(5.0), S(3.0), (186, 114, 56, 200))
    composite_masked(layer, ip, imask)
    draw_closed_outline(layer, rim_inner, S(3.2), (108, 68, 52, 205))

    # --- 3. SILKY POURING LIQUID TONGUE CONNECTING MUG TO PUDDLE ---
    pour_pts = catmull_rom_closed(
        sp([
            (698, 596),
            (676, 616),
            (654, 658),
            (646, 706),
            (654, 738),
            (714, 742),
            (736, 718),
            (734, 668),
            (736, 622),
            (718, 596),
        ]),
        samples_per_seg=14,
    )
    paint_over(layer, lambda d: d.polygon(pour_pts, fill=COFFEE_MID))
    pour_core = catmull_rom_closed(
        sp([(706, 612), (682, 642), (674, 694), (684, 728), (720, 724), (722, 672)]),
        12,
    )
    paint_over(layer, lambda d: d.polygon(pour_core, fill=COFFEE_DEEP))
    # Silky curved window highlight ribbon gliding down the pour stream!
    draw_ribbon(
        layer,
        catmull_rom_open(sp([(700, 614), (680, 648), (674, 694)]), 12),
        S(9.0),
        S(2.5),
        (255, 244, 224, 225),
        w_mid=S(7.5),
    )


def draw_paw_print(
    target: Image.Image,
    cx: float,
    cy: float,
    scale: float,
    angle_deg: float,
    alpha: int,
) -> None:
    """Stamp an unmistakable chunky cat paw-print with toe beans aimed along angle_deg."""
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def xform(lx: float, ly: float) -> Point:
        return (S((lx * ca - ly * sa) * scale + cx), S((lx * sa + ly * ca) * scale + cy))

    pad_local = [
        (0, 14), (-16, 18), (-24, 8), (-18, -6), (-8, -11),
        (0, -13), (8, -11), (18, -6), (24, 8), (16, 18),
    ]
    pad_pts = catmull_rom_closed([xform(px, py) for px, py in pad_local], 8)
    pad_bleed = catmull_rom_closed([xform(px * 1.11, py * 1.11) for px, py in pad_local], 8)

    toes = [
        (-22, -16, 8.2, 10.6, -24),
        (-8, -28, 8.4, 11.4, -8),
        (8, -28, 8.4, 11.4, 8),
        (22, -16, 8.2, 10.6, 24),
    ]

    # Subtle outer wet amber bleed
    def _bleed(d: ImageDraw.ImageDraw) -> None:
        d.polygon(pad_bleed, fill=(138, 72, 30, 255))
        for tx, ty, rx, ry, tang in toes:
            tcx, tcy = xform(tx, ty)
            d.polygon(ellipse_pts(tcx, tcy, S(rx * scale * 1.14), S(ry * scale * 1.14), angle_deg + tang, 22), fill=(138, 72, 30, 255))

    paint_over(target, _bleed, alpha_scale=(alpha / 255.0) * 0.48, blur=0.8)

    # Rich crisp espresso paw pad & toe beans
    def _core(d: ImageDraw.ImageDraw) -> None:
        d.polygon(pad_pts, fill=COFFEE_MID)
        for tx, ty, rx, ry, tang in toes:
            tcx, tcy = xform(tx, ty)
            d.polygon(ellipse_pts(tcx, tcy, S(rx * scale), S(ry * scale), angle_deg + tang, 22), fill=COFFEE_MID)

    paint_over(target, _core, alpha_scale=alpha / 255.0)

    # Tiny subtle wet gloss glint on upper-left of main pad and toe beans
    if alpha > 170:
        def _gloss(d: ImageDraw.ImageDraw) -> None:
            hx, hy = xform(-6, -1)
            d.ellipse((hx - S(3.8 * scale), hy - S(2.5 * scale), hx + S(3.8 * scale), hy + S(2.5 * scale)), fill=COFFEE_SPEC)
            for tx, ty, _, _, _ in toes:
                hx, hy = xform(tx - 2.0, ty - 2.6)
                d.ellipse((hx - S(1.8 * scale), hy - S(1.5 * scale), hx + S(1.8 * scale), hy + S(1.5 * scale)), fill=COFFEE_SPEC)

        paint_over(target, _gloss, alpha_scale=(alpha / 255.0) * 0.56)


def draw_evidence(
    layer: Image.Image,
    head_mask: Image.Image,
    body_mask: Image.Image,
    right_paw_mask: Image.Image,
    rng: random.Random,
) -> None:
    """The Smoking Gun: crisp paw-print trail, drenched dripping paw, organic coffee splashes."""
    # --- 1. UNMISTAKABLE 4-PRINT COFFEE TRAIL FROM SPILL EDGE -> SOAKED PAW ---
    prints = [
        (716, 868, 0.90, -124, 248),  # emerging straight from the coffee puddle
        (648, 922, 0.96, -108, 240),
        (558, 944, 0.98, -70, 234),
        (456, 916, 0.96, -20, 246),   # cleanly separated below the soaked paw & dripping drop!
    ]
    for px, py, sc, ang, al in prints:
        draw_paw_print(layer, px, py, sc, ang, al)

    # --- 2. SMALL FRESH POOL & SPLASH RING BELOW THE DRIPPING PAW ---
    # Lifted paw ends at y≈840, leaving a bright crisp cream stage for hanging drips & falling drop!
    under_paw = catmull_rom_closed(
        sp([(398, 840), (420, 830), (476, 830), (514, 840), (510, 854), (476, 862), (422, 858), (394, 850)]),
        10,
    )
    paint_over(layer, lambda d: d.polygon(under_paw, fill=(138, 70, 28, 255)), alpha_scale=0.62, blur=1.2)
    inner_pool = [(S(454) + (x - S(454)) * 0.88, S(845) + (y - S(845)) * 0.82) for x, y in under_paw]
    paint_over(layer, lambda d: d.polygon(inner_pool, fill=COFFEE_DEEP))
    paint_over(layer, lambda d: d.ellipse((S(422), S(840), S(444), S(847)), fill=COFFEE_SPEC), alpha_scale=0.68)

    # Fresh splash dot directly beneath the mid-air falling drop (clean cream gap around it!)
    paint_over(layer, lambda d: d.ellipse((S(500), S(882), S(528), S(894)), fill=COFFEE_MID))
    paint_over(layer, lambda d: d.ellipse((S(506), S(885), S(516), S(889)), fill=COFFEE_SPEC), alpha_scale=0.72)

    # --- 3. RIGHT FRONT PAW DRENCHED IN GLOSSY ESPRESSO ---
    wet_paw = new_layer()
    drench_pts = catmull_rom_closed(
        sp([
            (384, 728),
            (404, 744),
            (418, 720),
            (434, 754),
            (450, 714),
            (468, 748),
            (484, 722),
            (504, 738),
            (518, 846),
            (382, 846),
        ]),
        10,
    )
    # Translucent amber wet-fur capillary stain creeping slightly up the white sock!
    paint_over(wet_paw, lambda d: d.polygon([(x, y - S(12)) for x, y in drench_pts], fill=(156, 82, 34, 255)), alpha_scale=0.62, blur=2.2)
    paint_over(wet_paw, lambda d: d.polygon(drench_pts, fill=COFFEE_MID))
    paint_over(
        wet_paw,
        lambda d: d.polygon(catmull_rom_closed(sp([(386, 762), (448, 754), (512, 760), (518, 846), (384, 846)]), 10), fill=COFFEE_DEEP),
    )
    # Subtle wet toe dividers so the paw shape still reads unmistakably as a cat paw!
    for tx in (428, 454, 480):
        draw_ribbon(
            wet_paw,
            catmull_rom_open(sp([(tx, 804), (tx - 2, 820), (tx + 3, 834)]), 6),
            S(4.6),
            S(3.4),
            (18, 6, 3, 255),
        )
    # Contoured liquid specular reflections (curved, glossy — reads WET espresso, not brown fur!)
    draw_ribbon(wet_paw, catmull_rom_open(sp([(480, 750), (492, 780), (488, 808)]), 10), S(9.0), S(3.0), (255, 244, 224, 200), w_mid=S(8.5))
    draw_ribbon(wet_paw, catmull_rom_open(sp([(414, 758), (416, 778), (420, 796)]), 10), S(6.5), S(2.5), (255, 244, 224, 130), w_mid=S(5.5))
    paint_over(wet_paw, lambda d: d.ellipse((S(472), S(814), S(488), S(824)), fill=COFFEE_SPEC), alpha_scale=0.72)

    composite_masked(layer, wet_paw, right_paw_mask)

    # Thick glossy hanging coffee drips right off the soaked paw cuff & toes!
    for hdpts in [
        [(498, 808), (512, 828), (513, 844), (504, 852), (496, 842), (494, 824)],
        [(460, 824), (468, 840), (464, 854), (454, 854), (450, 840)],
        [(412, 824), (418, 838), (414, 848), (404, 846), (402, 834)],
    ]:
        poly = catmull_rom_closed(sp(hdpts), 8)
        paint_over(layer, lambda d, poly=poly: d.polygon(poly, fill=COFFEE_DEEP))
        cx, cy = hdpts[2]
        paint_over(layer, lambda d, cx=cx, cy=cy: d.ellipse((S(cx - 5.2), S(cy - 9.0), S(cx - 1.5), S(cy - 3.6)), fill=COFFEE_SPEC), alpha_scale=0.80)

    # Plump mid-air falling teardrop clearly suspended over clean cream!
    mid_drop = catmull_rom_closed(
        sp([(514, 850), (522, 864), (520, 874), (514, 878), (508, 874), (506, 864)]),
        8,
    )
    paint_over(layer, lambda d: d.polygon(mid_drop, fill=COFFEE_MID))
    paint_over(layer, lambda d: d.ellipse((S(510), S(864), S(515), S(870)), fill=COFFEE_SPEC), alpha_scale=0.84)

    # --- 4. NATURAL ORGANIC COFFEE SPLASHES ON WHITE CHEST BIB (CLEAR OF LEG SEAM!) ---
    chest_splat = new_layer()
    chest_blobs = [
        (456, 534, 24, 15, -24, 10, 0.28),
        (428, 560, 10, 7.5, 18, 8, 0.22),
        (484, 558, 9.5, 7.0, -22, 8, 0.22),
        (400, 520, 8.0, 5.0, -26, 7, 0.22),
        (486, 506, 6.5, 4.8, -32, 7, 0.22),
        (382, 552, 5.5, 4.2, -18, 7, 0.20),
        (418, 492, 5.2, 3.8, -24, 6, 0.20),
        (492, 588, 5.8, 7.2, -8, 7, 0.22),
    ]
    for sx, sy, rx, ry, rot, lobes, wob in chest_blobs:
        poly = make_splat_polygon(sx, sy, rx, ry, rot, rng, lobes=lobes, wobble=wob)
        paint_over(chest_splat, lambda d, poly=poly: d.polygon(poly, fill=COFFEE_MID))
        if rx > 9:
            paint_over(
                chest_splat,
                lambda d, sx=sx, sy=sy, rx=rx, ry=ry: d.ellipse(
                    (S(sx - rx * 0.45), S(sy - ry * 0.45), S(sx - rx * 0.12), S(sy - ry * 0.10)),
                    fill=COFFEE_SPEC,
                ),
                alpha_scale=0.60,
            )

    # Single bold curved espresso drip + one slender shorter drip (organic, not mushroom-like!)
    draw_ribbon(chest_splat, catmull_rom_open(sp([(454, 536), (458, 564), (456, 594)]), 10), S(10), S(7), COFFEE_DEEP, w_mid=S(5.5))
    paint_over(chest_splat, lambda d: d.ellipse((S(451), S(590), S(462), S(602)), fill=COFFEE_DEEP))
    paint_over(chest_splat, lambda d: d.ellipse((S(453.5), S(592), S(457), S(596)), fill=COFFEE_SPEC), alpha_scale=0.65)
    draw_ribbon(chest_splat, catmull_rom_open(sp([(470, 542), (474, 560), (476, 578)]), 10), S(6.5), S(5.0), COFFEE_DEEP, w_mid=S(4.0))
    # Tiny crisp flick arcs radiating from mug side
    for fpts in [
        [(470, 526), (488, 512)],
        [(438, 526), (414, 512)],
        [(466, 542), (486, 550)],
    ]:
        draw_ribbon(chest_splat, fpts, S(6), S(2), COFFEE_MID)
    composite_masked(layer, chest_splat, body_mask)

    # --- 5. CHEEKY ORGANIC COFFEE SPLASHES ON MUG-SIDE CHEEK ---
    cheek_splat = new_layer()
    cheek_blobs = [
        (522, 384, 15, 9.5, -24, 9, 0.28),
        (548, 362, 8.5, 5.5, -34, 7, 0.24),
        (494, 412, 9.5, 11, 14, 8, 0.24),
        (534, 422, 6.5, 7.5, -8, 7, 0.22),
        (474, 376, 5.2, 4.0, -20, 6, 0.22),
        (410, 392, 5.2, 3.8, -14, 6, 0.18),  # tiny comedic speck near nose!
    ]
    for sx, sy, rx, ry, rot, lobes, wob in cheek_blobs:
        poly = make_splat_polygon(sx, sy, rx, ry, rot, rng, lobes=lobes, wobble=wob)
        paint_over(cheek_splat, lambda d, poly=poly: d.polygon(poly, fill=COFFEE_DEEP))
        if rx > 7:
            paint_over(
                cheek_splat,
                lambda d, sx=sx, sy=sy, rx=rx, ry=ry: d.ellipse(
                    (S(sx - rx * 0.44), S(sy - ry * 0.46), S(sx - rx * 0.14), S(sy - ry * 0.12)),
                    fill=COFFEE_SPEC,
                ),
                alpha_scale=0.60,
            )
    draw_ribbon(cheek_splat, catmull_rom_open(sp([(518, 388), (514, 408), (512, 428)]), 8), S(7), S(5), COFFEE_DEEP, w_mid=S(4))
    composite_masked(layer, cheek_splat, head_mask)

    # Tiny glossy coffee drop clinging onto the tip of the mug-side whisker!
    w_drop = catmull_rom_closed(sp([(624, 394), (631, 404), (628, 414), (622, 417), (617, 413), (618, 402)]), 8)
    paint_over(layer, lambda d: d.polygon(w_drop, fill=COFFEE_DEEP))
    paint_over(layer, lambda d: d.ellipse((S(620), S(406), S(624), S(410)), fill=COFFEE_SPEC), alpha_scale=0.82)


def draw_steam_wisps(layer: Image.Image) -> None:
    """Delicate curling warm steam rising from the fresh mug & spill against the teal wall."""
    wisps = [
        ([(706, 514), (678, 444), (716, 368), (682, 294), (712, 224)], 22, 4, 26, 128),
        ([(764, 480), (796, 406), (756, 326), (802, 248), (776, 182)], 18, 3, 22, 112),
        ([(868, 628), (902, 548), (866, 472), (906, 398)], 15, 3, 18, 86),
    ]
    for pts, ws, we, wm, alpha in wisps:
        curve = catmull_rom_open(sp(pts), 14)
        draw_ribbon(layer, curve, S(ws), S(we), (246, 250, 244, alpha), w_mid=S(wm), blur=8.0)


def apply_smooth_vignette(img: Image.Image) -> Image.Image:
    """Silky true radial vignette rendered at 1/8 resolution for blazing speed."""
    w, h = img.size
    ds = 8
    sw, sh = max(16, w // ds), max(16, h // ds)
    mask = Image.new("L", (sw, sh), 255)
    d = ImageDraw.Draw(mask)
    cx, cy = sw * 0.5, sh * 0.48
    steps = 16
    for i in range(steps):
        frac = 1.0 - (i / steps) * 0.52
        rx = sw * 0.72 * frac
        ry = sh * 0.72 * frac
        val = int(255 * (1.0 - ((i + 1) / steps) ** 1.6))
        d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=val)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=(64 * SCALE) / ds))
    mask = mask.resize((w, h), Image.Resampling.BILINEAR)
    dark = Image.new("RGBA", (w, h), (6, 20, 26, 90))
    dark.putalpha(ImageChops.multiply(dark.getchannel("A"), mask))
    img.alpha_composite(dark)
    return img


def render_scene() -> Image.Image:
    rng = random.Random(SEED)

    # 1. Deep teal wall & pale warm cream tabletop
    canvas = build_background(rng)

    # 2. Grounded contact shadow beneath the primly sitting cat
    paint_over(
        canvas,
        lambda d: (
            d.ellipse((S(58), S(780), S(548), S(880)), fill=(122, 90, 58, 255)),
            d.ellipse((S(136), S(798), S(514), S(860)), fill=(96, 66, 40, 255)),
        ),
        alpha_scale=0.42,
        blur=14,
    )

    # 3. Prim curled tabby tail
    draw_cat_tail(canvas)

    # 4. Plump sitting body + seamless front legs (paws neatly together!)
    body_mask, right_paw_mask = draw_cat_body_and_legs(canvas)

    # 5. Giant innocent orange tabby head + hard upper-left side-eye!
    head_mask = draw_cat_head(canvas)

    # 6. Toppled cherry-red ceramic mug & silky coffee spill puddle
    draw_coffee_spill_and_mug(canvas)

    # 7. Unmistakable evidence: paw-print trail, drenched dripping paw, organic splashes
    draw_evidence(canvas, head_mask, body_mask, right_paw_mask, rng)

    # 8. Piping-hot curling steam wisps against deep teal wall
    draw_steam_wisps(canvas)

    # 9. Gentle true-radial vignette
    canvas = apply_smooth_vignette(canvas)

    return canvas.convert("RGB").resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.LANCZOS)


def main() -> None:
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "entry.png"

    img = render_scene()
    img.save(out_path, format="PNG", compress_level=6)


if __name__ == "__main__":
    main()
