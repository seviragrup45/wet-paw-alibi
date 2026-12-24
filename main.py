"""Wet Paw Alibi — pure Python standard-library 1024x1024 PNG generator.

Zero third-party dependencies (no Pillow). Implements a custom anti-aliased
scanline rasterizer on a flat RGB bytearray, cropped 1-byte alpha masks for
clean clipping, analytical soft gradients/glows/shadows, Catmull-Rom spline
curves, tapered vector ribbons, and a deterministic PNG encoder (zlib+struct).
"""

from __future__ import annotations

import math
import os
import random
import struct
import zlib
from pathlib import Path

W = 1024
H = 1024
W3 = W * 3
SEED = 20261224

# Palette (R, G, B)
WALL_DARK = (14, 52, 66)
WALL_MID = (24, 84, 98)
WALL_BOT = (18, 66, 78)

TABLE_TOP = (246, 234, 214)
TABLE_MID = (236, 218, 192)
TABLE_BOT = (218, 196, 166)

CAT_ORANGE_HI = (255, 174, 82)
CAT_ORANGE_LIGHT = (248, 148, 46)
CAT_ORANGE = (236, 120, 26)
CAT_ORANGE_SHADE = (202, 86, 16)
CAT_ORANGE_DEEP = (164, 62, 12)
CAT_STRIPE = (176, 64, 12)
CAT_STRIPE_SOFT = (178, 68, 14)
CAT_CREAM = (255, 247, 234)
CAT_CREAM_SHADE = (234, 214, 188)
CAT_OUTLINE = (68, 28, 14)
EAR_PINK = (242, 148, 134)
EAR_PINK_DEEP = (212, 102, 92)
BLUSH_RGB = (238, 104, 96)
NOSE_PINK = (232, 102, 98)
EYE_SCLERA = (255, 253, 248)
EYE_IRIS_OUTER = (44, 122, 70)
EYE_IRIS_INNER = (116, 200, 110)
EYE_PUPIL = (20, 16, 26)

MUG_RED_BRIGHT = (240, 62, 52)
MUG_RED = (208, 26, 26)
MUG_RED_SHADE = (144, 14, 18)
MUG_RED_DEEP = (94, 10, 14)
MUG_RIM_CREAM = (250, 240, 226)
MUG_RIM_SHADE = (208, 190, 170)
MUG_INSIDE_DARK = (40, 15, 8)
MUG_OUTLINE = (64, 12, 14)

COFFEE_DEEP = (30, 12, 5)
COFFEE_MID = (58, 25, 10)
COFFEE_EDGE = (130, 66, 26)
COFFEE_CREMA = (182, 112, 54)
COFFEE_SPEC = (255, 246, 232)

# Pre-built row cache for ultra-fast opaque horizontal span slice copies
_SOLID_ROW_CACHE: dict[tuple[int, int, int], bytes] = {}


def _solid_row(r: int, g: int, b: int) -> bytes:
    key = (r, g, b)
    row = _SOLID_ROW_CACHE.get(key)
    if row is None:
        row = bytes((r, g, b)) * W
        _SOLID_ROW_CACHE[key] = row
    return row


# ---------------------------------------------------------------------------
# Geometry & spline helpers
# ---------------------------------------------------------------------------

Point = tuple[float, float]
RGB = tuple[int, int, int]


def catmull_rom_closed(points: list[Point], samples: int = 12) -> list[Point]:
    n = len(points)
    if n < 3:
        return list(points)
    out: list[Point] = []
    for i in range(n):
        p0x, p0y = points[(i - 1) % n]
        p1x, p1y = points[i]
        p2x, p2y = points[(i + 1) % n]
        p3x, p3y = points[(i + 2) % n]
        ax = 2.0 * p1x
        bx = -p0x + p2x
        cx = 2.0 * p0x - 5.0 * p1x + 4.0 * p2x - p3x
        dx = -p0x + 3.0 * p1x - 3.0 * p2x + p3x
        ay = 2.0 * p1y
        by = -p0y + p2y
        cy = 2.0 * p0y - 5.0 * p1y + 4.0 * p2y - p3y
        dy = -p0y + 3.0 * p1y - 3.0 * p2y + p3y
        for s in range(samples):
            t = s / samples
            t2 = t * t
            t3 = t2 * t
            out.append((0.5 * (ax + bx * t + cx * t2 + dx * t3), 0.5 * (ay + by * t + cy * t2 + dy * t3)))
    return out


def catmull_rom_open(points: list[Point], samples: int = 10) -> list[Point]:
    n = len(points)
    if n < 3:
        return list(points)
    ext = [
        (2.0 * points[0][0] - points[1][0], 2.0 * points[0][1] - points[1][1]),
        *points,
        (2.0 * points[-1][0] - points[-2][0], 2.0 * points[-1][1] - points[-2][1]),
    ]
    out: list[Point] = []
    for i in range(1, n):
        p0x, p0y = ext[i - 1]
        p1x, p1y = ext[i]
        p2x, p2y = ext[i + 1]
        p3x, p3y = ext[i + 2]
        ax = 2.0 * p1x
        bx = -p0x + p2x
        cx = 2.0 * p0x - 5.0 * p1x + 4.0 * p2x - p3x
        dx = -p0x + 3.0 * p1x - 3.0 * p2x + p3x
        ay = 2.0 * p1y
        by = -p0y + p2y
        cy = 2.0 * p0y - 5.0 * p1y + 4.0 * p2y - p3y
        dy = -p0y + 3.0 * p1y - 3.0 * p2y + p3y
        for s in range(samples):
            t = s / samples
            t2 = t * t
            t3 = t2 * t
            out.append((0.5 * (ax + bx * t + cx * t2 + dx * t3), 0.5 * (ay + by * t + cy * t2 + dy * t3)))
    out.append(points[-1])
    return out


def ellipse_pts(cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0, n: int = 44) -> list[Point]:
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    step = math.tau / n
    out: list[Point] = []
    for i in range(n):
        t = i * step
        ex = rx * math.cos(t)
        ey = ry * math.sin(t)
        out.append((cx + ex * ca - ey * sa, cy + ex * sa + ey * ca))
    return out


def ribbon_polygon(
    pts: list[Point],
    w_start: float,
    w_end: float,
    w_mid: float | None = None,
    cap_steps: int = 5,
) -> list[Point]:
    n = len(pts)
    if n < 2:
        return list(pts)
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1] if cum[-1] > 1e-6 else 1.0

    left: list[Point] = []
    right: list[Point] = []
    normals: list[Point] = []
    radii: list[float] = []
    for i in range(n):
        px0, py0 = pts[i - 1 if i > 0 else 0]
        px1, py1 = pts[i + 1 if i < n - 1 else n - 1]
        dx, dy = px1 - px0, py1 - py0
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            nx, ny = 0.0, 1.0
        else:
            nx, ny = -dy / ln, dx / ln
        t = cum[i] / total
        if w_mid is None:
            w = w_start + (w_end - w_start) * t
        else:
            u = 1.0 - t
            w = u * u * w_start + 2.0 * u * t * w_mid + t * t * w_end
        r = 0.5 * w if w > 0.6 else 0.3
        normals.append((nx, ny))
        radii.append(r)
        x, y = pts[i]
        left.append((x + nx * r, y + ny * r))
        right.append((x - nx * r, y - ny * r))

    # Rounded end caps
    cap_end: list[Point] = []
    ex, ey = pts[-1]
    enx, eny = normals[-1]
    er = radii[-1]
    ba = math.atan2(eny, enx)
    for k in range(1, cap_steps + 1):
        a = ba - math.pi * k / (cap_steps + 1)
        cap_end.append((ex + math.cos(a) * er, ey + math.sin(a) * er))

    cap_start: list[Point] = []
    sx, sy = pts[0]
    snx, sny = normals[0]
    sr = radii[0]
    ba = math.atan2(-sny, -snx)
    for k in range(1, cap_steps + 1):
        a = ba - math.pi * k / (cap_steps + 1)
        cap_start.append((sx + math.cos(a) * sr, sy + math.sin(a) * sr))

    return [*left, *cap_end, *reversed(right), *cap_start]


def make_splat_pts(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    rng: random.Random,
    lobes: int = 8,
    wobble: float = 0.25,
) -> list[Point]:
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    ctrl: list[Point] = []
    for i in range(lobes):
        t = math.tau * i / lobes
        rm = 1.0 + rng.uniform(-wobble, wobble)
        if i % 3 == 0:
            rm += wobble * 0.6
        lx = rx * rm * math.cos(t)
        ly = ry * rm * math.sin(t)
        ctrl.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
    return catmull_rom_closed(ctrl, 8)


# ---------------------------------------------------------------------------
# Fast cropped 1-byte alpha Mask + anti-aliased scanline rasterizer
# ---------------------------------------------------------------------------

class Mask:
    """Cropped 8-bit coverage mask (0..255) for razor-sharp silhouette clipping."""

    __slots__ = ("x0", "y0", "w", "h", "data")

    def __init__(self, x0: int, y0: int, w: int, h: int, data: bytearray) -> None:
        self.x0 = x0
        self.y0 = y0
        self.w = w
        self.h = h
        self.data = data


def _build_edges(pts: list[Point]) -> list[tuple[float, float, float, float]]:
    """Return non-horizontal edges normalized with y0 < y1: (y0, y1, x0, inv_slope)."""
    edges: list[tuple[float, float, float, float]] = []
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if y0 == y1:
            continue
        if y0 > y1:
            x0, x1 = x1, x0
            y0, y1 = y1, y0
        edges.append((y0, y1, x0, (x1 - x0) / (y1 - y0)))
    return edges


def _poly_spans_aa(pts: list[Point], aa_rows: int = 2) -> tuple[int, int, int, int, dict[int, list[tuple[int, int, int]]]]:
    """Rasterize polygon into (x_min, y_min, x_max, y_max, {y: [(x0, x1, cov), ...]}).

    Uses vertical sub-row sampling (aa_rows) with analytical horizontal edge
    coverage so silhouettes, curves, eyes, and thin whiskers render silky smooth!
    """
    if len(pts) < 3:
        return 0, 0, 0, 0, {}
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x = max(0, int(math.floor(min(xs))))
    max_x = min(W, int(math.ceil(max(xs))) + 1)
    min_y = max(0, int(math.floor(min(ys))))
    max_y = min(H, int(math.ceil(max(ys))) + 1)
    if min_x >= max_x or min_y >= max_y:
        return 0, 0, 0, 0, {}

    edges = _build_edges(pts)
    # Sort by y0 for fast early breaks
    edges.sort(key=lambda e: e[0])
    sub_offsets = [(k + 0.5) / aa_rows for k in range(aa_rows)]
    weight = 255.0 / aa_rows
    rows: dict[int, list[tuple[int, int, int]]] = {}

    if aa_rows == 1:
        # Ultra-fast exact horizontal AA path
        for y in range(min_y, max_y):
            sy = y + 0.5
            xs_hit: list[float] = []
            for y0, y1, x0, inv in edges:
                if y0 > sy:
                    break
                if y1 > sy:
                    xs_hit.append(x0 + (sy - y0) * inv)
            if len(xs_hit) < 2:
                continue
            xs_hit.sort()
            row_spans: list[tuple[int, int, int]] = []
            for j in range(0, len(xs_hit) - 1, 2):
                lx = xs_hit[j]
                rx = xs_hit[j + 1]
                if rx <= 0.0 or lx >= W:
                    continue
                if lx < 0.0:
                    lx = 0.0
                if rx > W:
                    rx = float(W)
                ix0 = int(lx)
                ix1 = int(rx)
                if ix0 == ix1:
                    c = int((rx - lx) * 255.0 + 0.5)
                    if c > 0:
                        row_spans.append((ix0, ix0 + 1, c))
                else:
                    fl = int((ix0 + 1.0 - lx) * 255.0 + 0.5)
                    if fl > 0:
                        row_spans.append((ix0, ix0 + 1, fl))
                    if ix1 > ix0 + 1:
                        row_spans.append((ix0 + 1, ix1, 255))
                    fr = int((rx - ix1) * 255.0 + 0.5)
                    if fr > 0 and ix1 < W:
                        row_spans.append((ix1, ix1 + 1, fr))
            if row_spans:
                rows[y] = row_spans
        return min_x, min_y, max_x, max_y, rows

    # Multi-subrow path: merge edge coverage cleanly in a tiny per-row dict/list
    for y in range(min_y, max_y):
        sub_hits: list[tuple[float, float]] = []
        row_min = W
        row_max = 0
        for off in sub_offsets:
            sy = y + off
            xs_hit = []
            for y0, y1, x0, inv in edges:
                if y0 > sy:
                    break
                if y1 > sy:
                    xs_hit.append(x0 + (sy - y0) * inv)
            if len(xs_hit) < 2:
                continue
            xs_hit.sort()
            for j in range(0, len(xs_hit) - 1, 2):
                lx = xs_hit[j]
                rx = xs_hit[j + 1]
                if rx <= 0.0 or lx >= W:
                    continue
                if lx < 0.0:
                    lx = 0.0
                if rx > W:
                    rx = float(W)
                sub_hits.append((lx, rx))
                il = int(lx)
                ir = int(rx) + 1
                if il < row_min:
                    row_min = il
                if ir > row_max:
                    row_max = ir

        if not sub_hits or row_min >= row_max:
            continue
        if row_max > W:
            row_max = W

        # Fast path when all subrows fully cover an interior run: accumulate via small diff/array
        span_w = row_max - row_min
        cov = [0.0] * span_w
        for lx, rx in sub_hits:
            ix0 = int(lx)
            ix1 = int(rx)
            if ix0 == ix1:
                idx = ix0 - row_min
                if 0 <= idx < span_w:
                    cov[idx] += (rx - lx) * weight
            else:
                idx0 = ix0 - row_min
                if 0 <= idx0 < span_w:
                    cov[idx0] += (ix0 + 1.0 - lx) * weight
                s_lo = max(0, idx0 + 1)
                s_hi = min(span_w, ix1 - row_min)
                for k in range(s_lo, s_hi):
                    cov[k] += weight
                idx1 = ix1 - row_min
                if 0 <= idx1 < span_w:
                    cov[idx1] += (rx - ix1) * weight

        # Run-length encode contiguous equal coverages for blazing fast slice fills
        row_spans = []
        i = 0
        while i < span_w:
            c = int(cov[i] + 0.5)
            if c <= 0:
                i += 1
                continue
            if c > 255:
                c = 255
            j = i + 1
            if c == 255:
                while j < span_w and cov[j] >= 254.5:
                    j += 1
            row_spans.append((row_min + i, row_min + j, c))
            i = j
        if row_spans:
            rows[y] = row_spans

    return min_x, min_y, max_x, max_y, rows


def make_mask(pts: list[Point], aa_rows: int = 2) -> Mask:
    x0, y0, x1, y1, rows = _poly_spans_aa(pts, aa_rows=aa_rows)
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    data = bytearray(w * h)
    for y, spans in rows.items():
        base = (y - y0) * w - x0
        for sx0, sx1, cov in spans:
            if cov == 255:
                data[base + sx0 : base + sx1] = b"\xff" * (sx1 - sx0)
            else:
                data[base + sx0 : base + sx1] = bytes((cov,)) * (sx1 - sx0)
    return Mask(x0, y0, w, h, data)


def _blend_span(
    buf: bytearray,
    y: int,
    x0: int,
    x1: int,
    r: int,
    g: int,
    b: int,
    alpha: int,
    mask: Mask | None = None,
) -> None:
    if alpha <= 0 or x0 >= x1:
        return
    if mask is None:
        off = y * W3
        if alpha >= 255:
            buf[off + x0 * 3 : off + x1 * 3] = _solid_row(r, g, b)[: (x1 - x0) * 3]
            return
        a = alpha
        inv = 255 - a
        ra, ga, ba = r * a, g * a, b * a
        p = off + x0 * 3
        end = off + x1 * 3
        while p < end:
            buf[p] = (ra + buf[p] * inv) >> 8
            buf[p + 1] = (ga + buf[p + 1] * inv) >> 8
            buf[p + 2] = (ba + buf[p + 2] * inv) >> 8
            p += 3
    else:
        my = y - mask.y0
        if my < 0 or my >= mask.h:
            return
        mx0 = mask.x0
        mx1 = mx0 + mask.w
        if x0 < mx0:
            x0 = mx0
        if x1 > mx1:
            x1 = mx1
        if x0 >= x1:
            return
        mdata = mask.data
        mbase = my * mask.w - mx0
        off = y * W3
        p = off + x0 * 3
        for x in range(x0, x1):
            mv = mdata[mbase + x]
            if mv:
                a = (alpha * mv) // 255
                if a >= 255:
                    buf[p] = r
                    buf[p + 1] = g
                    buf[p + 2] = b
                elif a > 0:
                    inv = 255 - a
                    buf[p] = (r * a + buf[p] * inv) >> 8
                    buf[p + 1] = (g * a + buf[p + 1] * inv) >> 8
                    buf[p + 2] = (b * a + buf[p + 2] * inv) >> 8
            p += 3


def fill_poly(
    buf: bytearray,
    pts: list[Point],
    rgb: RGB,
    alpha: int = 255,
    mask: Mask | None = None,
    aa_rows: int = 2,
) -> None:
    if alpha <= 0:
        return
    _, _, _, _, rows = _poly_spans_aa(pts, aa_rows=aa_rows)
    r, g, b = rgb
    for y, spans in rows.items():
        if mask is not None and (y < mask.y0 or y >= mask.y0 + mask.h):
            continue
        for x0, x1, cov in spans:
            a = cov if alpha >= 255 else (alpha * cov) // 255
            if a > 0:
                _blend_span(buf, y, x0, x1, r, g, b, a, mask)


def fill_ellipse(
    buf: bytearray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rgb: RGB,
    alpha: int = 255,
    mask: Mask | None = None,
) -> None:
    """Fast analytical anti-aliased axis-aligned ellipse fill."""
    if rx <= 0 or ry <= 0 or alpha <= 0:
        return
    y0 = max(0, int(math.floor(cy - ry - 1.0)))
    y1 = min(H, int(math.ceil(cy + ry + 1.0)))
    if mask is not None:
        y0 = max(y0, mask.y0)
        y1 = min(y1, mask.y0 + mask.h)
    r, g, b = rgb
    rx2 = rx * rx
    inv_ry2 = 1.0 / (ry * ry)
    for y in range(y0, y1):
        # 2-subrow coverage at borders, instant single span inside
        dy_c = (y + 0.5) - cy
        d2 = dy_c * dy_c * inv_ry2
        if d2 >= 1.02:
            # Check inner edge of row
            d_near = min(abs(y - cy), abs(y + 1.0 - cy))
            if d_near * d_near * inv_ry2 >= 1.0:
                continue
        # Sample 2 subrows for silky top/bottom curvature
        span_lo = W
        span_hi = 0
        hits = []
        for off in (0.25, 0.75):
            dy = (y + off) - cy
            val = 1.0 - dy * dy * inv_ry2
            if val > 0.0:
                dx = math.sqrt(val * rx2)
                lx = max(0.0, cx - dx)
                rx_e = min(float(W), cx + dx)
                if rx_e > lx:
                    hits.append((lx, rx_e))
                    if int(lx) < span_lo:
                        span_lo = int(lx)
                    if int(rx_e) + 1 > span_hi:
                        span_hi = int(rx_e) + 1
        if not hits:
            continue
        if len(hits) == 2:
            l0, r0 = hits[0]
            l1, r1 = hits[1]
            # Fast opaque middle
            mid_l = int(math.ceil(max(l0, l1)))
            mid_r = int(math.floor(min(r0, r1)))
            if mid_r > mid_l:
                _blend_span(buf, y, mid_l, mid_r, r, g, b, alpha, mask)
                # Left & right feathered edges
                outer_l = int(math.floor(min(l0, l1)))
                for x in range(outer_l, mid_l):
                    cov = 0.0
                    for lx, rx_e in hits:
                        lo = max(x, lx)
                        hi = min(x + 1.0, rx_e)
                        if hi > lo:
                            cov += hi - lo
                    a = int(alpha * cov * 0.5 + 0.5)
                    if a > 0:
                        _blend_span(buf, y, x, x + 1, r, g, b, a, mask)
                outer_r = min(W, int(math.ceil(max(r0, r1))))
                for x in range(mid_r, outer_r):
                    cov = 0.0
                    for lx, rx_e in hits:
                        lo = max(x, lx)
                        hi = min(x + 1.0, rx_e)
                        if hi > lo:
                            cov += hi - lo
                    a = int(alpha * cov * 0.5 + 0.5)
                    if a > 0:
                        _blend_span(buf, y, x, x + 1, r, g, b, a, mask)
                continue
        # Thin top/bottom cap fallback
        for x in range(span_lo, min(W, span_hi)):
            cov = 0.0
            for lx, rx_e in hits:
                lo = max(x, lx)
                hi = min(x + 1.0, rx_e)
                if hi > lo:
                    cov += hi - lo
            a = int(alpha * cov * 0.5 + 0.5)
            if a > 0:
                _blend_span(buf, y, x, x + 1, r, g, b, a, mask)


def fill_soft_ellipse(
    buf: bytearray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rgb: RGB,
    peak_alpha: int,
    power: float = 1.9,
    mask: Mask | None = None,
) -> None:
    """Analytical ultra-smooth radial glow/shadow/blush (replaces GaussianBlur!)."""
    if rx <= 0 or ry <= 0 or peak_alpha <= 0:
        return
    y0 = max(0, int(math.floor(cy - ry)))
    y1 = min(H, int(math.ceil(cy + ry)) + 1)
    x0_b = max(0, int(math.floor(cx - rx)))
    x1_b = min(W, int(math.ceil(cx + rx)) + 1)
    if mask is not None:
        y0 = max(y0, mask.y0)
        y1 = min(y1, mask.y0 + mask.h)
        x0_b = max(x0_b, mask.x0)
        x1_b = min(x1_b, mask.x0 + mask.w)
    if x0_b >= x1_b or y0 >= y1:
        return

    r, g, b = rgb
    inv_rx = 1.0 / rx
    inv_ry = 1.0 / ry
    # Precompute 256-entry falloff lookup table indexed by d^2 * 255
    lut = [int(peak_alpha * ((1.0 - i / 255.0) ** power) + 0.5) for i in range(256)]
    mdata = mask.data if mask is not None else None
    mx0 = mask.x0 if mask is not None else 0
    mw = mask.w if mask is not None else 0
    my0 = mask.y0 if mask is not None else 0

    for y in range(y0, y1):
        ny = (y + 0.5 - cy) * inv_ry
        ny2 = ny * ny
        if ny2 >= 1.0:
            continue
        rem = math.sqrt(1.0 - ny2) * rx
        xl = max(x0_b, int(math.floor(cx - rem)))
        xr = min(x1_b, int(math.ceil(cx + rem)))
        if xl >= xr:
            continue
        off = y * W3
        p = off + xl * 3
        if mdata is None:
            for x in range(xl, xr):
                nx = (x + 0.5 - cx) * inv_rx
                d2 = nx * nx + ny2
                if d2 < 1.0:
                    a = lut[int(d2 * 255.0)]
                    if a > 0:
                        inv = 255 - a
                        buf[p] = (r * a + buf[p] * inv) >> 8
                        buf[p + 1] = (g * a + buf[p + 1] * inv) >> 8
                        buf[p + 2] = (b * a + buf[p + 2] * inv) >> 8
                p += 3
        else:
            mbase = (y - my0) * mw - mx0
            for x in range(xl, xr):
                mv = mdata[mbase + x]
                if mv:
                    nx = (x + 0.5 - cx) * inv_rx
                    d2 = nx * nx + ny2
                    if d2 < 1.0:
                        a = (lut[int(d2 * 255.0)] * mv) // 255
                        if a > 0:
                            inv = 255 - a
                            buf[p] = (r * a + buf[p] * inv) >> 8
                            buf[p + 1] = (g * a + buf[p + 1] * inv) >> 8
                            buf[p + 2] = (b * a + buf[p + 2] * inv) >> 8
                p += 3


def draw_ribbon(
    buf: bytearray,
    pts: list[Point],
    w_start: float,
    w_end: float,
    rgb: RGB,
    alpha: int = 255,
    w_mid: float | None = None,
    mask: Mask | None = None,
    aa_rows: int = 2,
) -> None:
    if len(pts) < 2 or alpha <= 0:
        return
    poly = ribbon_polygon(pts, w_start, w_end, w_mid)
    fill_poly(buf, poly, rgb, alpha=alpha, mask=mask, aa_rows=aa_rows)


def draw_closed_outline(
    buf: bytearray,
    pts: list[Point],
    width: float,
    rgb: RGB,
    alpha: int = 255,
) -> None:
    """Silky closed outline built as a closed ribbon with seamless wrap overlap."""
    if len(pts) < 3 or alpha <= 0:
        return
    # Overlap first 6 points so seam merges seamlessly with zero notch!
    wrapped = [*pts, *pts[:6]]
    draw_ribbon(buf, wrapped, width, width, rgb, alpha=alpha, aa_rows=2)


# ---------------------------------------------------------------------------
# Scene layers
# ---------------------------------------------------------------------------

def lerp_rgb(c0: RGB, c1: RGB, t: float) -> RGB:
    return (
        int(c0[0] + (c1[0] - c0[0]) * t),
        int(c0[1] + (c1[1] - c0[1]) * t),
        int(c0[2] + (c1[2] - c0[2]) * t),
    )


def draw_background(buf: bytearray, rng: random.Random) -> None:
    horizon = 594

    # Deep slate-teal wall gradient
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        if t < 0.48:
            c = lerp_rgb(WALL_DARK, WALL_MID, t / 0.48)
        else:
            c = lerp_rgb(WALL_MID, WALL_BOT, (t - 0.48) / 0.52)
        buf[y * W3 : (y + 1) * W3] = _solid_row(*c)

    # Subtle vertical wainscoting stripes
    for x in range(0, W, 96):
        x1 = min(W, x + 44)
        for y in range(horizon):
            _blend_span(buf, y, x, x1, 16, 62, 74, 52)

    # Soft aqua-teal spotlight glow behind the orange cat (pops silhouette!)
    fill_soft_ellipse(buf, 380, 330, 440, 370, (76, 168, 178), 118, power=1.75)
    fill_soft_ellipse(buf, 780, 470, 210, 230, (54, 128, 136), 54, power=1.8)

    # Soft diagonal sunlit window shaft from upper-left (motivates cat's gaze!)
    for y in range(horizon):
        t = y / horizon
        left_e = -70.0 + 185.0 * t
        right_e = 310.0 + 305.0 * t
        cx = 0.5 * (left_e + right_e)
        hw = 0.5 * (right_e - left_e)
        x0 = max(0, int(left_e))
        x1 = min(W, int(right_e))
        off = y * W3
        p = off + x0 * 3
        for x in range(x0, x1):
            d = abs(x - cx) / hw
            if d < 1.0:
                s = (1.0 - d * d)
                a = int(32 * s * s)
                if a > 0:
                    inv = 255 - a
                    buf[p] = (224 * a + buf[p] * inv) >> 8
                    buf[p + 1] = (248 * a + buf[p + 1] * inv) >> 8
                    buf[p + 2] = (238 * a + buf[p + 2] * inv) >> 8
            p += 3

    # Baseboard / wall trim molding
    for y in range(horizon - 24, horizon):
        _blend_span(buf, y, 0, W, 16, 56, 68, 255)
    for y in range(horizon - 25, horizon - 22):
        _blend_span(buf, y, 0, W, 64, 136, 148, 130)
    for y in range(horizon - 8, horizon):
        a = int(140 * ((y - (horizon - 8)) / 8.0))
        _blend_span(buf, y, 0, W, 10, 34, 42, a)

    # Pale warm cream tabletop (huge contrast for dark coffee, paw-prints & red mug!)
    th = H - horizon
    for y in range(horizon, H):
        t = (y - horizon) / max(1, th - 1)
        if t < 0.45:
            c = lerp_rgb(TABLE_TOP, TABLE_MID, t / 0.45)
        else:
            c = lerp_rgb(TABLE_MID, TABLE_BOT, (t - 0.45) / 0.55)
        buf[y * W3 : (y + 1) * W3] = _solid_row(*c)

    # Subtle horizontal wood grain waves
    for gy in range(614, 1018, 24):
        phase = rng.uniform(0.0, math.tau)
        amp = rng.uniform(1.0, 2.6)
        pts = [(x, gy + math.sin(x * 0.0075 + phase) * amp) for x in range(-20, 1060, 110)]
        draw_ribbon(buf, catmull_rom_open(pts, 8), 2.0, 2.0, (182, 152, 118), alpha=42, aa_rows=1)

    # Perspective plank seams
    for px0, px1 in ((60, -50), (355, 295), (735, 815)):
        draw_ribbon(buf, [(px0, horizon), (px1, H)], 2.2, 2.6, (170, 142, 108), alpha=52, aa_rows=1)

    # Soft diffused sunlight sheen washing gently across left cream tabletop
    fill_soft_ellipse(buf, 220, 820, 420, 280, (255, 250, 238), 86, power=1.75)

    # Crisp table horizon highlight
    for y in range(horizon, horizon + 3):
        _blend_span(buf, y, 0, W, 255, 248, 234, 210)
    for y in range(horizon + 3, horizon + 5):
        _blend_span(buf, y, 0, W, 176, 144, 108, 105)


def draw_cat_tail(buf: bytearray) -> None:
    tail_pts = catmull_rom_closed(
        [
            (182, 660), (116, 646), (62, 682), (46, 750), (74, 812), (146, 838),
            (242, 834), (284, 810), (278, 772), (236, 760), (168, 766), (126, 742),
            (132, 706), (172, 692),
        ],
        samples=10,
    )
    tmask = make_mask(tail_pts)
    fill_poly(buf, tail_pts, CAT_ORANGE, 255)
    fill_soft_ellipse(buf, 160, 804, 145, 68, CAT_ORANGE_SHADE, 185, power=1.5, mask=tmask)
    draw_ribbon(
        buf,
        catmull_rom_open([(162, 654), (96, 672), (66, 728), (94, 788), (176, 808)], 10),
        22, 16, (255, 180, 90), alpha=125, mask=tmask,
    )
    for spts in [
        [(108, 642), (118, 676), (104, 706)],
        [(48, 706), (92, 722), (124, 714)],
        [(44, 764), (92, 762), (126, 746)],
        [(90, 822), (128, 790), (154, 760)],
        [(162, 844), (184, 798), (190, 756)],
    ]:
        draw_ribbon(buf, catmull_rom_open(spts, 8), 21, 11, CAT_STRIPE, alpha=215, mask=tmask)
    fill_ellipse(buf, 265, 793, 29, 35, CAT_CREAM, 255, mask=tmask)
    draw_closed_outline(buf, tail_pts, 5.5, CAT_OUTLINE)


def draw_cat_body_and_legs(buf: bytearray) -> tuple[Mask, Mask]:
    body_pts = catmull_rom_closed(
        [
            (238, 442), (168, 530), (122, 644), (128, 756), (192, 824), (316, 832),
            (464, 828), (542, 780), (560, 676), (538, 550), (494, 442), (376, 418),
        ],
        samples=10,
    )
    body_mask = make_mask(body_pts)
    fill_poly(buf, body_pts, CAT_ORANGE, 255)

    # Rich directional marmalade volume shading
    fill_soft_ellipse(buf, 190, 690, 150, 185, CAT_ORANGE_SHADE, 175, power=1.55, mask=body_mask)
    fill_soft_ellipse(buf, 186, 715, 92, 125, CAT_ORANGE_DEEP, 110, power=1.65, mask=body_mask)
    # Warm sunlit rim lights
    draw_ribbon(buf, catmull_rom_open([(188, 514), (144, 618), (138, 718), (170, 782)], 10), 18, 12, (255, 206, 134), alpha=120, mask=body_mask)
    draw_ribbon(buf, catmull_rom_open([(498, 474), (534, 578), (548, 678), (532, 756)], 10), 22, 13, (255, 194, 112), alpha=145, mask=body_mask)

    # Side tabby stripes
    for spts in [
        [(138, 572), (206, 554), (258, 566)],
        [(118, 636), (194, 620), (252, 636)],
        [(122, 704), (194, 688), (242, 704)],
        [(542, 562), (492, 550), (460, 564)],
        [(558, 628), (506, 616), (474, 632)],
        [(556, 696), (512, 686), (486, 700)],
    ]:
        draw_ribbon(buf, catmull_rom_open(spts, 8), 22, 10, CAT_STRIPE, alpha=215, mask=body_mask)

    # Lush bright white chest bib (high contrast for dark coffee splashes!)
    bib_pts = catmull_rom_closed(
        [
            (286, 444), (254, 512), (244, 586), (258, 668), (286, 722),
            (336, 742), (388, 748), (440, 738), (484, 706), (504, 632),
            (504, 536), (474, 448), (384, 424),
        ],
        samples=10,
    )
    fill_soft_ellipse(buf, 376, 600, 142, 165, (138, 54, 14), 72, power=1.9, mask=body_mask)
    fill_poly(buf, bib_pts, CAT_CREAM, 255, mask=body_mask)
    # Soft contour shade along left edge of chest bib + chin cast shadow
    bib_mask = make_mask(bib_pts)
    fill_soft_ellipse(buf, 256, 605, 62, 145, CAT_CREAM_SHADE, 145, power=1.6, mask=bib_mask)
    fill_soft_ellipse(buf, 379, 448, 165, 62, (138, 66, 32), 78, power=1.8, mask=body_mask)

    draw_closed_outline(buf, body_pts, 6.0, CAT_OUTLINE)

    # --- PRIM FRONT LEGS NEATLY TOGETHER ---
    left_leg_pts = catmull_rom_closed(
        [
            (292, 650), (280, 718), (276, 774), (272, 814), (292, 836),
            (334, 840), (374, 832), (386, 804), (382, 748), (380, 686),
            (376, 650), (334, 646),
        ],
        samples=10,
    )
    right_leg_pts = catmull_rom_closed(
        [
            (398, 648), (394, 702), (396, 750), (392, 806), (408, 836),
            (454, 840), (496, 832), (508, 802), (498, 750), (486, 694),
            (476, 648), (436, 644),
        ],
        samples=10,
    )

    # Soft dividing crease shadow between front legs
    fill_soft_ellipse(buf, 389, 748, 22, 98, (120, 74, 42), 92, power=1.8)

    for is_right, leg_pts in ((False, left_leg_pts), (True, right_leg_pts)):
        lmask = make_mask(leg_pts)
        fill_poly(buf, leg_pts, CAT_CREAM, 255)
        if not is_right:
            # Soft orange cuff fading smoothly into chest bib
            fill_soft_ellipse(buf, 294, 684, 52, 42, CAT_ORANGE, 225, power=1.45, mask=lmask)
            fill_soft_ellipse(buf, 276, 755, 36, 95, CAT_CREAM_SHADE, 130, power=1.55, mask=lmask)
            draw_ribbon(buf, catmull_rom_open([(276, 672), (312, 676), (338, 670)], 6), 14, 6, CAT_STRIPE_SOFT, alpha=165, mask=lmask)
            draw_ribbon(buf, catmull_rom_open([(274, 706), (310, 710), (334, 704)], 6), 12, 5, CAT_STRIPE_SOFT, alpha=155, mask=lmask)
            fill_soft_ellipse(buf, 340, 644, 58, 28, CAT_CREAM, 245, power=1.4, mask=lmask)
        else:
            fill_soft_ellipse(buf, 476, 680, 50, 38, CAT_ORANGE, 225, power=1.45, mask=lmask)
            fill_soft_ellipse(buf, 400, 750, 26, 95, CAT_CREAM_SHADE, 120, power=1.55, mask=lmask)
            draw_ribbon(buf, catmull_rom_open([(492, 670), (460, 674), (436, 668)], 6), 14, 6, CAT_STRIPE_SOFT, alpha=165, mask=lmask)
            draw_ribbon(buf, catmull_rom_open([(496, 702), (462, 706), (438, 700)], 6), 12, 5, CAT_STRIPE_SOFT, alpha=155, mask=lmask)
            fill_soft_ellipse(buf, 434, 642, 52, 28, CAT_CREAM, 245, power=1.4, mask=lmask)

        # Open-top crisp leg outline (leaves plush chest transition seamless!)
        n_pts = len(leg_pts)
        arc_pts = leg_pts[int(n_pts * 0.05) : int(n_pts * 0.87)]
        draw_ribbon(buf, arc_pts, 5.5, 5.5, CAT_OUTLINE)

        if not is_right:
            for tx in (306, 334, 358):
                draw_ribbon(buf, catmull_rom_open([(tx, 804), (tx - 2, 822), (tx + 3, 836)], 5), 4.2, 3.4, CAT_OUTLINE)

    right_paw_mask = make_mask(right_leg_pts)
    return body_mask, right_paw_mask


def draw_cat_head(buf: bytearray) -> Mask:
    # Back ears
    left_ear = catmull_rom_closed([(184, 224), (164, 92), (194, 54), (242, 70), (314, 140)], 10)
    right_ear = catmull_rom_closed([(432, 138), (498, 62), (546, 48), (578, 86), (566, 218)], 10)

    for is_right, ear_pts in ((False, left_ear), (True, right_ear)):
        emask = make_mask(ear_pts)
        fill_poly(buf, ear_pts, CAT_ORANGE, 255)
        if is_right:
            fill_soft_ellipse(buf, 558, 128, 46, 98, CAT_ORANGE_LIGHT, 200, power=1.4, mask=emask)
            inner = catmull_rom_closed([(458, 142), (506, 82), (538, 76), (554, 112), (542, 196)], 8)
            inner2 = catmull_rom_closed([(486, 146), (514, 96), (536, 100), (538, 176)], 6)
            tuft = catmull_rom_closed([(472, 142), (512, 126), (504, 152), (528, 146), (518, 174), (468, 178)], 5)
        else:
            fill_soft_ellipse(buf, 180, 142, 42, 92, CAT_ORANGE_SHADE, 180, power=1.4, mask=emask)
            inner = catmull_rom_closed([(206, 196), (190, 110), (204, 78), (236, 86), (288, 144)], 8)
            inner2 = catmull_rom_closed([(216, 178), (212, 104), (236, 102), (266, 148)], 6)
            tuft = catmull_rom_closed([(258, 146), (226, 132), (234, 156), (212, 154), (224, 180), (270, 182)], 5)
        fill_poly(buf, inner, EAR_PINK, 255, mask=emask)
        fill_poly(buf, inner2, EAR_PINK_DEEP, 185, mask=emask)
        fill_poly(buf, tuft, CAT_CREAM, 255, mask=emask)
        draw_closed_outline(buf, ear_pts, 6.0, CAT_OUTLINE)

    # Plump fluffy head silhouette
    head_pts = catmull_rom_closed(
        [
            (374, 116), (268, 134), (194, 192), (158, 268), (136, 314), (154, 344),
            (146, 376), (196, 424), (284, 466), (378, 474), (476, 462), (558, 418),
            (608, 372), (594, 338), (618, 304), (592, 256), (552, 182), (476, 128),
        ],
        samples=10,
    )
    head_mask = make_mask(head_pts)
    fill_poly(buf, head_pts, CAT_ORANGE, 255)

    # Rich luminous marmalade volume shading
    fill_soft_ellipse(buf, 206, 350, 135, 160, CAT_ORANGE_SHADE, 135, power=1.55, mask=head_mask)
    fill_soft_ellipse(buf, 420, 206, 185, 120, CAT_ORANGE_HI, 115, power=1.65, mask=head_mask)
    draw_ribbon(
        buf,
        catmull_rom_open([(444, 130), (526, 168), (582, 244), (602, 300)], 8),
        18, 10, (255, 212, 132), alpha=155, mask=head_mask,
    )

    # Forehead "M" tabby markings
    for mpts in [
        [(374, 122), (375, 174), (374, 206)],
        [(334, 126), (344, 174), (348, 202)],
        [(416, 124), (406, 172), (400, 198)],
        [(290, 144), (312, 180), (324, 204)],
        [(458, 140), (434, 178), (422, 202)],
    ]:
        draw_ribbon(buf, catmull_rom_open(mpts, 8), 20, 9, CAT_STRIPE, alpha=215, mask=head_mask)

    # Cheek tabby markings
    for cpts in [
        [(162, 266), (204, 274), (228, 286)],
        [(150, 314), (194, 316), (222, 322)],
        [(586, 260), (546, 270), (522, 282)],
        [(596, 306), (552, 310), (524, 318)],
    ]:
        draw_ribbon(buf, catmull_rom_open(cpts, 8), 16, 7, CAT_STRIPE, alpha=215, mask=head_mask)

    # Cream muzzle & chin pad
    muzzle_pts = catmull_rom_closed(
        [
            (374, 324), (322, 344), (254, 384), (266, 434), (324, 466),
            (380, 472), (442, 464), (494, 428), (500, 380), (428, 342),
        ],
        samples=10,
    )
    fill_poly(buf, muzzle_pts, CAT_CREAM, 255, mask=head_mask)
    muzzle_mask = make_mask(muzzle_pts)
    fill_soft_ellipse(buf, 378, 462, 74, 26, CAT_CREAM_SHADE, 165, power=1.6, mask=muzzle_mask)

    # Rosy innocent blush ovals under both eyes
    fill_soft_ellipse(buf, 232, 374, 54, 32, BLUSH_RGB, 145, power=1.75, mask=head_mask)
    fill_soft_ellipse(buf, 518, 368, 54, 32, BLUSH_RGB, 145, power=1.75, mask=head_mask)

    draw_closed_outline(buf, head_pts, 6.2, CAT_OUTLINE)

    # --- HUGE ROUND GLOSSY GREEN EYES GLANCING HARD UPPER-LEFT ---
    for cx, cy, rx, ry, gdx, gdy in ((292, 294, 66, 70, -21, -13), (458, 288, 66, 70, -21, -13)):
        fill_soft_ellipse(buf, cx, cy, rx + 10, ry + 10, (136, 52, 16), 88, power=2.0)

        epoly = ellipse_pts(cx, cy, rx, ry, n=52)
        emask = make_mask(epoly)
        fill_poly(buf, epoly, EYE_SCLERA, 255)
        # Cool subtle upper-lid shadow inside sclera
        fill_soft_ellipse(buf, cx, cy - ry + 4, rx + 6, 30, (186, 198, 206), 125, power=1.7, mask=emask)

        ix, iy = cx + gdx, cy + gdy
        fill_ellipse(buf, ix, iy, 45, 45, EYE_IRIS_OUTER, 255, mask=emask)
        fill_ellipse(buf, ix, iy + 3, 40, 39, EYE_IRIS_INNER, 255, mask=emask)
        fill_soft_ellipse(buf, ix, iy - 24, 44, 24, (28, 76, 42), 115, power=1.6, mask=emask)
        fill_ellipse(buf, ix, iy, 31, 31, EYE_PUPIL, 255, mask=emask)
        # Sparkling Puss-in-Boots catchlights
        fill_ellipse(buf, ix - 10, iy - 12, 11, 11, (255, 255, 255), 255, mask=emask)
        fill_ellipse(buf, ix + 15, iy + 16, 6, 6, (255, 255, 255), 240, mask=emask)
        fill_ellipse(buf, ix - 20.5, iy + 9.5, 3.5, 3.5, (255, 255, 255), 205, mask=emask)

        draw_closed_outline(buf, epoly, 4.8, CAT_OUTLINE)
        # Exact-contour tapered upper eyelid sweep
        lid_pts = [
            (cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)) - 1.2)
            for a in range(-162, -16, 4)
        ]
        draw_ribbon(buf, lid_pts, 4.5, 5.5, (50, 20, 10), alpha=255, w_mid=11.0)

    # Raised pleading innocent eyebrows ("Who, me??")
    draw_ribbon(buf, catmull_rom_open([(218, 208), (254, 180), (308, 170), (344, 182)], 8), 6.5, 10.5, CAT_OUTLINE, w_mid=11.0)
    draw_ribbon(buf, catmull_rom_open([(526, 200), (490, 174), (436, 166), (402, 178)], 8), 6.5, 10.5, CAT_OUTLINE, w_mid=11.0)

    # Coral-pink nose + polite tiny "ω" mouth
    nose_pts = catmull_rom_closed([(352, 356), (376, 352), (400, 356), (384, 380), (376, 384), (368, 380)], 8)
    fill_poly(buf, nose_pts, NOSE_PINK, 255)
    fill_ellipse(buf, 371.5, 361, 8.5, 5.0, (255, 206, 202), 185)
    draw_closed_outline(buf, nose_pts, 3.8, CAT_OUTLINE)

    draw_ribbon(buf, catmull_rom_open([(376, 384), (374, 405), (355, 419), (336, 411)], 8), 4.8, 4.8, CAT_OUTLINE)
    draw_ribbon(buf, catmull_rom_open([(376, 384), (378, 405), (397, 417), (416, 407)], 8), 4.8, 4.8, CAT_OUTLINE)

    # Whisker follicle dots
    for dx, dy in ((310, 388), (326, 396), (306, 408), (442, 384), (426, 392), (446, 404)):
        fill_ellipse(buf, dx, dy, 3.2, 3.2, (166, 110, 76), 165)

    # Crisp curving cream whiskers
    for wpts in (
        [(296, 386), (206, 366), (112, 364)],
        [(292, 400), (196, 400), (104, 418)],
        [(298, 414), (210, 428), (134, 464)],
        [(456, 382), (552, 360), (640, 356)],
        [(460, 396), (556, 392), (646, 406)],
        [(452, 410), (540, 426), (610, 458)],
    ):
        curve = catmull_rom_open(wpts, 10)
        draw_ribbon(buf, curve, 5.6, 2.8, (88, 44, 24), alpha=145)
        draw_ribbon(buf, curve, 3.4, 1.6, (255, 250, 240), alpha=250)

    return head_mask


def draw_coffee_spill_and_mug(buf: bytearray) -> None:
    # Organic glossy espresso puddle
    puddle_pts = catmull_rom_closed(
        [
            (674, 658), (626, 680), (588, 728), (604, 774), (658, 804), (726, 838),
            (812, 858), (906, 846), (976, 802), (998, 738), (964, 678), (902, 646),
            (818, 636), (730, 644),
        ],
        samples=10,
    )
    pmask = make_mask(puddle_pts)

    # Subtle outer wet amber bleed
    outer_pts = [(795 + (x - 795) * 1.025, 746 + (y - 746) * 1.03) for x, y in puddle_pts]
    fill_poly(buf, outer_pts, (138, 72, 32), alpha=110)

    fill_poly(buf, puddle_pts, COFFEE_EDGE, 255)
    inset_pts = [(795 + (x - 795) * 0.94, 742 + (y - 742) * 0.91) for x, y in puddle_pts]
    fill_poly(buf, inset_pts, COFFEE_MID, 255, mask=pmask)
    deep_pts = [(760 + (x - 760) * 0.72, 728 + (y - 728) * 0.68) for x, y in puddle_pts]
    fill_poly(buf, deep_pts, COFFEE_DEEP, 255, mask=pmask)

    # Silky crema swirls
    draw_ribbon(buf, catmull_rom_open([(658, 712), (682, 764), (760, 796), (854, 784)], 10), 10, 2, (190, 118, 56), alpha=130, w_mid=14, mask=pmask)
    draw_ribbon(buf, catmull_rom_open([(740, 822), (836, 840), (924, 816)], 10), 7, 2, (182, 110, 50), alpha=115, w_mid=11, mask=pmask)

    # Warm cherry-red ceramic bounce shimmer reflected inside dark coffee!
    fill_soft_ellipse(buf, 808, 702, 120, 50, (214, 54, 40), 102, power=1.7, mask=pmask)

    # Crisp window specular highlights on liquid surface
    fill_poly(buf, catmull_rom_closed([(632, 742), (656, 732), (684, 750), (652, 766)], 8), COFFEE_SPEC, alpha=205, mask=pmask)
    fill_poly(buf, catmull_rom_closed([(892, 792), (948, 764), (964, 778), (906, 810)], 8), COFFEE_SPEC, alpha=200, mask=pmask)
    fill_ellipse(buf, 775, 818, 13, 6, COFFEE_SPEC, alpha=195, mask=pmask)

    # Scattered small fresh coffee splash dots around puddle
    for dx, dy, rx, ry in (
        (574, 710, 9.5, 6.0), (558, 736, 5.2, 3.8), (596, 808, 10.5, 6.5),
        (632, 824, 6.0, 4.2), (736, 872, 7.5, 5.0), (878, 878, 9.5, 5.8),
        (964, 846, 7.5, 4.8), (990, 672, 6.5, 4.5), (628, 642, 6.5, 4.2),
    ):
        fill_ellipse(buf, dx, dy, rx, ry, COFFEE_MID, 255)
        fill_ellipse(buf, dx - rx * 0.25, dy - ry * 0.30, rx * 0.24, ry * 0.22, COFFEE_SPEC, 220)

    # Grounded contact shadow beneath the toppled mug
    fill_soft_ellipse(buf, 830, 684, 152, 48, (26, 10, 5), 165, power=1.75)

    # --- ENLARGED TOPPLED CHERRY-RED CERAMIC MUG ---
    handle_pts = catmull_rom_closed(
        [
            (768, 496), (772, 420), (836, 386), (906, 412), (932, 480), (918, 548),
            (886, 542), (896, 482), (876, 438), (836, 424), (806, 448), (806, 498),
        ],
        samples=10,
    )
    hmask = make_mask(handle_pts)
    fill_poly(buf, handle_pts, MUG_RED, 255)
    hhl = catmull_rom_open([(788, 446), (828, 400), (886, 416), (912, 470)], 10)
    draw_ribbon(buf, hhl, 14, 9, MUG_RED_BRIGHT, alpha=255, w_mid=16, mask=hmask)
    draw_ribbon(buf, hhl, 6, 3, (255, 192, 180), alpha=210, w_mid=7, mask=hmask)
    draw_closed_outline(buf, handle_pts, 5.5, MUG_OUTLINE)

    barrel_pts = catmull_rom_closed(
        [
            (730, 484), (848, 496), (950, 520), (974, 566), (968, 646),
            (930, 692), (824, 698), (708, 684), (684, 640), (688, 542),
        ],
        samples=10,
    )
    bmask = make_mask(barrel_pts)
    fill_poly(buf, barrel_pts, MUG_RED, 255)

    # Smooth curved underside ceramic shading
    fill_poly(buf, catmull_rom_closed([(680, 618), (824, 634), (982, 626), (982, 720), (678, 720)], 8), MUG_RED_SHADE, 215, mask=bmask)
    fill_poly(buf, catmull_rom_closed([(680, 664), (824, 676), (968, 664), (968, 722), (678, 722)], 8), MUG_RED_DEEP, 215, mask=bmask)
    fill_soft_ellipse(buf, 830, 634, 165, 36, MUG_RED_SHADE, 145, power=1.7, mask=bmask)

    # Silky curved ceramic gloss highlight bar
    fill_poly(buf, catmull_rom_closed([(748, 510), (928, 538), (934, 564), (744, 536)], 8), MUG_RED_BRIGHT, 255, mask=bmask)
    draw_ribbon(buf, catmull_rom_open([(760, 522), (848, 534), (918, 548)], 10), 11, 6, (255, 224, 214), alpha=225, w_mid=13, mask=bmask)
    draw_ribbon(buf, catmull_rom_open([(746, 672), (838, 682), (914, 672)], 8), 8, 6, (232, 92, 78), alpha=120, mask=bmask)
    draw_closed_outline(buf, barrel_pts, 6.0, MUG_OUTLINE)

    # Thick elliptical cream-rimmed mug opening facing viewer-left into spill
    rim_outer = ellipse_pts(712, 586, 45, 102, angle_deg=6, n=52)
    rim_inner = ellipse_pts(718, 586, 32, 87, angle_deg=6, n=48)
    fill_poly(buf, rim_outer, MUG_RIM_CREAM, 255)
    draw_closed_outline(buf, rim_outer, 5.5, MUG_OUTLINE)

    imask = make_mask(rim_inner)
    fill_poly(buf, rim_inner, MUG_RIM_SHADE, 255)
    fill_ellipse(buf, 736, 594, 42, 82, MUG_INSIDE_DARK, 255, mask=imask)
    fill_poly(buf, catmull_rom_closed([(678, 586), (730, 598), (764, 628), (744, 680), (688, 670)], 8), COFFEE_DEEP, 255, mask=imask)
    draw_ribbon(buf, catmull_rom_open([(692, 600), (724, 610), (748, 626)], 8), 5.0, 3.0, COFFEE_CREMA, alpha=205, mask=imask)
    draw_closed_outline(buf, rim_inner, 3.2, (108, 68, 52), alpha=205)

    # Silky pouring espresso ribbon connecting mug mouth to puddle
    pour_pts = catmull_rom_closed(
        [
            (698, 596), (676, 616), (654, 658), (646, 706), (654, 738),
            (714, 742), (736, 718), (734, 668), (736, 622), (718, 596),
        ],
        samples=10,
    )
    fill_poly(buf, pour_pts, COFFEE_MID, 255)
    pour_core = catmull_rom_closed([(706, 612), (682, 642), (674, 694), (684, 728), (720, 724), (722, 672)], 10)
    fill_poly(buf, pour_core, COFFEE_DEEP, 255)
    draw_ribbon(buf, catmull_rom_open([(700, 614), (680, 648), (674, 694)], 10), 9.0, 2.5, COFFEE_SPEC, alpha=225, w_mid=7.5)


def draw_paw_print(
    buf: bytearray,
    cx: float,
    cy: float,
    scale: float,
    angle_deg: float,
    alpha: int,
) -> None:
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def xf(lx: float, ly: float) -> Point:
        return ((lx * ca - ly * sa) * scale + cx, (lx * sa + ly * ca) * scale + cy)

    pad_local = [
        (0, 14), (-16, 18), (-24, 8), (-18, -6), (-8, -11),
        (0, -13), (8, -11), (18, -6), (24, 8), (16, 18),
    ]
    pad_pts = catmull_rom_closed([xf(px, py) for px, py in pad_local], 6)
    pad_bleed = catmull_rom_closed([xf(px * 1.12, py * 1.12) for px, py in pad_local], 6)
    toes = [
        (-22, -16, 8.2, 10.6, -24),
        (-8, -28, 8.4, 11.4, -8),
        (8, -28, 8.4, 11.4, 8),
        (22, -16, 8.2, 10.6, 24),
    ]

    bleed_a = int(alpha * 0.45)
    fill_poly(buf, pad_bleed, (138, 72, 30), alpha=bleed_a, aa_rows=1)
    for tx, ty, rx, ry, tang in toes:
        tcx, tcy = xf(tx, ty)
        fill_poly(buf, ellipse_pts(tcx, tcy, rx * scale * 1.14, ry * scale * 1.14, angle_deg + tang, 18), (138, 72, 30), alpha=bleed_a, aa_rows=1)

    fill_poly(buf, pad_pts, COFFEE_MID, alpha=alpha)
    for tx, ty, rx, ry, tang in toes:
        tcx, tcy = xf(tx, ty)
        fill_poly(buf, ellipse_pts(tcx, tcy, rx * scale, ry * scale, angle_deg + tang, 20), COFFEE_MID, alpha=alpha)

    if alpha > 170:
        ga = int(alpha * 0.56)
        hx, hy = xf(-6, -1)
        fill_ellipse(buf, hx, hy, 3.8 * scale, 2.5 * scale, COFFEE_SPEC, alpha=ga)
        for tx, ty, _, _, _ in toes:
            hx, hy = xf(tx - 2.0, ty - 2.6)
            fill_ellipse(buf, hx, hy, 1.8 * scale, 1.5 * scale, COFFEE_SPEC, alpha=ga)


def draw_evidence(
    buf: bytearray,
    head_mask: Mask,
    body_mask: Mask,
    right_paw_mask: Mask,
    rng: random.Random,
) -> None:
    # 1. Crisp 4-print coffee paw-print trail from spill -> soaked dripping paw
    for px, py, sc, ang, al in (
        (716, 868, 0.90, -124, 248),
        (648, 922, 0.96, -108, 240),
        (558, 944, 0.98, -70, 234),
        (456, 916, 0.96, -20, 246),
    ):
        draw_paw_print(buf, px, py, sc, ang, al)

    # 2. Small fresh pool & splash ring right beneath the soaked paw
    under_paw = catmull_rom_closed([(398, 840), (420, 830), (476, 830), (514, 840), (510, 854), (476, 862), (422, 858), (394, 850)], 8)
    fill_poly(buf, under_paw, (138, 70, 28), alpha=150)
    inner_pool = [(454 + (x - 454) * 0.88, 845 + (y - 845) * 0.82) for x, y in under_paw]
    fill_poly(buf, inner_pool, COFFEE_DEEP, alpha=255)
    fill_ellipse(buf, 433, 843.5, 11, 3.5, COFFEE_SPEC, alpha=175)

    # Splash dot beneath mid-air falling teardrop
    fill_ellipse(buf, 514, 888, 14, 6, COFFEE_MID, 255)
    fill_ellipse(buf, 511, 887, 5, 2, COFFEE_SPEC, alpha=185)

    # 3. Right front paw drenched in glossy dark espresso
    drench_pts = catmull_rom_closed(
        [
            (384, 728), (404, 744), (418, 720), (434, 754), (450, 714),
            (468, 748), (484, 722), (504, 738), (518, 846), (382, 846),
        ],
        samples=8,
    )
    stain_up = [(x, y - 12) for x, y in drench_pts]
    fill_poly(buf, stain_up, (156, 82, 34), alpha=145, mask=right_paw_mask)
    fill_poly(buf, drench_pts, COFFEE_MID, 255, mask=right_paw_mask)
    fill_poly(buf, catmull_rom_closed([(386, 762), (448, 754), (512, 760), (518, 846), (384, 846)], 8), COFFEE_DEEP, 255, mask=right_paw_mask)
    for tx in (428, 454, 480):
        draw_ribbon(buf, catmull_rom_open([(tx, 804), (tx - 2, 820), (tx + 3, 834)], 5), 4.6, 3.4, (18, 6, 3), mask=right_paw_mask)
    # Contoured liquid specular highlights (reads WET espresso!)
    draw_ribbon(buf, catmull_rom_open([(480, 750), (492, 780), (488, 808)], 8), 9.0, 3.0, COFFEE_SPEC, alpha=200, w_mid=8.5, mask=right_paw_mask)
    draw_ribbon(buf, catmull_rom_open([(414, 758), (416, 778), (420, 796)], 8), 6.5, 2.5, COFFEE_SPEC, alpha=130, w_mid=5.5, mask=right_paw_mask)
    fill_ellipse(buf, 480, 819, 8, 5, COFFEE_SPEC, alpha=185, mask=right_paw_mask)

    # Thick glossy hanging coffee drips right off the soaked paw
    for hdpts in (
        [(498, 808), (512, 828), (513, 844), (504, 852), (496, 842), (494, 824)],
        [(460, 824), (468, 840), (464, 854), (454, 854), (450, 840)],
        [(412, 824), (418, 838), (414, 848), (404, 846), (402, 834)],
    ):
        fill_poly(buf, catmull_rom_closed(hdpts, 6), COFFEE_DEEP, 255)
        cx, cy = hdpts[2]
        fill_ellipse(buf, cx - 3.3, cy - 6.3, 1.9, 2.7, COFFEE_SPEC, alpha=205)

    # Plump mid-air falling teardrop cleanly suspended over cream
    mid_drop = catmull_rom_closed([(514, 850), (522, 864), (520, 874), (514, 878), (508, 874), (506, 864)], 6)
    fill_poly(buf, mid_drop, COFFEE_MID, 255)
    fill_ellipse(buf, 512.5, 867, 2.5, 3.0, COFFEE_SPEC, alpha=215)

    # 4. Natural organic coffee splashes on white chest bib
    for sx, sy, rx, ry, rot, lobes, wob in (
        (456, 534, 24, 15, -24, 10, 0.28),
        (428, 560, 10, 7.5, 18, 8, 0.22),
        (484, 558, 9.5, 7.0, -22, 8, 0.22),
        (400, 520, 8.0, 5.0, -26, 7, 0.22),
        (486, 506, 6.5, 4.8, -32, 7, 0.22),
        (382, 552, 5.5, 4.2, -18, 7, 0.20),
        (418, 492, 5.2, 3.8, -24, 6, 0.20),
        (492, 588, 5.8, 7.2, -8, 7, 0.22),
    ):
        poly = make_splat_pts(sx, sy, rx, ry, rot, rng, lobes=lobes, wobble=wob)
        fill_poly(buf, poly, COFFEE_MID, 255, mask=body_mask)
        if rx > 9:
            fill_ellipse(buf, sx - rx * 0.28, sy - ry * 0.28, rx * 0.17, ry * 0.17, COFFEE_SPEC, alpha=155, mask=body_mask)
    draw_ribbon(buf, catmull_rom_open([(454, 536), (458, 564), (456, 594)], 8), 10, 7, COFFEE_DEEP, w_mid=5.5, mask=body_mask)
    fill_ellipse(buf, 456.5, 596, 5.5, 6.0, COFFEE_DEEP, 255, mask=body_mask)
    fill_ellipse(buf, 455.2, 594, 1.8, 2.0, COFFEE_SPEC, alpha=165, mask=body_mask)
    draw_ribbon(buf, catmull_rom_open([(470, 542), (474, 560), (476, 578)], 8), 6.5, 5.0, COFFEE_DEEP, w_mid=4.0, mask=body_mask)
    for fpts in ([(470, 526), (488, 512)], [(438, 526), (414, 512)], [(466, 542), (486, 550)]):
        draw_ribbon(buf, fpts, 6, 2, COFFEE_MID, mask=body_mask)

    # 5. Cheeky organic coffee splashes on mug-side cheek
    for sx, sy, rx, ry, rot, lobes, wob in (
        (522, 384, 15, 9.5, -24, 9, 0.28),
        (548, 362, 8.5, 5.5, -34, 7, 0.24),
        (494, 412, 9.5, 11, 14, 8, 0.24),
        (534, 422, 6.5, 7.5, -8, 7, 0.22),
        (474, 376, 5.2, 4.0, -20, 6, 0.22),
        (410, 392, 5.2, 3.8, -14, 6, 0.18),
    ):
        poly = make_splat_pts(sx, sy, rx, ry, rot, rng, lobes=lobes, wobble=wob)
        fill_poly(buf, poly, COFFEE_DEEP, 255, mask=head_mask)
        if rx > 7:
            fill_ellipse(buf, sx - rx * 0.29, sy - ry * 0.29, rx * 0.15, ry * 0.17, COFFEE_SPEC, alpha=155, mask=head_mask)
    draw_ribbon(buf, catmull_rom_open([(518, 388), (514, 408), (512, 428)], 6), 7, 5, COFFEE_DEEP, w_mid=4.0, mask=head_mask)

    # Tiny glossy coffee drop clinging onto the tip of the mug-side whisker!
    w_drop = catmull_rom_closed([(624, 394), (631, 404), (628, 414), (622, 417), (617, 413), (618, 402)], 6)
    fill_poly(buf, w_drop, COFFEE_DEEP, 255)
    fill_ellipse(buf, 622, 408, 2.0, 2.0, COFFEE_SPEC, alpha=210)


def draw_steam_wisps(buf: bytearray) -> None:
    """Airy curling steam simulated with 6 soft concentric translucent ribbons (no blur!)."""
    wisps = (
        ([(706, 514), (678, 444), (716, 368), (682, 294), (712, 224)], 22, 4, 26, 78),
        ([(764, 480), (796, 406), (756, 326), (802, 248), (776, 182)], 18, 3, 22, 68),
        ([(854, 496), (886, 428), (850, 360), (884, 292)], 14, 3, 17, 46),
    )
    for pts, ws, we, wm, peak_a in wisps:
        curve = catmull_rom_open(pts, 12)
        for mult, a_frac in (
            (2.25, 0.08),
            (1.80, 0.13),
            (1.42, 0.19),
            (1.08, 0.25),
            (0.76, 0.28),
            (0.45, 0.26),
        ):
            draw_ribbon(
                buf, curve, ws * mult, we * mult, (246, 250, 244),
                alpha=int(peak_a * a_frac), w_mid=wm * mult, aa_rows=1,
            )


def apply_radial_vignette(buf: bytearray) -> None:
    """Smooth elliptical corner vignette focusing attention tightly on cat and mug."""
    cx, cy = W * 0.5, H * 0.48
    inv_rx2 = 1.0 / ((W * 0.72) ** 2)
    inv_ry2 = 1.0 / ((H * 0.72) ** 2)
    # Only process corners outside inner clear radius d2 > 0.34!
    for y in range(H):
        dy = y + 0.5 - cy
        dy2 = dy * dy * inv_ry2
        if dy2 >= 0.34:
            # Whole row gets darkened smoothly
            off = y * W3
            for x in range(W):
                dx = x + 0.5 - cx
                d2 = dx * dx * inv_rx2 + dy2
                t = (d2 - 0.34) / 0.90
                if t > 1.0:
                    t = 1.0
                a = int(86 * t * t)
                if a > 0:
                    inv = 255 - a
                    p = off + x * 3
                    buf[p] = (6 * a + buf[p] * inv) >> 8
                    buf[p + 1] = (20 * a + buf[p + 1] * inv) >> 8
                    buf[p + 2] = (26 * a + buf[p + 2] * inv) >> 8
        else:
            # Skip bright center interval in C-speed math!
            inner_x = math.sqrt((0.34 - dy2) / inv_rx2)
            l_end = max(0, int(cx - inner_x))
            r_start = min(W, int(cx + inner_x))
            off = y * W3
            for x in range(0, l_end):
                dx = x + 0.5 - cx
                d2 = dx * dx * inv_rx2 + dy2
                t = (d2 - 0.34) / 0.90
                if t > 1.0:
                    t = 1.0
                a = int(86 * t * t)
                if a > 0:
                    inv = 255 - a
                    p = off + x * 3
                    buf[p] = (6 * a + buf[p] * inv) >> 8
                    buf[p + 1] = (20 * a + buf[p + 1] * inv) >> 8
                    buf[p + 2] = (26 * a + buf[p + 2] * inv) >> 8
            for x in range(r_start, W):
                dx = x + 0.5 - cx
                d2 = dx * dx * inv_rx2 + dy2
                t = (d2 - 0.34) / 0.90
                if t > 1.0:
                    t = 1.0
                a = int(86 * t * t)
                if a > 0:
                    inv = 255 - a
                    p = off + x * 3
                    buf[p] = (6 * a + buf[p] * inv) >> 8
                    buf[p + 1] = (20 * a + buf[p + 1] * inv) >> 8
                    buf[p + 2] = (26 * a + buf[p + 2] * inv) >> 8


# ---------------------------------------------------------------------------
# Pure stdlib PNG encoder (IHDR / IDAT / IEND with CRC32)
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_rgb(buf: bytearray, width: int, height: int) -> bytes:
    stride = width * 3
    # Filter type 0 (None) — blazing fast & compact for clean vector-shaded art
    raw = bytearray((stride + 1) * height)
    dst = 0
    src = 0
    for _ in range(height):
        raw[dst] = 0
        raw[dst + 1 : dst + 1 + stride] = buf[src : src + stride]
        dst += 1 + stride
        src += stride

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def render_scene() -> bytearray:
    rng = random.Random(SEED)
    buf = bytearray(W * H * 3)

    # 1. Deep teal paneled wall & sunlit cream tabletop
    draw_background(buf, rng)

    # 2. Grounded contact shadow under sitting cat
    fill_soft_ellipse(buf, 303, 830, 248, 52, (122, 90, 58), 110, power=1.7)
    fill_soft_ellipse(buf, 325, 829, 192, 32, (96, 66, 40), 95, power=1.8)

    # 3. Prim curled tabby tail
    draw_cat_tail(buf)

    # 4. Plump sitting body + tucked front legs
    body_mask, right_paw_mask = draw_cat_body_and_legs(buf)

    # 5. Giant innocent orange tabby head + hard upper-left side-eye
    head_mask = draw_cat_head(buf)

    # 6. Toppled cherry-red ceramic mug & silky coffee spill puddle
    draw_coffee_spill_and_mug(buf)

    # 7. Smoking-gun coffee evidence: paw-print trail, drenched dripping paw, splashes
    draw_evidence(buf, head_mask, body_mask, right_paw_mask, rng)

    # 8. Piping-hot curling steam wisps against deep teal wall
    draw_steam_wisps(buf)

    # 9. Smooth radial vignette
    apply_radial_vignette(buf)

    return buf


def main() -> None:
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "entry.png"

    buf = render_scene()
    png_bytes = encode_png_rgb(buf, W, H)
    out_path.write_bytes(png_bytes)


if __name__ == "__main__":
    main()
