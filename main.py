#!/usr/bin/env python3
"""Wet Paw Alibi: an innocent cat beside a knocked-over coffee mug.

Draws one square 1024x1024 picture to /output/entry.png (falls back to
./entry.png when /output is not writable). Pure PIL, deterministic.
"""
import math
import os

from PIL import Image, ImageDraw

S = 3  # supersample factor, downscaled at the end for clean edges
W = 1024 * S

TEAL = (18, 110, 110)
TEAL_D = (12, 84, 88)
TABLE = (245, 222, 179)
TABLE_D = (232, 199, 145)
ORANGE = (243, 146, 44)
ORANGE_D = (214, 108, 24)
CREAM = (255, 240, 214)
PINK = (244, 130, 140)
RED = (205, 38, 48)
RED_D = (158, 24, 36)
COFFEE = (74, 42, 20)
COFFEE_L = (110, 66, 32)
INK = (46, 30, 18)
WHITE = (255, 255, 255)
GREEN = (46, 160, 90)


def sc(v):
    return v * S


def box(x0, y0, x1, y1):
    return [sc(x0), sc(y0), sc(x1), sc(y1)]


def ell(d, x0, y0, x1, y1, fill, outline=None, width=0):
    d.ellipse(box(x0, y0, x1, y1), fill=fill, outline=outline,
              width=sc(width) if width else 1)


def poly(d, pts, fill, outline=None, width=0):
    p = [(sc(x), sc(y)) for x, y in pts]
    d.polygon(p, fill=fill)
    if outline:
        d.line(p + [p[0]], fill=outline, width=sc(width), joint="curve")


def line(d, pts, fill, width):
    d.line([(sc(x), sc(y)) for x, y in pts], fill=fill,
           width=sc(width), joint="curve")


def arc(d, x0, y0, x1, y1, a0, a1, fill, width):
    d.arc(box(x0, y0, x1, y1), a0, a1, fill=fill, width=sc(width))


def blob(d, cx, cy, rx, ry, wobble, seed, fill):
    pts = []
    for i in range(48):
        t = 2 * math.pi * i / 48
        r = 1 + wobble * math.sin(3 * t + seed) + 0.5 * wobble * math.sin(7 * t + seed * 2)
        pts.append((cx + rx * r * math.cos(t), cy + ry * r * math.sin(t)))
    poly(d, pts, fill)


def pawprint(d, cx, cy, size, angle, fill):
    ca, sa = math.cos(angle), math.sin(angle)
    def rot(x, y):
        return (cx + x * ca - y * sa, cy + x * sa + y * ca)
    # main pad
    pts = []
    for i in range(32):
        t = 2 * math.pi * i / 32
        pts.append(rot(size * 0.62 * math.cos(t), size * 0.5 * math.sin(t)))
    poly(d, pts, fill)
    for dx, dy in [(-0.62, -0.62), (-0.22, -0.82), (0.22, -0.82), (0.62, -0.62)]:
        tx, ty = rot(dx * size, dy * size)
        ell(d, tx - size * 0.2, ty - size * 0.26, tx + size * 0.2,
            ty + size * 0.26, fill)


def draw():
    img = Image.new("RGB", (W, W), TEAL)
    d = ImageDraw.Draw(img)

    # wall + table
    d.rectangle(box(0, 0, 1024, 700), fill=TEAL)
    d.rectangle(box(0, 700, 1024, 1024), fill=TABLE)
    d.rectangle(box(0, 688, 1024, 706), fill=TEAL_D)
    for x in range(-200, 1200, 190):  # table planks
        line(d, [(x, 1024), (x + 90, 706)], TABLE_D, 5)
    ell(d, 60, 60, 300, 300, (24, 124, 122))   # soft wall light
    ell(d, 740, 40, 1010, 270, (24, 124, 122))

    ell(d, 90, 900, 700, 990, (238, 208, 158))
    ell(d, 600, 800, 990, 900, (238, 208, 158))
    # ---- coffee pool (under mug, spreading toward viewer) ----
    blob(d, 800, 880, 262, 105, 0.10, 1.3, COFFEE)
    blob(d, 720, 862, 210, 68, 0.12, 4.0, COFFEE_L)
    blob(d, 705, 905, 125, 48, 0.14, 2.2, COFFEE)
    for x, y, r in [(470, 930, 13), (520, 965, 9), (905, 790, 11),
                    (965, 855, 8), (430, 880, 8), (1000, 940, 12)]:
        ell(d, x - r, y - r * 0.6, x + r, y + r * 0.6, COFFEE)

    # ---- cat tail curling around the right side ----
    arc(d, 430, 640, 760, 950, -30, 130, ORANGE, 64)
    arc(d, 430, 640, 760, 950, -30, 130, INK, 0)
    for a in (0.15, 0.5, 0.85):
        x = 595 + 165 * math.cos(math.radians(-30 + 160 * a))
        y = 795 + 155 * math.sin(math.radians(-30 + 160 * a))
        ell(d, x - 16, y - 30, x + 16, y + 30, ORANGE_D)

    arc(d, 8, 760, 300, 1010, 95, 265, ORANGE, 58)
    for x, y in [(52, 905), (78, 955), (128, 985)]:
        ell(d, x - 14, y - 26, x + 14, y + 26, ORANGE_D)
    # ---- cat body ----
    ell(d, 105, 470, 655, 965, ORANGE, INK, 7)          # torso
    ell(d, 78, 720, 300, 955, ORANGE, INK, 7)           # left haunch
    ell(d, 460, 720, 685, 955, ORANGE, INK, 7)          # right haunch
    ell(d, 240, 560, 520, 900, CREAM)                   # chest
    for x, y in [(262, 660), (505, 690), (275, 770)]:   # coffee splashes on chest
        ell(d, x - 14, y - 10, x + 14, y + 10, COFFEE)
        ell(d, x + 22, y + 16, x + 32, y + 24, COFFEE)

    # front legs, neatly together
    for x0 in (278, 392):
        d.rounded_rectangle(box(x0, 605, x0 + 100, 905), radius=sc(48),
                            fill=ORANGE, outline=INK, width=sc(7))
    # left paw clean, right paw soaked in coffee
    ell(d, 272, 862, 388, 935, CREAM, INK, 7)
    ell(d, 382, 862, 505, 938, COFFEE, INK, 7)
    ell(d, 405, 878, 480, 915, COFFEE_L)
    for x in (412, 443, 474):  # toe bumps on the soaked paw
        ell(d, x - 17, 852, x + 17, 892, COFFEE, INK, 5)
    for x in (428, 459):
        line(d, [(x, 892), (x, 922)], COFFEE_L, 5)
    for x in (305, 338):  # toe lines, clean paw
        line(d, [(x, 895), (x, 925)], INK, 5)
    # drips falling from the wet paw
    for x, y in [(425, 952), (468, 968)]:
        poly(d, [(x, y - 16), (x - 9, y + 8), (x + 9, y + 8)], COFFEE)
        ell(d, x - 10, y + 2, x + 10, y + 20, COFFEE)

    # pawprint trail: mug -> wet paw (the evidence)
    pawprint(d, 618, 978, 36, -0.5, COFFEE)
    pawprint(d, 532, 990, 32, -0.4, COFFEE)

    # ---- cat head ----
    poly(d, [(150, 300), (185, 95), (330, 205)], ORANGE, INK, 7)   # left ear
    poly(d, [(610, 300), (575, 95), (430, 205)], ORANGE, INK, 7)   # right ear
    poly(d, [(190, 265), (205, 150), (290, 210)], PINK)
    poly(d, [(570, 265), (555, 150), (470, 210)], PINK)
    ell(d, 125, 165, 635, 615, ORANGE, INK, 8)                     # head
    ell(d, 215, 400, 545, 600, CREAM)                              # muzzle
    for x in (320, 380, 440):                                      # forehead stripes
        line(d, [(x, 185), (x, 245)], ORANGE_D, 16)
    for y in (360, 410):                                           # cheek stripes
        line(d, [(140, y), (205, y + 12)], ORANGE_D, 13)
        line(d, [(620, y), (555, y + 12)], ORANGE_D, 13)
    ell(d, 500, 300, 528, 330, COFFEE)                             # splash on cheek

    # raised innocent brows
    arc(d, 205, 268, 330, 340, 200, 335, INK, 11)
    arc(d, 430, 268, 555, 340, 205, 340, INK, 11)
    # huge round eyes, pupils glancing away from the mug (up-left)
    for cx in (268, 492):
        ell(d, cx - 62, 300, cx + 62, 440, WHITE, INK, 7)
        ell(d, cx - 52, 310, cx + 28, 418, GREEN)
        ell(d, cx - 42, 326, cx + 6, 402, INK)
        ell(d, cx - 34, 334, cx - 10, 362, WHITE)
        ell(d, cx + 2, 386, cx + 16, 400, WHITE)
    ell(d, 185, 470, 265, 515, (250, 170, 150))
    ell(d, 495, 470, 575, 515, (250, 170, 150))
    # nose + tiny innocent mouth
    poly(d, [(352, 452), (408, 452), (380, 482)], PINK, INK, 5)
    arc(d, 330, 468, 382, 516, 15, 165, INK, 7)
    arc(d, 378, 468, 430, 516, 15, 165, INK, 7)
    # whiskers
    for y0, y1 in [(455, 440), (478, 478), (500, 518)]:
        line(d, [(250, y0), (95, y1)], WHITE, 6)
        line(d, [(510, y0), (665, y1)], WHITE, 6)

    # ---- knocked-over mug, big in the right foreground ----
    # handle behind body
    arc(d, 800, 470, 985, 665, -95, 130, RED_D, 40)
    arc(d, 800, 470, 985, 665, -95, 130, RED, 26)
    # body lying on its side, mouth facing lower-left toward the pool
    poly(d, [(655, 600), (880, 505), (955, 720), (720, 830)], RED, INK, 8)
    poly(d, [(700, 640), (880, 555), (915, 660), (735, 760)], RED_D)
    # white stripe + heart-free plain band
    poly(d, [(760, 562), (815, 538), (885, 740), (828, 768)], WHITE)
    poly(d, [(845, 522), (868, 512), (932, 700), (908, 712)], (235, 120, 125))
    # mug mouth (rim ellipse) with coffee still inside
    ell(d, 600, 575, 745, 855, WHITE, INK, 8)
    ell(d, 622, 600, 723, 830, COFFEE)
    ell(d, 645, 640, 700, 760, COFFEE_L)
    # coffee pouring from the mouth into the pool
    poly(d, [(648, 790), (702, 805), (738, 900), (668, 900)], COFFEE)
    ell(d, 620, 760, 652, 792, COFFEE)
    ell(d, 700, 845, 726, 870, COFFEE_L)

    return img.resize((1024, 1024), Image.LANCZOS)


def main():
    img = draw()
    out = "/output/entry.png"
    try:
        os.makedirs("/output", exist_ok=True)
        img.save(out, "PNG", optimize=True)
    except OSError:
        img.save("entry.png", "PNG", optimize=True)


if __name__ == "__main__":
    main()
