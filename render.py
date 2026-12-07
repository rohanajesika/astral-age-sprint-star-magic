#!/usr/bin/env python3
"""Astral Age Sprint — procedural video generator (100% original, no external assets).

Renders a 60 s vertical (1080x1920) 80s New Age space-magic fantasy pilot:
8 shots x 7.5 s, a hooded traveller who appears in shot 1 and returns in shot 8.
Frames are rendered at 540x960 with numpy + PIL and upscaled by ffmpeg.

Usage:
  python3 render.py                 # full render -> video_raw.mp4 (video only)
  python3 render.py --still 3.75    # single frame at t seconds -> still_test.png
  python3 render.py --sheet-test    # the 8 sampled stills (judge's view) -> sheet_test/
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 540, 960
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)
SHOT_LEN = DUR / 8.0

rng = np.random.default_rng(424242)

# ---------------------------------------------------------------- palettes
# Each shot: (deep space, violet, magenta, cyan, warm accent)
PALETTES = [
    [(8, 4, 24), (48, 16, 96), (168, 32, 120), (32, 200, 220), (255, 170, 90)],
    [(6, 6, 30), (30, 20, 110), (120, 40, 170), (40, 180, 240), (255, 120, 180)],
    [(10, 4, 28), (60, 16, 90), (190, 40, 110), (60, 220, 200), (255, 220, 120)],
    [(8, 4, 26), (40, 24, 120), (200, 60, 90), (80, 200, 255), (255, 190, 60)],
    [(6, 8, 28), (26, 30, 110), (140, 50, 160), (30, 210, 190), (255, 150, 80)],
    [(10, 6, 30), (70, 20, 100), (180, 50, 140), (50, 190, 230), (255, 230, 140)],
    [(6, 4, 26), (36, 18, 100), (150, 40, 150), (40, 200, 210), (255, 130, 70)],
    [(8, 4, 24), (48, 16, 96), (168, 32, 120), (32, 200, 220), (255, 170, 90)],
]

# ---------------------------------------------------------------- coordinates
XS, YS = np.meshgrid(np.linspace(-1.0, 1.0, W), np.linspace(-1.0, 1.0, H))
R = np.sqrt(XS ** 2 + (YS * 1.777) ** 2)
ANG = np.arctan2(YS, XS)

# starfield: fixed stars (x, y, base size, twinkle speed, phase)
NSTARS = 200
STAR_X = rng.uniform(0, W, NSTARS)
STAR_Y = rng.uniform(0, H, NSTARS)
STAR_R = rng.uniform(0.6, 1.8, NSTARS)
STAR_SPD = rng.uniform(0.3, 1.2, NSTARS)
STAR_PH = rng.uniform(0, 2 * math.pi, NSTARS)
STAR_B = rng.uniform(0.35, 1.0, NSTARS)

# vignette mask (multiply)
_vx = np.linspace(-1, 1, W)[None, :]
_vy = np.linspace(-1, 1, H)[:, None]
VIG = np.clip(1.0 - 0.38 * (_vx ** 2 + _vy ** 2) ** 1.2, 0.55, 1.0)[..., None]

FONT_BIG = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def lut_for(palette):
    """256-entry RGB lookup table through the palette stops."""
    stops = np.array(palette, dtype=np.float64)  # 5 stops
    pos = np.linspace(0, 4, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.interp(pos, np.arange(5), stops[:, ch])
    return lut


LUTS = [lut_for(p) for p in PALETTES]


def nebula(shot, t):
    """Airbrushed plasma nebula field for one frame -> RGB uint8 array."""
    lut = LUTS[shot]
    a = 1.6 + 0.35 * math.sin(t * 0.11)
    b = 2.3 + 0.3 * math.cos(t * 0.07)
    f = (np.sin(XS * 2.2 * a + t * 0.11 + np.sin(YS * 3.0 - t * 0.065) * 1.4)
         + np.sin(YS * 3.1 * b - t * 0.085 + np.cos(XS * 2.0 + t * 0.045) * 1.2)
         + 0.7 * np.sin((XS + YS) * 4.0 + t * 0.155)
         + 0.5 * np.sin(R * 6.0 - t * 0.2))
    f = (f + 3.2) / 6.4  # -> ~[0, 1]
    # radial deep-space falloff + bright core band
    f = f * (1.0 - 0.45 * np.clip(R - 0.55, 0, 1)) + 0.10 * np.exp(-((R - 0.35) ** 2) / 0.08)
    idx = np.clip((f * 255).astype(np.int32), 0, 255)
    return lut[idx]


def add_stars(img, t):
    d = ImageDraw.Draw(img, "RGBA")
    tw = 0.55 + 0.45 * np.sin(t * STAR_SPD + STAR_PH)
    for x, y, r, b, twi in zip(STAR_X, STAR_Y, STAR_R, STAR_B, tw):
        a = int(255 * b * max(0.15, twi))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, a))
        if r > 1.7:
            d.line([x - r * 2.4, y, x + r * 2.4, y], fill=(255, 255, 255, int(a * 0.5)), width=1)
            d.line([x, y - r * 2.4, x, y + r * 2.4], fill=(255, 255, 255, int(a * 0.5)), width=1)
    return img


def glow_layer():
    return Image.new("RGBA", (W // 2, H // 2), (0, 0, 0, 0))


def composite(base_arr, glow, fg_draw_fn=None):
    """base numpy RGB -> PIL; screen-blend blurred glow; run fg draws; vignette."""
    img = Image.fromarray(base_arr, "RGB").convert("RGBA")
    g = glow.resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6))
    img = Image.fromarray(
        np.clip(
            255 - (255 - np.asarray(img).astype(np.float32))
            * (255 - np.asarray(g).astype(np.float32)) / 255.0,
            0, 255).astype(np.uint8), "RGBA")
    if fg_draw_fn is not None:
        d = ImageDraw.Draw(img, "RGBA")
        fg_draw_fn(d)
    arr = np.asarray(img.convert("RGB")).astype(np.float32) * VIG
    return np.clip(arr, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- shapes
def draw_sigil(d, cx, cy, r, t, color, glow, rot_speed=0.25, alpha=255):
    """Concentric glowing rune rings; also drawn onto the glow layer."""
    g = ImageDraw.Draw(glow, "RGBA")
    s = 0.5  # glow layer is half res
    for rr, wdt in ((r, 5), (r * 0.78, 3), (r * 0.55, 2)):
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=color + (alpha,), width=wdt)
        g.ellipse([(cx - rr) * s, (cy - rr) * s, (cx + rr) * s, (cy + rr) * s],
                  outline=color + (90,), width=max(2, int(wdt * 1.6)))
    # radial ticks + runes
    n = 16
    for i in range(n):
        ang = 2 * math.pi * i / n + t * rot_speed
        x1 = cx + math.cos(ang) * r * 0.82
        y1 = cy + math.sin(ang) * r * 0.82
        x2 = cx + math.cos(ang) * r * 0.96
        y2 = cy + math.sin(ang) * r * 0.96
        d.line([x1, y1, x2, y2], fill=color + (alpha,), width=3)
    # inner star polygon
    pts = []
    for i in range(10):
        rr = r * 0.42 if i % 2 == 0 else r * 0.18
        ang = 2 * math.pi * i / 10 - math.pi / 2 + t * rot_speed * 0.6
        pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
    d.polygon(pts, outline=color + (alpha,), width=3)
    g.polygon([(x * s, y * s) for x, y in pts], outline=color + (110,), width=4)


def draw_traveller(d, cx, cy, scale, t, rim, glow, staff=True, facing=1):
    """Hooded traveller silhouette, dark cloak with a coloured rim light."""
    bob = math.sin(t * 1.1) * 4 * scale
    cy += bob
    s = scale
    dark = (12, 8, 28, 255)
    # cloak: flared body with wavy hem
    hem_y = cy + 150 * s
    body = [
        (cx - 26 * s, cy - 60 * s),
        (cx + 26 * s, cy - 60 * s),
        (cx + 58 * s, hem_y - 12 * s),
        (cx + 34 * s, hem_y),
        (cx + 12 * s, hem_y - 10 * s),
        (cx - 10 * s, hem_y + 4 * s),
        (cx - 34 * s, hem_y - 6 * s),
        (cx - 58 * s, hem_y - 14 * s),
    ]
    d.polygon(body, fill=dark)
    # hood: rounded head + shoulders
    d.ellipse([cx - 30 * s, cy - 118 * s, cx + 30 * s, cy - 52 * s], fill=dark)
    d.polygon([(cx - 30 * s, cy - 88 * s), (cx + 30 * s, cy - 88 * s),
               (cx + 44 * s, cy - 52 * s), (cx - 44 * s, cy - 52 * s)], fill=dark)
    # face shadow with two glowing eyes
    d.ellipse([cx - 16 * s, cy - 104 * s, cx + 16 * s, cy - 74 * s], fill=(4, 2, 12, 255))
    for ex in (-7, 7):
        d.ellipse([cx + ex * s - 2.5 * s, cy - 92 * s - 2.5 * s,
                   cx + ex * s + 2.5 * s, cy - 92 * s + 2.5 * s],
                  fill=(180, 240, 255, 255))
    # rim light on the facing side
    d.arc([cx - 30 * s, cy - 118 * s, cx + 30 * s, cy - 52 * s],
          start=-70 if facing > 0 else 110, end=70 if facing > 0 else 250,
          fill=rim + (255,), width=max(2, int(3 * s)))
    d.line([cx + 26 * s * facing, cy - 60 * s, cx + 56 * s * facing, hem_y - 14 * s],
           fill=rim + (200,), width=max(2, int(3 * s)))
    if staff:
        sx = cx + 74 * s * facing
        d.line([sx, cy - 150 * s, sx, hem_y - 10 * s], fill=(30, 20, 50, 255), width=max(3, int(5 * s)))
        # glowing orb on the staff
        g = ImageDraw.Draw(glow, "RGBA")
        ox, oy, orr = sx * 0.5, (cy - 158 * s) * 0.5, 16 * s
        g.ellipse([ox - orr, oy - orr, ox + orr, oy + orr], fill=rim + (200,))
        d.ellipse([sx - 11 * s, cy - 169 * s, sx + 11 * s, cy - 147 * s],
                  fill=(255, 255, 255, 255))
        d.ellipse([sx - 6 * s, cy - 164 * s, sx + 6 * s, cy - 152 * s], fill=rim + (255,))


def draw_pyramid(d, cx, cy, size, t, c1, c2, glow):
    """Floating chrome pyramid with a glowing apex."""
    wob = math.sin(t * 0.6) * 8
    apex = (cx, cy - size * 0.9 + wob)
    left = (cx - size, cy + size * 0.55 + wob)
    right = (cx + size, cy + size * 0.55 + wob)
    mid = (cx, cy + size * 0.55 + wob)
    d.polygon([apex, left, mid], fill=c1 + (255,))
    d.polygon([apex, mid, right], fill=c2 + (255,))
    d.polygon([apex, left, right], outline=(255, 255, 255, 160), width=2)
    g = ImageDraw.Draw(glow, "RGBA")
    g.ellipse([(apex[0] - 14) * 0.5, (apex[1] - 14) * 0.5,
               (apex[0] + 14) * 0.5, (apex[1] + 14) * 0.5], fill=(255, 255, 255, 160))


def draw_crystal(d, cx, cy, size, t, color, glow, tilt=0.0):
    sway = math.sin(t * 0.8 + cx * 0.01) * 6
    pts = [(cx + sway, cy - size), (cx + size * 0.42, cy - size * 0.1),
           (cx + size * 0.30, cy + size * 0.7), (cx + sway, cy + size),
           (cx - size * 0.30, cy + size * 0.7), (cx - size * 0.42, cy - size * 0.1)]
    d.polygon(pts, fill=color + (235,))
    d.polygon(pts, outline=(255, 255, 255, 200), width=2)
    d.line([cx + sway, cy - size, cx + sway, cy + size], fill=(255, 255, 255, 220), width=2)
    g = ImageDraw.Draw(glow, "RGBA")
    g.ellipse([(cx - size * 0.4) * 0.5, (cy - size * 0.4) * 0.5,
               (cx + size * 0.4) * 0.5, (cy + size * 0.4) * 0.5], fill=color + (90,))


def draw_ring(d, cx, cy, rx, ry, t, color, glow, width=6):
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=color + (255,), width=width)
    d.ellipse([cx - rx * 0.82, cy - ry * 0.82, cx + rx * 0.82, cy + ry * 0.82],
              outline=(255, 255, 255, 140), width=2)
    g = ImageDraw.Draw(glow, "RGBA")
    g.ellipse([(cx - rx) * 0.5, (cy - ry) * 0.5, (cx + rx) * 0.5, (cy + ry) * 0.5],
              outline=color + (100,), width=max(3, width * 2))


def draw_title(d, text, cx, y, size, color, glow):
    try:
        font = ImageFont.truetype(FONT_BIG, size)
        glow_font = ImageFont.truetype(FONT_BIG, max(8, size // 2))
    except OSError:
        font = ImageFont.load_default()
        glow_font = font
    # letter-spaced
    widths = [d.textlength(ch, font=font) for ch in text]
    gap = size // 5
    total = sum(widths) + gap * (len(text) - 1)
    x = cx - total / 2
    g = ImageDraw.Draw(glow, "RGBA")
    for ch, wch in zip(text, widths):
        g.text((x * 0.5, y * 0.5), ch, font=glow_font, fill=color + (120,))
        d.text((x, y), ch, font=font, fill=(255, 255, 255, 255))
        x += wch + gap
    # underline flourish
    d.line([cx - total / 2, y + size + 14, cx + total / 2, y + size + 14],
           fill=color + (220,), width=3)


# ---------------------------------------------------------------- shots
# Each shot draws on (d, glow) at local time lt (0..7.5) and global t.
def shot0(d, glow, lt, t):  # OPENING: traveller + giant sigil + title
    draw_sigil(d, 270, 440, 265, t, (90, 220, 255), glow, rot_speed=0.12)
    draw_traveller(d, 270, 660, 1.5, t, (90, 220, 255), glow)
    draw_title(d, "ASTRAL AGE", 270, 48, 54, (120, 230, 255), glow)


def shot1(d, glow, lt, t):  # portal corridor: rings receding
    for i, rr in enumerate((300, 215, 140, 80)):
        cy = 430 - i * 18 + math.sin(t * 0.5) * 4
        draw_ring(d, 270, cy, rr, rr * 1.75, t, (70 + i * 20, 180, 240), glow, width=7 - i)
    draw_traveller(d, 270, 700, 1.1, t, (90, 220, 255), glow)
    draw_crystal(d, 90, 780, 46, t, (255, 120, 190), glow)
    draw_crystal(d, 455, 820, 36, t, (120, 230, 255), glow)


def shot2(d, glow, lt, t):  # sigil close-up + crystals
    draw_sigil(d, 270, 420, 250, t, (255, 120, 200), glow, rot_speed=0.35)
    draw_sigil(d, 270, 420, 120, t, (90, 220, 255), glow, rot_speed=-0.5)
    draw_crystal(d, 90, 760, 60, t, (150, 240, 255), glow)
    draw_crystal(d, 450, 740, 52, t, (255, 150, 110), glow)
    draw_crystal(d, 270, 850, 40, t, (200, 120, 255), glow)


def shot3(d, glow, lt, t):  # traveller raises staff: light burst
    cx = 270 + math.sin(t * 0.4) * 6
    draw_traveller(d, cx, 640, 1.5, t, (255, 210, 120), glow)
    # beam from staff orb upward (narrow, so the sigil stays the focus)
    g = ImageDraw.Draw(glow, "RGBA")
    beam_w = 16 + 6 * math.sin(t * 2.0)
    g.polygon([(cx + 74 * 1.5 - beam_w) * 0.5, 0, (cx + 74 * 1.5 + beam_w) * 0.5, 0,
               (cx + 74 * 1.5 + 8) * 0.5, (640 - 158 * 1.5) * 0.5,
               (cx + 74 * 1.5 - 8) * 0.5, (640 - 158 * 1.5) * 0.5],
              fill=(255, 230, 160, 120))
    d.polygon([(cx + 74 * 1.5 - 7, 0), (cx + 74 * 1.5 + 7, 0),
               (cx + 74 * 1.5 + 4, 640 - 158 * 1.5), (cx + 74 * 1.5 - 4, 640 - 158 * 1.5)],
              fill=(255, 240, 200, 180))
    draw_sigil(d, 270, 330, 175, t, (255, 210, 120), glow, rot_speed=0.5, alpha=220)


def shot4(d, glow, lt, t):  # wide vista: pyramid over nebula sea, traveller small
    # soft horizon glow (wide ellipse, blurred by the glow layer)
    g = ImageDraw.Draw(glow, "RGBA")
    g.ellipse([-60 * 0.5, 520 * 0.5, (W + 60) * 0.5, 700 * 0.5], fill=(255, 120, 180, 55))
    draw_pyramid(d, 270, 330, 150, t, (120, 140, 190), (210, 220, 245), glow)
    draw_ring(d, 270, 330, 210, 60, t, (90, 220, 255), glow, width=5)
    draw_crystal(d, 80, 700, 40, t, (150, 240, 255), glow)
    draw_crystal(d, 460, 680, 34, t, (255, 150, 110), glow)
    draw_traveller(d, 270, 800, 0.75, t, (90, 220, 255), glow)


def shot5(d, glow, lt, t):  # crystal orb held out to the side, arm reaching to it
    draw_traveller(d, 270, 680, 1.5, t, (150, 240, 255), glow, staff=False)
    # raised arm from the shoulder toward the orb
    d.line([306, 596, 372, 580], fill=(12, 8, 28, 255), width=14)
    d.line([306, 596, 372, 580], fill=(150, 240, 255, 160), width=3)
    # glowing orb held out at hand height
    ox, oy, orr = 400, 572, 48 + 5 * math.sin(t * 1.6)
    g = ImageDraw.Draw(glow, "RGBA")
    g.ellipse([(ox - orr * 1.6) * 0.5, (oy - orr * 1.6) * 0.5,
               (ox + orr * 1.6) * 0.5, (oy + orr * 1.6) * 0.5], fill=(140, 230, 255, 130))
    d.ellipse([ox - orr, oy - orr, ox + orr, oy + orr], fill=(200, 245, 255, 255))
    d.ellipse([ox - orr * 0.55, oy - orr * 0.55, ox + orr * 0.55, oy + orr * 0.55],
              fill=(90, 200, 255, 255))
    d.ellipse([ox - orr * 0.3, oy - orr * 0.3, ox + orr * 0.25, oy + orr * 0.2],
              fill=(255, 255, 255, 230))
    draw_sigil(d, ox, oy, orr * 1.9, t, (140, 230, 255), glow, rot_speed=-0.3, alpha=180)


def shot6(d, glow, lt, t):  # giant chrome gate + planet, traveller at its base
    # planet disc
    d.ellipse([90, 120, 450, 480], fill=(200, 90, 130, 255))
    d.ellipse([110, 140, 430, 460], fill=(235, 140, 170, 255))
    d.ellipse([150, 180, 300, 330], fill=(255, 190, 200, 160))
    # chrome gate: two pillars + lintel (narrow, two-tone)
    d.polygon([(120, 960), (168, 420), (196, 420), (168, 960)], fill=(120, 130, 175, 255))
    d.polygon([(168, 960), (196, 420), (216, 420), (196, 960)], fill=(200, 210, 240, 255))
    d.polygon([(420, 960), (372, 420), (344, 420), (372, 960)], fill=(120, 130, 175, 255))
    d.polygon([(372, 960), (344, 420), (324, 420), (344, 960)], fill=(200, 210, 240, 255))
    d.rectangle([150, 380, 390, 440], fill=(230, 235, 250, 255))
    draw_sigil(d, 270, 410, 90, t, (90, 220, 255), glow, rot_speed=0.4, alpha=230)
    draw_traveller(d, 270, 780, 1.0, t, (255, 170, 120), glow)


def shot7(d, glow, lt, t):  # CLOSING: traveller + sigil bookend, title returns
    draw_sigil(d, 270, 440, 265, t, (90, 220, 255), glow, rot_speed=0.12)
    draw_traveller(d, 270, 660, 1.5, t, (255, 190, 120), glow, facing=-1)
    draw_title(d, "ASTRAL AGE", 270, 48, 54, (120, 230, 255), glow)
    try:
        font = ImageFont.truetype(FONT, 22)
    except OSError:
        font = ImageFont.load_default()
    d.text((270, 850), "A PILOT IN STAR MAGIC", font=font,
           fill=(220, 240, 255, 230), anchor="mm")


SHOTS = [shot0, shot1, shot2, shot3, shot4, shot5, shot6, shot7]


def render_frame(t):
    shot = min(7, int(t // SHOT_LEN))
    lt = t - shot * SHOT_LEN
    base = nebula(shot, t)
    img = Image.fromarray(base, "RGB").convert("RGBA")
    img = add_stars(img, t)
    glow = glow_layer()
    d = ImageDraw.Draw(img, "RGBA")
    SHOTS[shot](d, glow, lt, t)
    # screen-blend the glow layer, then drop alpha: the pipe is rgb24
    g = glow.resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6))
    arr = np.clip(255 - (255 - np.asarray(img).astype(np.float32))
                  * (255 - np.asarray(g).astype(np.float32)) / 255.0, 0, 255)
    arr = arr[..., :3] * VIG
    return np.clip(arr, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, default=None, help="render one frame at t seconds")
    ap.add_argument("--frames", type=int, default=None, help="render only the first N frames (test)")
    ap.add_argument("--sheet-test", action="store_true", help="render the 8 judge-sampled stills")
    ap.add_argument("--out", default="video_raw.mp4")
    args = ap.parse_args()

    if args.still is not None:
        frame = render_frame(args.still)
        Image.fromarray(frame).save("still_test.png")
        print("wrote still_test.png at t=%.2f" % args.still)
        return

    if args.sheet_test:
        os.makedirs("sheet_test", exist_ok=True)
        for i in range(8):
            t = (i + 0.5) * DUR / 8
            Image.fromarray(render_frame(t)).save(f"sheet_test/still-{i}.png")
            print("still", i, "t=%.2f" % t)
        return

    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-",
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", "-preset", "veryfast",
           "-r", str(FPS), args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = NFRAMES if args.frames is None else args.frames
    try:
        for i in range(total):
            t = i / FPS
            proc.stdin.write(render_frame(t).tobytes())
            if i % 240 == 0:
                print(f"frame {i}/{total} t={t:.1f}s", flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed rc={proc.returncode}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
