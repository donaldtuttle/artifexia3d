"""Seamless PBR textures for city.py, drawn from a seed. Nothing is loaded from disk.

Each look is a base color, normal (+Y) and ORM map, plus a light map for lit windows. A tile
covers a known number of meters, so one look fits walls and ground of any size.
"""

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from shapes import linear

BAY, FLOOR, CELLS = 3.2, 3.6, 8  # Meters per window bay and story, and bays and stories per tile.

# Share of a bay and story that the glass fills, frame bars per window, glass color, and the
# roughness and metalness of the glass.
STYLES = dict(
    curtain=dict(w=0.94, h=0.90, bars=1, glass="#4A6478", rough=0.12, metal=0.55),
    ribbon=dict(w=1.0, h=0.52, bars=1, glass="#3C4C58", rough=0.12, metal=0.3),
    punched=dict(w=0.46, h=0.58, bars=2, glass="#34424C", rough=0.15, metal=0.0),
    house=dict(w=0.36, h=0.42, bars=2, glass="#3A4852", rough=0.18, metal=0.0),
    shed=dict(w=0.62, h=0.16, bars=3, glass="#4A5860", rough=0.25, metal=0.0),
)
# Roughness, metalness and grain of each wall style.
WALLS = dict(curtain=(0.35, 0.7, 0.02), ribbon=(0.7, 0, 0.05), punched=(0.85, 0, 0.10),
             house=(0.9, 0, 0.06), shed=(0.5, 0.35, 0.04))


def noise(rng, size, *octaves):
    """Return seamless noise around 0 with a spread of 1. Octaves are blur widths in pixels."""
    total = np.zeros((size, size))
    for width in octaves:
        x = nd.gaussian_filter(rng.standard_normal((size, size)), width, mode="wrap")
        total += x / x.std()
    return total / total.std()


def relief(height, strength):
    """Turn height into a seamless +Y normal map. Rows run down and green points up."""
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * strength
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * strength
    n = np.stack([-gx, gy, np.ones_like(height)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def picture(x):
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))


def rgb(color):
    linear(color)  # Same error message for a bad color as in the other tools.
    return np.array(list(bytes.fromhex(color[1:]))) / 255


def maps(color, height, rough, metal=0.0, strength=2.0, shade=1.0, light=None):
    full = np.ones_like(height)
    return dict(color=picture(color), normal=picture(relief(height, strength)),
                orm=picture(np.stack([full * shade, full * rough, full * metal], -1)),
                light=None if light is None else picture(light))


def facade(rng, style, color, lit, size):
    """Draw 8 bays by 8 stories. Each window has its own tint, blind and lamp."""
    s, (rough, metal, grain) = STYLES[style], WALLS[style]
    px = size // CELLS
    y, x = np.mgrid[:size, :size]
    u, v = (x % px + 0.5) / px, (y % px + 0.5) / px  # v runs down from the top of the story.
    cell = (y // px, x // px)
    half_w, half_h, mid = s["w"] / 2, s["h"] / 2, 0.47
    glass = (abs(u - 0.5) < half_w) & (abs(v - mid) < half_h)
    frame = 2.2 / px
    inner = (abs(u - 0.5) < half_w - frame * (s["w"] < 1)) & (abs(v - mid) < half_h - frame)
    for k in range(1, s["bars"]):
        inner &= abs(u - 0.5 + half_w - 2 * half_w * k / s["bars"]) > frame / 2
    if s["w"] >= 1:
        inner &= abs(u - 0.5) < 0.5 - frame / 2
    wall = rgb(color) * (1 + grain * noise(rng, size, 1, 6, 40)[..., None])
    height = np.where(glass, -3.0, 0) + np.where(glass & ~inner, 1.5, 0)
    if style == "punched":  # Brick courses and a sill.
        rows, long = size / CELLS / 20, size / CELLS / 6
        row = np.floor(y / rows)
        joint = (y % rows < 1) | ((x + (row % 2) * long / 2) % long < 1)
        wall = wall * (1 - 0.16 * joint[..., None])
        height = height - 0.35 * (joint & ~glass)
        sill = (abs(u - 0.5) < half_w + 0.03) & (abs(v - mid - half_h - 0.02) < 0.02)
        wall = np.where(sill[..., None], 0.55 * wall + 0.4, wall)
        height = np.where(sill, 1.5, height)
    elif style == "house":  # Lap siding and white trim.
        lap = (y % (size / CELLS / 16)) / (size / CELLS / 16)
        wall = wall * (1 - 0.10 * (lap > 0.85))[..., None]
        height = height + np.where(glass, 0, lap * 0.8)
        trim = (abs(u - 0.5) < half_w + 0.03) & (abs(v - mid) < half_h + 0.03) & ~glass
        wall = np.where(trim[..., None], 0.93, wall)
    elif style == "shed":  # Standing seams.
        seam = (x % (size / CELLS / 8)) < 2
        wall = wall * (1 - 0.22 * seam)[..., None]
        height = height + np.where(glass, 0, seam * 1.5)
    elif style == "ribbon":  # Panel joints under the windows.
        joint = (x % px < 1.5) & ~glass
        wall = wall * (1 - 0.25 * joint)[..., None]
        height = height - joint * 0.8
    vary = 0.07 if style == "curtain" else 0.25
    tint = rng.uniform(1 - vary, 1 + vary, (CELLS, CELLS))[cell]
    pane = rgb(s["glass"]) * tint[..., None]
    if style == "curtain":
        pane = 0.55 * pane + 0.45 * rgb(color) * tint[..., None]
    blind = np.where(rng.random((CELLS, CELLS)) < 0.35, rng.uniform(0.15, 0.6, (CELLS, CELLS)), 0)[cell]
    drawn = inner & ((v - mid + half_h) / s["h"] < blind) & (style != "curtain")
    pane = np.where(drawn[..., None], 0.62, pane)
    bars = np.full(3, 0.9) if style == "house" else rgb(color) * 0.55
    out = np.where(inner[..., None], pane, np.where(glass[..., None], bars, wall))
    light = None
    if lit > 0:
        on = (rng.random((CELLS, CELLS)) < lit)[cell] & inner
        warm = np.array([1.0, 0.78, 0.48]) * (1 - 0.25 * rng.random((CELLS, CELLS, 1)))[cell]
        fall = 1 - 0.45 * ((v - mid + half_h) / s["h"])
        light = np.where(on[..., None], warm * fall[..., None], 0)
    shade = np.where(glass & (v < mid - half_h + 0.08), 0.6, 1.0)
    bare = inner & ~drawn
    return maps(out, nd.gaussian_filter(height, 0.6, mode="wrap"), np.where(bare, s["rough"], rough),
                np.where(bare, s["metal"], np.where(glass, 0.0, metal)), 0.5, shade, light)


def shopfront(rng, lit, size):
    """Draw eight shop bays, one tall story: sign band, awning, wide glass and a plinth."""
    px = size // CELLS
    y, x = np.mgrid[:size, :size]
    u, v, bay = (x % px + 0.5) / px, (y + 0.5) / size, x // px
    shop = bay // 2  # Two bays share one sign and color.
    hues = np.array([rgb(c) for c in ("#7A2E2A", "#24465A", "#2F4F3A", "#8A6A32", "#3A3A40", "#6A4560")])
    paint = hues[rng.permutation(len(hues))[: CELLS // 2]][shop]
    glass = (abs(u - 0.5) < 0.45) & (v > 0.34) & (v < 0.88)
    sign, awning = v < 0.17, (v >= 0.17) & (v < 0.34)
    stripe = (x // (px // 8)) % 2 == 0
    out = np.full((size, size, 3), 0.24)
    out = np.where(sign[..., None], paint * 0.9, out)
    out = np.where(awning[..., None], np.where(stripe[..., None], paint * 1.15, 0.86), out)
    out = np.where(glass[..., None], rgb("#3C464C") * rng.uniform(0.8, 1.3, CELLS)[bay][..., None], out)
    light = None
    if lit > 0:
        on = (rng.random(CELLS) < min(1, lit * 2 + 0.2))[bay] & glass
        light = np.where(on[..., None], np.array([1.0, 0.82, 0.58]) * (1.1 - 0.5 * v)[..., None], 0)
    height = np.where(glass, -2.0, 0) + np.where(awning, 3 * v, 0)
    return maps(out, nd.gaussian_filter(height, 0.8, mode="wrap"), np.where(glass, 0.1, 0.7), 0, 0.5, 1, light)


def road(rng, lanes, size):
    """Half a street: u runs from the center line to the kerb, v along 12 m of road."""
    y, x = np.mgrid[:size, :size]
    u, v = (x + 0.5) / size, (y + 0.5) / size
    grain = noise(rng, size, 0.8, 3, 60)
    wear = np.exp(-((u * lanes * 2 % 1 - 0.5) / 0.16) ** 2)
    out = (0.30 + 0.018 * grain - 0.025 * wear)[..., None] * np.array([1, 1, 1.03])
    if lanes > 1:
        line = (u > 0.012) & (u < 0.026)  # One of two solid lines.
        for k in range(1, lanes):
            line |= (abs(u - k / (lanes + 0.35)) < 0.006) & (v < 0.4)
        line |= abs(u - lanes / (lanes + 0.35)) < 0.006
    else:
        line = (u < 0.014) & (v < 0.5)
    worn = 0.78 + 0.05 * grain
    out = np.where(line[..., None], worn[..., None], out)
    return maps(out, grain * 0.25, np.where(line, 0.6, 0.88), strength=0.9)


def crosswalk(rng, size):
    y, x = np.mgrid[:size, :size]
    grain = noise(rng, size, 0.8, 3, 40)
    bar = (x + 0.5) / size % 0.5 < 0.25
    out = np.where(bar, 0.8 + 0.05 * grain, 0.30 + 0.018 * grain)[..., None] * np.ones(3)
    return maps(out, grain * 0.25, np.where(bar, 0.6, 0.88), strength=0.9)


def ground(rng, color, spread, rough, size, joints=0, strength=0.9):
    """Plain ground, or slabs with `joints` joints per tile. Only fine grain, so repeats stay hidden."""
    y, x = np.mgrid[:size, :size]
    grain = noise(rng, size, 1, 2.5, 7)
    out, height = rgb(color) * (1 + spread * grain)[..., None], grain * 0.3
    if joints:
        step = size // joints
        tone = rng.uniform(0.93, 1.05, (joints, joints))[(y // step) % joints, (x // step) % joints]
        gap = (x % step < 2) | (y % step < 2)
        out = out * tone[..., None] * (1 - 0.3 * gap)[..., None]
        height = height - 1.5 * gap
    return maps(out, height, rough, strength=strength)


def shingles(rng, color, size):
    y, x = np.mgrid[:size, :size]
    rows = wide = size // 16
    row = y // rows
    col = ((x + (row % 2) * wide // 2) % size) // wide
    tone = rng.uniform(0.78, 1.15, (16, 16))[row, col]
    fall = (y % rows) / rows
    edge = ((x + (row % 2) * wide // 2) % wide < 1) | (y % rows < 2)
    out = rgb(color) * tone[..., None] * (1 - 0.35 * edge)[..., None]
    return maps(out, fall * 1.5 - edge * 1.0, 0.9, strength=0.5)
