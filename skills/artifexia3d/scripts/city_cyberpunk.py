"""The cyberpunk style of city.py: neon towers, sign boards with invented letters, holograms, a
central spire, wet streets and air traffic. In meters, +Y up.

Lamps, plaza and motion come from the steampunk style, which this one builds on.
"""

import io

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from scipy.spatial.transform import Rotation

import city
import city_materials as looks
import city_steampunk as base  # Shared helpers: lathe, tube, solid, panel, band and the moving parts.
import shapes
from art_scene import accessor, root, store

# Defaults of this style. Settings typed by the user always win.
PRESET = dict(
    seed=808, radius_m=520.0, block_m=86.0, avenues=6, organic=0.5, merge=0.14, avenue_m=25.0, street_m=11.0,
    sidewalk_m=3.5, core=0.46, max_height_m=290.0, parks=0.03, industry=0.2, trees=160, lit=0.5, glow=1.6,
    downtown_colors="#2A3038,#3A3440,#23303A", midtown_colors="#4A4450,#3C4A50,#54463F",
    house_colors="#5A4A42,#3F5258,#5C5560", industry_colors="#3E4244,#4A403C", extent_m=1100.0,
)
LOOP, KERB, UP = base.LOOP, city.KERB, np.array([0.0, 1.0, 0.0])
NEON = dict(magenta="#FF1F7D", cyan="#18DCFF", violet="#8A3DFF", amber="#FF9A1F", lime="#B6FF2E")
HUES = list(NEON)
GLOWS = {**{f"Neon {k}": (c, 4.0) for k, c in NEON.items()}, "Beacon": ("#FF2018", 7.0), "Head light": ("#DDF2FF", 7.0),
         "Tail light": ("#FF1A12", 6.0), "Street light": ("#BFE9FF", 6.0), "Engine": ("#3FB8FF", 6.0)}
VEILS = ("Smoke", "Hologram")
GROUND = ("Grass", "Land", "Sidewalks", "Paving", "Avenue road", "Street road", "Crosswalks", "Asphalt")


# Textures


def facade(rng, kind, color, lit, size):
    """Dark panels with 8 by 8 windows. Kinds: grid, slots, ribbon, hab and plant."""
    n, px = looks.CELLS, size // looks.CELLS
    y, x = np.mgrid[:size, :size]
    u, v, cell = (x % px + 0.5) / px, (y % px + 0.5) / px, (y // px, x // px)
    w, h = dict(grid=(0.84, 0.62), slots=(0.30, 0.86), ribbon=(1.0, 0.44), hab=(0.56, 0.46), plant=(0.7, 0.12))[kind]
    glass = (abs(u - 0.5) < w / 2) & (abs(v - 0.46) < h / 2)
    grime, fine = looks.noise(rng, size, 4, 18, 60), looks.noise(rng, size, 1, 3)
    streak = nd.gaussian_filter(rng.normal(size=(size, size)), (px * 0.5, 1.2), mode="wrap")
    streak /= streak.std()
    tone = rng.uniform(0.82, 1.16, (n, n))[cell] * (1 + 0.10 * grime + 0.03 * fine - 0.10 * np.clip(streak, 0, 2))
    seam = (x % px < 2) | (y % px < 2) | ((kind == "slots") & (x % (px // 2) < 1.5))
    wall, height = looks.rgb(color) * tone[..., None], -2.0 * seam - 2.5 * glass
    if kind in ("hab", "plant"):  # Cooling units and shutters.
        unit = (rng.random((n, n)) < 0.45)[cell] & (abs(u - 0.5) < 0.17) & (abs(v - 0.86) < 0.09)
        slat = unit & (y % 6 < 3)
        wall = np.where(unit[..., None], 0.42 - 0.16 * slat[..., None], wall)
        height = height + 4 * unit - 1.5 * slat
        rib = (x % (px // 10) < 3) & ~unit
        wall = wall * (1 - 0.18 * rib)[..., None]
        height = height + 1.0 * rib
    wall = wall * (1 - 0.45 * seam)[..., None]
    hue = np.array([[1, 0.66, 0.34], [0.80, 0.93, 1], [0.25, 0.85, 1], [1, 0.25, 0.62], [0.62, 0.38, 1], [1, 0.46, 0.12]])
    hue = hue[rng.choice(6, (n, n), p=[0.32, 0.28, 0.14, 0.09, 0.07, 0.10])]
    level, blind = rng.uniform(0.3, 1, (n, n)) * (rng.random((n, n)) < lit), rng.uniform(0, 0.5, (n, n))[cell]
    pane = np.where((rng.random((n, n)) < 0.5)[cell], 1.0, 0.72) * np.ones_like(u)
    out, light = np.where(glass[..., None], looks.rgb("#10161C") * pane[..., None], wall), None
    if lit > 0:
        open_ = glass & ((v - 0.46 + h / 2) / h > blind)
        mull = (x % (px // 4) < 1.5) & glass
        lamp = (hue * level[..., None])[cell] * (open_ * 1.0 + (glass & ~open_) * 0.3)[..., None] * (1 - 0.7 * mull)[..., None]
        halo = np.stack([nd.gaussian_filter(lamp[..., k], px * 0.10, mode="wrap") for k in range(3)], -1)
        light = lamp + np.where(glass[..., None], 0, halo * out * 2.4)
    return looks.maps(out, nd.gaussian_filter(height, 0.6, mode="wrap"), np.where(glass, 0.08, 0.5 + 0.08 * np.clip(grime, -1, 2)),
                      np.where(glass, 0.0, 0.0 if kind == "hab" else 0.55), 0.5, 1, light)


def glyph(rng, size):
    """Invent a letter from a few strokes. It belongs to no script."""
    y, x = (np.mgrid[:size, :size] + 0.5) / size
    ink, rail = np.zeros((size, size), bool), (0.18, 0.5, 0.82)
    for _ in range(int(rng.integers(3, 6))):
        kind, a, b = rng.integers(0, 4), rng.choice(rail), np.sort(rng.choice(rail, 2, replace=False))
        if kind == 0:
            ink |= (abs(y - a) < 0.055) & (x > b[0] - 0.05) & (x < b[1] + 0.05)
        elif kind == 1:
            ink |= (abs(x - a) < 0.055) & (y > b[0] - 0.05) & (y < b[1] + 0.05)
        elif kind == 2:
            ink |= abs(np.hypot(x - a, y - rng.choice(rail)) - 0.14) < 0.05
        else:
            ink |= (abs((x - 0.5) * rng.choice([-1, 1]) - (y - 0.5)) < 0.065) & (y > b[0]) & (y < b[1])
    return ink & (abs(x - 0.5) < 0.44) & (abs(y - 0.5) < 0.44)


def sign_hue(i):
    """Color of one of the 16 signs, known to the texture, the frames and the lit street."""
    return HUES[(i * 3 + i // 8) % 5]


def neon(mask, color, blur):
    """A bright tube in a colored haze."""
    core = nd.gaussian_filter(mask * 1.0, blur * 0.25)
    haze = nd.gaussian_filter(mask * 1.0, blur) * 1.1 + nd.gaussian_filter(mask * 1.0, blur * 3) * 0.6
    return color * np.clip(core + haze, 0, 1)[..., None] + np.clip(core * 1.3 - 0.55, 0, 1)[..., None] * 0.55


def sheet(light, lit):
    """Turn a picture of light into maps. By day it is dim paint."""
    dark = np.zeros(light.shape[:2])
    return looks.maps(light * (0.12 if lit else 0.55) + 0.025, dark, 0.25, light=light if lit else None)


def signs(rng, size, lit):
    """Sixteen upright signs, 8 across and 2 down."""
    out, w, h = np.zeros((size, size, 3)), size // 8, size // 2
    for i in range(16):
        one, color, g = np.zeros((h, w)), shapes.linear(NEON[sign_hue(i)]) ** 0.55, int(w * 0.72)
        for k in range(5 if i % 3 else 4):
            top = int(h * 0.05) + k * int(h * (0.185 if i % 3 else 0.235))
            one[top : top + g, (w - g) // 2 : (w - g) // 2 + g] = glyph(rng, g)
        y, x = np.mgrid[:h, :w]
        edge = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
        art = neon(one, color, w / 40)
        if i % 2:
            art += neon((abs(edge - w * 0.05) < w * 0.014) * 1.0, shapes.linear(NEON[HUES[(i + 2) % 5]]) ** 0.55, w / 60)
        if i % 5 == 3:  # A lit panel with dark letters.
            art = (color * 0.5 + 0.02) * (1 - 0.92 * nd.gaussian_filter(one, 1))[..., None]
        r, c = divmod(i, 8)
        out[r * h : r * h + h, c * w : c * w + w] = art.clip(0, 1)
    return sheet(out, lit)


def screens(rng, size, lit):
    """Sixteen abstract advertisements, 4 by 4."""
    out, c = np.zeros((size, size, 3)), size // 4
    y, x = (np.mgrid[:c, :c] + 0.5) / c
    for i in range(16):
        a, b, d = (shapes.linear(NEON[HUES[k]]) ** 0.6 for k in rng.permutation(5)[:3])
        mix = np.clip(y + 0.12 * np.sin(x * 9 + i), 0, 1)[..., None]
        art, kind = (a * mix * 0.75 + b * (1 - mix) * 0.35), i % 6
        r = np.hypot(x - 0.5, y - 0.46)
        if kind == 0:  # A striped sun.
            hot = (r < 0.30) & ((y < 0.46) | (np.sin(y * 95) > -0.2))
        elif kind == 1:
            hot = abs(np.sin(r * 42)) > 0.82
        elif kind == 2:
            hot = abs(y - 0.5 - 0.16 * np.sin(x * 11 + i) * np.sin(x * 3)) < 0.022
        elif kind == 3:
            hot = y > 1 - rng.uniform(0.15, 0.85, 12)[(x * 12).astype(int)]
            hot &= (x * 12) % 1 < 0.72
        elif kind == 4:  # An eye.
            hot = (abs(abs(y - 0.46) + 0.9 * (x - 0.5) ** 2 - 0.20) < 0.018) | (abs(r - 0.10) < 0.022) | (r < 0.04)
        else:
            hot = ((x * 9 + y * 9).astype(int) + (x * 9 - y * 9 + 20).astype(int)) % 3 == 0
        art = np.where(hot[..., None], d * 0.9 + 0.15, art)
        for k in range(4):
            g = c // 7
            art[int(c * 0.80) : int(c * 0.80) + g, int(c * (0.13 + 0.19 * k)) : int(c * (0.13 + 0.19 * k)) + g][glyph(rng, g)] = 1
        art = art * (0.86 + 0.14 * (np.mgrid[:c, :c][0] % 4 < 2))[..., None]
        rim = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y)) < 0.012
        r0, c0 = divmod(i, 4)
        out[r0 * c : r0 * c + c, c0 * c : c0 * c + c] = np.where(rim[..., None], 0, art.clip(0, 1))
    return sheet(out, lit)


def wet(im, rng, size):
    """Leave puddles on a street."""
    orm = np.asarray(im["orm"]) / 255
    pool = np.clip(looks.noise(rng, size, size / 48, size / 20) * 0.55 + 0.28, 0, 1)
    orm[..., 1] = orm[..., 1] * (1 - pool) * 0.78 + 0.14 * pool + 0.02
    flat = np.asarray(im["normal"]) / 255 * (1 - pool[..., None]) + np.array([0.5, 0.5, 1]) * pool[..., None]
    dark = np.asarray(im["color"]) / 255 * (0.62 - 0.22 * pool)[..., None]
    return {**im, "orm": looks.picture(orm), "normal": looks.picture(flat), "color": looks.picture(dark)}


def embed(doc, data, image):
    """Store an RGBA picture as PNG. Textures repeat, so scan lines can."""
    f = io.BytesIO()
    image.save(f, "PNG", optimize=True)
    data.extend(bytes(-len(data) % 4))
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(f.getvalue())))
    data.extend(f.getvalue())
    doc["images"].append(dict(bufferView=len(doc["bufferViews"]) - 1, mimeType="image/png"))
    if shapes.SAMPLERS[1] not in doc["samplers"]:
        doc["samplers"].append(shapes.SAMPLERS[1])
    doc["textures"].append(dict(sampler=doc["samplers"].index(shapes.SAMPLERS[1]), source=len(doc["images"]) - 1))
    return dict(index=len(doc["textures"]) - 1)


# Meshes


def board(m, owner, look, center, out, w, h, cell, grid):
    """One flat sign that faces `out` ([x, z]) and shows one cell of a picture sheet."""
    n = np.array([out[0], 0.0, out[1]])
    a, b = np.cross(UP, n) * w / 2, UP * h / 2
    i, j = cell % grid[0], cell // grid[0]
    u0, u1, v0, v1 = (i + 0.02) / grid[0], (i + 0.98) / grid[0], (j + 0.01) / grid[1], (j + 0.99) / grid[1]
    c = np.asarray(center, float)
    base.panel(m, owner, look, [c - a - b, c + a - b, c + a + b, c - a + b], n, [[u0, v1], [u1, v1], [u1, v0], [u0, v0]])


class Path:
    """A closed path over the ground, measured along its real length."""

    def __init__(self, points, smooth=0.0):
        p = np.asarray(points, float)
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))]
        t = np.linspace(0, far[-1], 4000, endpoint=False)
        p = np.stack([np.interp(t, far, np.r_[c, c[:1]]) for c in p.T], 1)
        if smooth:
            p = nd.gaussian_filter1d(p, smooth / (far[-1] / 4000), axis=0, mode="wrap")
        self.p = np.vstack([p, p[:1]])
        self.far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        self.lap = self.far[-1]

    def at(self, s, off=0.0):
        def read(t):
            return np.stack([np.interp(t % self.lap, self.far, c) for c in self.p.T], -1)
        d = read(s + 2) - read(s - 2)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return read(s) + off * np.stack([-d[..., 1], d[..., 0]], -1), d


class Style(base.Style):
    """Everything that city.py asks a style for. Lamps, plaza and motion come from the steampunk style."""

    def __init__(self, s, plan, lots, dice):
        super().__init__(s, plan, lots, dice)
        self.facts, self.railway = dict(style="cyberpunk"), False
        self.shine, self.tops = [], []  # Colored light on the street, and roofs for the air traffic.

    # Materials

    def paint(self, name, walls, rng):
        s, lit, half = self.s, self.s["lit"], max(256, self.s["texture"] // 2)
        if name in GLOWS or name in VEILS:
            return None
        if name in walls:
            i = int(name.split()[-1]) - 1
            kind = dict(Downtown=("grid", "slots", "ribbon")[i % 3], Midtown=("hab", "ribbon", "hab")[i % 3], Residential="hab",
                        Industrial="plant")[name.split()[0]]
            return facade(rng, kind, walls[name][1], lit, s["texture"])
        ground, lanes = looks.ground, max(1, round((s["avenue_m"] / 2 - 2.2) / 3.4))
        return {
            "Shopfronts": lambda: self.shops(rng, lit, s["texture"]),
            "Avenue road": lambda: wet(looks.road(rng, lanes, half), rng, half),
            "Street road": lambda: wet(looks.road(rng, 1, half), rng, half),
            "Crosswalks": lambda: wet(looks.crosswalk(rng, 256), rng, 256),
            "Asphalt": lambda: wet(ground(rng, "#4D4D4F", 0.07, 0.88, half), rng, half),
            "Sidewalks": lambda: wet(ground(rng, "#6C6E74", 0.05, 0.8, half, 4), rng, half),
            "Paving": lambda: wet(ground(rng, "#5E6068", 0.05, 0.8, half, 8), rng, half),
            "Grass": lambda: wet(ground(rng, "#4A4C52", 0.07, 0.85, half, 6), rng, half),
            "Land": lambda: ground(rng, "#26272C", 0.12, 0.97, half),
            "Flat roofs": lambda: ground(rng, "#34363B", 0.07, 0.8, half, 4),
            "Shingles": lambda: looks.shingles(rng, "#303238", half),
            "Leaves 1": lambda: ground(rng, "#2C4A38", 0.25, 0.9, 256, strength=2),
            "Leaves 2": lambda: ground(rng, "#34564A", 0.25, 0.9, 256, strength=2),
            "Bark": lambda: ground(rng, "#3A322E", 0.2, 0.95, 256),
            "Metal": lambda: base.plates(rng, "#50565E", 0.42, "#3A3230"),
            "Chrome": lambda: base.plates(rng, "#A9B2BC", 0.22, "#6A727C", 256, 2),
            "Hull": lambda: base.plates(rng, "#5B6370", 0.3, "#3C3F4A", 256, 2),
            "Spire facade": lambda: facade(rng, "slots", "#2B323C", min(1, lit * 1.3), s["texture"]),
            "Signs": lambda: signs(rng, max(512, s["texture"]), lit),
            "Screens": lambda: screens(rng, max(512, s["texture"]), lit),
        }[name]()

    def shops(self, rng, lit, size):
        """Street stalls: lit counters under signs in invented letters."""
        im = looks.shopfront(rng, lit, size)
        y, x = np.mgrid[:size, :size] / size
        light, w = np.zeros((size, size, 3)), size // 8
        for i in range(8):
            color = shapes.linear(NEON[HUES[int(rng.integers(5))]]) ** 0.6
            part, g = np.zeros((size, w)), int(w * 0.28)
            for k in range(3):
                part[int(size * 0.05) : int(size * 0.05) + g, int(w * (0.08 + 0.3 * k)) : int(w * (0.08 + 0.3 * k)) + g] = glyph(rng, g)
            light[:, i * w : i * w + w] += neon(part, color, w / 45)
            inside = (x[:, i * w : i * w + w] * 8 % 1 > 0.06) & (x[:, i * w : i * w + w] * 8 % 1 < 0.94) & (y[:, :w] > 0.36) & (y[:, :w] < 0.88)
            tint = color * 0.5 + np.array([1, 0.8, 0.6]) * 0.35 if i % 3 else np.array([1, 0.72, 0.42]) * 0.8
            goods = 0.45 + 0.55 * (np.sin(x[:, i * w : i * w + w] * 8 * 40 + i) * np.sin(y[:, :w] * 70) > 0)
            light[:, i * w : i * w + w] += (inside * goods * (1.2 - y[:, :w]))[..., None] * tint * 0.75
            strip = abs(y[:, :w] - 0.335) < 0.008
            light[:, i * w : i * w + w] += strip[..., None] * color
        dark = np.asarray(im["color"]) / 255 * 0.35
        return {**im, "color": looks.picture(dark if lit else dark + 0.4 * light), "light": looks.picture(light) if lit else None}

    def strength(self, look):
        return self.s["glow"] * {"Signs": 1.7, "Screens": 0.95, "Shopfronts": 1.1, "Spire facade": 1.1}.get(look, 0.9)

    def dress(self, doc, data, look, material):
        pbr = material["pbrMetallicRoughness"]
        pbr["metallicFactor"] = 0.0
        if look in GLOWS:
            color, bright = GLOWS[look]
            rgb = shapes.linear(color)
            pbr.update(baseColorFactor=[*([0.0] * 3 if self.on else (rgb * 0.45).tolist()), 1.0], roughnessFactor=0.3)
            if self.on:
                shapes.emit(doc, material, rgb, bright * self.s["glow"] / PRESET["glow"])
            return
        if look == "Smoke":
            super().dress(doc, data, look, material)
            return
        material.update(alphaMode="BLEND", doubleSided=True, extras=dict(passable=True))
        y, x = np.mgrid[:256, :64]
        line = 0.5 + 0.5 * np.sin(y / 256 * 2 * np.pi * 32)
        alpha = 0.10 + 0.34 * line**3 + 0.35 * ((x % 32 < 1.5) | (y % 64 < 2))
        rgb = np.ones((256, 64, 3)) * [0.25, 0.85, 1.0]
        pbr["baseColorTexture"] = embed(doc, data, Image.fromarray((np.dstack([rgb, alpha]) * 255).astype(np.uint8), "RGBA"))
        if self.on:
            shapes.emit(doc, material, [1, 1, 1], 1.1 * self.s["glow"] / PRESET["glow"])
            material["emissiveTexture"] = dict(pbr["baseColorTexture"])

    # Buildings

    def line(self, m, owner, p, y, hue, tall=0.35, out=0.12):
        """A neon strip around a building. Keep it below the roof, because its top is closed."""
        base.band(m, owner, "Neon " + hue, p, out, y, y + tall)

    def blade(self, m, owner, lot, x, z, low, h, w, rng):
        """A sign that stands out from the front, readable from both sides."""
        i = int(rng.integers(16))
        c = lot.center + x * lot.side + (z + 0.35 + w / 2) * lot.face
        for side in (-1, 1):
            p = c + side * 0.16 * lot.side
            board(m, owner, "Signs", (p[0], low + h / 2, p[1]), side * lot.side, w, h, i, (8, 2))
        y = low + h / 2
        frame = city.Lot(c, lot.face, 0.3, w + 0.16)
        city.crate(m, owner, "Metal", frame.quad, low - 0.1, low, 4.0)
        city.crate(m, owner, "Metal", frame.quad, low + h, low + h + 0.12, 4.0)
        for k in (-0.35, 0.35):
            q = lot.center + x * lot.side + (z + 0.2) * lot.face
            city.crate(m, owner, "Metal", city.Lot(q, lot.face, 0.14, 0.5).quad, y + k * h, y + k * h + 0.14, 4.0)
        if low < 45:
            self.shine.append((c, sign_hue(i), 1.5 * min(1, 14 / low) * np.sqrt(h * w) / 5))

    def screen(self, m, owner, lot, z, y, w, h, rng):
        """A large picture wall on the front."""
        c = lot.center + (z + 0.3) * lot.face
        city.crate(m, owner, "Metal", city.Lot(lot.center + (z + 0.14) * lot.face, lot.face, w + 0.5, 0.3).quad, y - h / 2 - 0.25, y + h / 2 + 0.25, 4.0)
        board(m, owner, "Screens", (c[0], y, c[1]), lot.face, w, h, int(rng.integers(16)), (4, 4))
        if y < 60:
            self.shine.append((c + 3 * lot.face, HUES[int(rng.integers(5))], 1.6 * min(1, 18 / y)))

    def roof(self, m, owner, lot, w, d, y, rng, mast=0.5):
        """Parapet, cooling units, ducts and masts. Return the height of the tip."""
        p, top = lot.box(w, d), y + 1.2
        city.flat_roof(m, owner, p, y, 1.2)
        for _ in range(int(rng.integers(2, 5))):
            a, b = rng.uniform(0.14, 0.34, 2) * (w, d)
            i, j = rng.uniform(-0.3, 0.3, 2) * (w, d)
            city.crate(m, owner, "Metal", lot.box(a, b, i, j), y, y + rng.uniform(1.5, 4.0), 4.0)
        if rng.random() < mast:
            c = lot.center + rng.uniform(-0.3, 0.3) * w * lot.side + rng.uniform(-0.3, 0.3) * d * lot.face
            top = y + rng.uniform(8, 22)
            base.lathe(m, owner, "Metal", *c, [(0.35, y), (0.22, y + 4), (0.08, top), (0, top)], 5)
            base.lathe(m, owner, "Beacon", *c, [(0, top - 0.1), (0.3, top + 0.25), (0, top + 0.6)], 5)
        return top

    def erect(self, m, owner, kind, wall, lot, bays, floors, rng):
        height = self.raise_up(m, owner, kind, wall, lot, bays, floors, rng)
        self.tallest = max(self.tallest, height)
        self.tops.append((*lot.center, height + KERB))
        return height

    def raise_up(self, m, owner, kind, wall, lot, bays, floors, rng):
        plan = city.PLANS[kind]
        bay, floor, n = plan["bay"], plan["floor"], looks.CELLS
        w, d, y = bays[0] * bay, bays[1] * bay, KERB
        hue, other = rng.choice(HUES, 2, replace=False)

        def shaft(p, low, count):
            m.wall(owner, wall, p, low, low + count * floor, (n * bay, n * floor), rng.integers(0, n, 2) / n)
            return low + count * floor

        def edges(p, low, high, color, r=0.13):
            """Light lines up the corners."""
            for q in p:
                base.lathe(m, owner, "Neon " + color, *q, [(r, low), (r, high)], 4)

        if kind == "Residential":  # Stacked cabins that do not quite line up.
            count = int(rng.integers(3, 8))
            for k in range(count):
                i, j = rng.uniform(-0.45, 0.45, 2) if k else (0, 0)
                p = lot.box(w, d, i, j)
                low = y + k * (floor + 0.15)
                shaft(p, low, 1)
                base.band(m, owner, "Metal", p, 0.12 + 0.35 * (k % 2), low + floor, low + floor + 0.15)
            top = y + count * (floor + 0.15)
            if rng.random() < 0.3:
                self.line(m, owner, lot.box(w, d), top - 0.45, hue, 0.2, 0.55)
            if rng.random() < 0.35 and count > 3:
                self.blade(m, owner, lot, rng.uniform(-0.35, 0.35) * w, d / 2 + 0.3, y + 4, rng.uniform(4, 7), 1.3, rng)
            for _ in range(int(rng.integers(1, 3))):  # Water tanks and dishes.
                c = lot.center + rng.uniform(-0.3, 0.3) * w * lot.side + rng.uniform(-0.3, 0.3) * d * lot.face
                base.lathe(m, owner, "Metal", *c, [(0.9, top), (0.9, top + 1.6), (0, top + 2.0)], 9)
            return top + 2 - y

        if kind == "Industrial":
            top = shaft(lot.quad, y, floors + int(rng.integers(0, 3)))
            city.flat_roof(m, owner, lot.quad, top)
            self.line(m, owner, lot.quad, top - 1.2, "amber" if rng.random() < 0.6 else hue, 0.25)
            for k in range(int(rng.integers(1, 4))):  # Cooling towers.
                c, r = lot.center + (k - 1) * w * 0.3 * lot.side, min(d * 0.24, w * 0.13, 6)
                h = rng.uniform(10, 24)
                base.lathe(m, owner, "Metal", *c, [(r, top), (r * 0.72, top + h * 0.7), (r * 0.8, top + h), (r * 0.7, top + h), (r * 0.66, top + h - 1)], 18)
                base.lathe(m, owner, "Neon amber", *c, [(r * 0.66, top + h - 1), (0, top + h - 1)], 18)
                self.smoke.append((c[0], top + h - 1, c[1], r * 0.6, bool(rng.random() < 0.4)))
            for k in range(3):
                z = d / 2 + 0.6 + k * 0.9
                base.tube(m, owner, "Chrome", [(*(c := lot.center + t * w * lot.side + z * lot.face)[:1], y + 2.5 + k, c[1]) for t in np.linspace(-0.45, 0.45, 4)], 0.35, 8)
            self.glow.append((lot, 0.5))
            return top + 24 - y

        top = y + city.SHOP
        m.wall(owner, "Shopfronts", lot.quad, y, top, (n * bay, city.SHOP), (rng.integers(0, 8) / 8, 1.0))
        base.band(m, owner, "Metal", lot.quad, 0.9, top, top + 0.3)
        self.glow.append((lot, 1.0))

        if kind == "Midtown":
            count = int(floors * rng.uniform(1.5, 3.2)) + 2
            top = shaft(lot.quad, top + 0.3, count)
            for q in rng.uniform(0.2, 0.9, int(rng.integers(1, 3))):
                base.band(m, owner, "Metal", lot.quad, 0.7, y + q * top, y + q * top + 0.5)
            if rng.random() < 0.6:
                self.line(m, owner, lot.quad, top - 0.5, hue)
            for _ in range(int(rng.integers(1, 4))):
                h = rng.uniform(6, min(20, max(7, top * 0.5)))
                self.blade(m, owner, lot, rng.uniform(-0.45, 0.45) * w, d / 2, y + rng.uniform(6.5, max(7, top - h - 4)), h, h / 4, rng)
            if rng.random() < 0.3:
                size = min(w * 0.7, 11)
                self.screen(m, owner, lot, d / 2, y + 8 + size / 2, size, size, rng)
            for side in rng.permutation([-0.48, 0.48])[: int(rng.integers(0, 3))]:  # Drain pipes at the corners.
                c = lot.center + side * w * lot.side + (d / 2 + 0.3) * lot.face
                base.lathe(m, owner, "Metal", *c, [(0.28, y + 5), (0.28, top + 1)], 6)
            return self.roof(m, owner, lot, w, d, top, rng, 0.35) - y

        shape = rng.choice(["slab", "offset", "twin", "round"], p=[0.34, 0.34, 0.16, 0.16]) if floors > 10 else "slab"
        top += 0.3
        if shape in ("twin", "round"):
            top = shaft(lot.quad, top, 3)
            m.flat(owner, "Flat roofs", lot.quad, top, 8.0, city.fan(4))
            self.line(m, owner, lot.quad, top - 0.4, hue)
            rest = max(5, floors - 4)
        if shape == "slab" or shape == "offset":
            done, cuts = 0, [1.0] if floors < 12 else [0.45, 0.78, 1.0] if floors > 30 else [0.6, 1.0]
            i = j = 0.0
            for share in cuts:
                count = max(1, round(floors * share) - done)
                p = lot.box(w, d, i, j)
                low, top, done = top, shaft(p, top, count), done + count
                if rng.random() < 0.6:
                    edges(p, low, top, other)
                if share < 1:
                    city.flat_roof(m, owner, p, top, 1.0)
                    self.line(m, owner, p, top - 0.5, hue)
                    take = bay if min(w, d) / bay > 4 else 0
                    if shape == "offset":  # The next part slides to one corner.
                        i, j = i + rng.choice([-1, 1]) * take / 2, j + rng.choice([-1, 1]) * take / 2
                    w, d = w - take, d - take
            spot = city.Lot(lot.center + i * lot.side + j * lot.face, lot.face, w, d)
            self.line(m, owner, spot.quad, top - 0.6, hue, 0.45)
            tip = self.roof(m, owner, spot, w, d, top, rng, 0.75)
        elif shape == "twin":
            half = max(3, (bays[0] - 1) // 2) * bay
            gap, tips, low = w - 2 * half, [], top
            for side in (-1, 1):
                x = side * (w - half) / 2
                part = city.Lot(lot.center + x * lot.side, lot.face, half, d - bay)
                high = shaft(part.quad, low, max(4, rest - (side > 0) * int(rng.integers(2, 8))))
                edges(part.quad, low, high, hue if side < 0 else other)
                tips.append((high, self.roof(m, owner, part, half, d - bay, high, rng, 0.6)))
            for q in np.arange(0.3, 0.95, 0.22):  # Bridges between the towers.
                h = low + q * (min(t[0] for t in tips) - low)
                if gap > 1:
                    p = lot.box(gap, 3.2)
                    base.band(m, owner, "Metal", p, 0.01, h, h + 3.2)
                    self.line(m, owner, p, h + 0.2, "cyan", 0.2, 0.05)
            tip = max(t[1] for t in tips)
        else:
            sides = int(np.pi / np.arcsin(min(1, bay / min(w, d))))
            r, a = bay / 2 / np.sin(np.pi / sides), np.arange(sides) / sides * 2 * np.pi
            p, low = lot.shape(np.stack([r * np.cos(a), r * np.sin(a)], 1)), top
            top = shaft(p, top, rest)
            for h in np.linspace(low, top - 1, max(3, rest // 7))[1:]:
                self.line(m, owner, p, h, hue, 0.4, 0.25)
            tip = self.roof(m, owner, lot, r * 1.35, r * 1.35, top, rng, 0.8)
            m.flat(owner, "Flat roofs", p, top + 0.02, 8.0, city.fan(len(p)))
            return tip - y
        front = lot.deep / 2
        for _ in range(int(rng.integers(1, 4))):
            h = rng.uniform(10, 30) if floors > 10 else rng.uniform(6, 12)
            high = max(8, (top - y) * (0.4 if shape != "twin" else 0.1) - h)
            self.blade(m, owner, lot, rng.uniform(-0.45, 0.45) * lot.wide, front, y + rng.uniform(7, high + 1), h, h / 4 if h < 14 else 3.5, rng)
        if shape != "twin" and floors > 9 and rng.random() < 0.55:
            size = min(lot.wide * 0.75, 20)
            self.screen(m, owner, lot, front, y + 9 + size / 2 + rng.uniform(0, 10), size, size, rng)
        return tip - y

    # Between the buildings

    def furnish(self, m):
        """Street lights and steam."""
        y = KERB
        for k, (x, z) in enumerate(self.lamps):
            base.lathe(m, "Street lights", "Metal", x, z, [(0.16, y), (0.09, y + 1), (0.07, y + 6.2)], 5)
            look = "Street light" if k % 4 else "Neon " + HUES[k // 4 % 5]
            base.lathe(m, "Street lights", look, x, z, [(0.07, y + 4.4), (0.17, y + 4.5), (0.17, y + 6.3), (0, y + 6.4)], 6)
            if self.rng.random() < 0.05:
                self.smoke.append((x + 1.0, 0.05, z + 1.0, 0.3, False))
        wind, t = np.array([0.5, 0.0, -0.86]), np.linspace(0, 1, 15)
        for x, y, z, r, big in self.smoke:
            long = self.rng.uniform(45, 75) if big else self.rng.uniform(9, 18)
            rise, drift = long * (1 - np.exp(-t * 1.9)) * 0.62, long * 0.6 * t**1.6
            p = np.stack([x + wind[0] * drift, y + rise, z + wind[2] * drift], 1)
            base.plume(m, "Steam", p, r + long * 0.2 * t**0.8, [-wind[2], 0, wind[0]])

    # Moving parts

    def take(self, made):
        """Turn finished meshes into templates. Each becomes one mesh, so a copy is one node."""
        doc, self.stock, self.spare = self.doc, {}, []
        self.unroot([i for nodes in made.values() for i in nodes])
        for name, nodes in made.items():
            first = doc["nodes"][nodes[0]]["mesh"]
            for i in nodes[1:]:
                doc["meshes"][first]["primitives"] += doc["meshes"][doc["nodes"][i]["mesh"]]["primitives"]
            doc["meshes"][first]["name"] = name
            self.stock[name] = first
        gone = sorted({doc["nodes"][i]["mesh"] for nodes in made.values() for i in nodes[1:]})
        keep = [i for i in range(len(doc["meshes"])) if i not in gone]
        new = {old: k for k, old in enumerate(keep)}
        doc["meshes"] = [doc["meshes"][i] for i in keep]
        self.spare = [i for nodes in made.values() for i in nodes]
        for i in self.spare:
            doc["nodes"][i] = dict(name="Template")
        for node in doc["nodes"]:
            if "mesh" in node:
                node["mesh"] = new[node["mesh"]]
        self.stock = {k: new[v] for k, v in self.stock.items()}

    def complete(self, doc, data, write):
        self.doc, self.data, self.clip = doc, data, dict(name="Cyberpunk city", samplers=[], channels=[])
        m = city.Meshes()
        self.model_movers(m)
        height = self.spire(write, m)
        cars = self.traffic()
        self.barges()
        self.whale(height)
        self.lenses(height)
        for i in self.spare:
            doc["nodes"][i] = dict(name="Template")
        if self.clip["channels"]:
            doc["animations"] = [self.clip]
        if self.on:
            self.bake()
        self.facts.update(signs=len(self.shine), air_cars=cars, tallest_m=round(max(height, self.tallest), 1))

    def spire(self, write, movers):
        """An arcology on the plaza, with turning rings. Return its height."""
        m, name, k = city.Meshes(), "Spire body", self.scale
        h = max(1.22 * self.tallest, 160.0) / k  # Above every roof, whatever the scale of the plaza.
        curve = [(15, 0), (13, 0.05), (9.5, 0.16), (7.6, 0.34), (7.0, 0.55), (7.8, 0.74), (10.5, 0.83), (10.5, 0.87), (6.0, 0.905)]
        body = [(r, KERB + q * h) for r, q in curve]
        base.lathe(m, name, "Spire facade", 0, 0, body, 24, 25.6)
        base.lathe(m, name, "Metal", 0, 0, [(6.0, body[-1][1]), (3.0, h * 0.93), (0.5, h * 0.95), (0.12, h - 1), (0, h - 1)], 12)
        base.lathe(m, name, "Beacon", 0, 0, [(0, h - 1.2), (0.7, h - 0.5), (0, h + 0.2)], 8)
        r, y = np.array(body).T
        for a in np.arange(6) * np.pi / 3:  # Light lines from the plaza to the crown.
            t = np.linspace(y[0], y[-1], 40)
            q = np.interp(t, y, r) + 0.12
            base.tube(m, name, "Neon cyan" if round(a * 3 / np.pi) % 2 else "Neon magenta", np.stack([q * np.cos(a), t, q * np.sin(a)], 1), 0.2, 5)
        for q, hue in ((0.16, "magenta"), (0.34, "violet"), (0.55, "cyan"), (0.74, "violet"), (0.85, "magenta")):
            base.hoop(m, name, "Neon " + hue, 0, 0, np.interp(KERB + q * h, y, r), KERB + q * h, 0.35, 0.35, 24)
        for a in np.arange(3) * 2 * np.pi / 3 + 0.5:  # Picture walls around the crown.
            out = np.array([np.cos(a), np.sin(a)])
            p = out * 12.2
            board(m, name, "Screens", (p[0], KERB + 0.79 * h, p[1]), out, 13, 13, int(a * 7) % 16, (4, 4))
            board(m, name, "Metal", (p[0] * 0.99, KERB + 0.79 * h, p[1] * 0.99), -out, 13.4, 13.4, 0, (4, 4))
        parts = write(m)[name]
        self.take(write(movers))
        for q, size, turns in ((0.16, 1.0, 2), (0.55, 0.82, -3), (0.93, 0.62, 4)):
            ring = self.node(name=f"Spire ring {turns}", mesh=self.stock["Halo"], translation=[0, KERB + q * h, 0], scale=[size] * 3)
            self.spin(ring, UP, turns)
            parts.append(ring)
        self.unroot([i for i in parts if i in self.doc["scenes"][0]["nodes"]])
        root(self.doc, dict(name="Spire", translation=[float(self.center[0]), 0.0, float(self.center[1])], scale=[k] * 3, children=parts))
        return h * k

    def model_movers(self, m):
        o, a = "Halo", np.linspace(0, 2 * np.pi, 49)
        for r, look, q in ((20, "Chrome", 0.5), (20.9, "Neon cyan", 0.2), (19.1, "Neon magenta", 0.2)):
            base.tube(m, o, look, np.stack([r * np.cos(a), 0 * a, r * np.sin(a)], 1), q, 6)
        i = np.arange(48)
        for lo, hi in ((0.8, 4.6),):  # A curtain of light that hangs on the ring.
            p = np.vstack([np.stack([20 * np.cos(a), np.full(49, y), 20 * np.sin(a)], 1) for y in (lo, hi)])
            m.put(o, "Hologram", p, np.tile(np.stack([np.cos(a), 0 * a, np.sin(a)], 1), (2, 1)),
                  np.vstack([np.column_stack([a * 4, np.full(49, v)]) for v in (0, 0.4)]),
                  np.vstack([np.stack([i, i + 49, i + 1], 1), np.stack([i + 1, i + 49, i + 50], 1)]))

        o = "Air car"  # Nose at -Z.
        base.loft(m, o, "Hull", [(-2.5, 0, 0.55, 0.55, 0.16, 3), (-1.6, 0, 0.62, 0.95, 0.32, 3.5), (0.6, 0, 0.7, 1.05, 0.42, 3.5), (2.3, 0, 0.72, 0.85, 0.36, 3)], 14)
        base.loft(m, o, "Chrome", [(-1.3, 0, 0.95, 0.5, 0.1, 2.5), (-0.3, 0, 1.15, 0.7, 0.32, 2.8), (1.2, 0, 1.1, 0.6, 0.26, 2.8)], 10)
        for s in (-1, 1):
            base.box(m, o, "Head light", s * 0.5 - 0.2, s * 0.5 + 0.2, 0.52, 0.68, -2.56, -2.3)
            base.box(m, o, "Tail light", s * 0.5 - 0.28, s * 0.5 + 0.28, 0.68, 0.84, 2.2, 2.38)
            for z in (-1.3, 1.5):
                base.lathe(m, o, "Engine", s * 1.0, z, [(0, 0.16), (0.34, 0.16), (0.34, 0.3)], 8)
                base.lathe(m, o, "Hull", s * 1.0, z, [(0.34, 0.3), (0.42, 0.3), (0.42, 0.62), (0, 0.62)], 8)

        o = "Ad barge"
        base.box(m, o, "Metal", -4, 4, -3, 3, -17, 17)
        base.loft(m, o, "Metal", [(-24, 0, 0, 0.6, 0.6, 3), (-17, 0, 0, 4, 3, 5)], 14)
        for s in (-1, 1):
            for z in (-11, 0, 11):
                board(m, o, "Screens", (s * 4.15, 0, z), np.array([float(s), 0.0]), 10.4, 10.4, int(z + 11 + 2 * s) % 16, (4, 4))
                board(m, o, "Metal", (s * 4.05, 0, z), np.array([float(-s), 0.0]), 10.8, 10.8, 0, (4, 4))
            for z in (-15, 15):
                base.lathe(m, o, "Chrome", s * 6.4, z, [(0, -1.5), (2.2, -1.5), (2.5, 0), (2.2, 1.0), (1.2, 1.3), (0, 1.3)], 14)
                base.lathe(m, o, "Engine", s * 6.4, z, [(0, -1.55), (1.9, -1.55), (1.9, -1.4)], 14)
            base.tube(m, o, "Neon magenta", [(s * 4.1, 5.6, -16.5), (s * 4.1, 5.6, 0), (s * 4.1, 5.6, 16.5)], 0.16, 5)
        base.lathe(m, o, "Beacon", 0, 15, [(0, 3), (0.5, 3.5), (0, 4)], 6)

        o = "Hologram whale"  # Nose at -Z, 60 m long.
        skins = [(-30, 0.2, 1.2, 1.0), (-28.5, 0.3, 3.6, 2.6), (-24, 0.5, 6.0, 4.6), (-16, 0.4, 7.4, 6.2), (-7, 0.3, 7.6, 6.6),
                 (2, 0.6, 6.6, 5.9), (10, 1.3, 4.9, 4.6), (17, 2.4, 3.1, 3.2), (23, 3.8, 1.7, 2.0), (28, 5.2, 0.9, 1.0), (31, 6.0, 0.4, 0.4)]
        base.solid(m, o, "Hologram", shapes.loft([(z, 0, y, w, h, 2.2) for z, y, w, h in skins], 20), 8.0, 60)
        for s in (-1, 1):  # Flippers and flukes.
            base.solid(m, o, "Hologram", shapes.blade([(s * 5.5, -2.5, -15, 7.5, 0.7), (s * 11, -6.5, -10, 5.5, 0.5), (s * 16, -9, -3, 2.0, 0.2)], "y"), 8.0, 60)
            base.solid(m, o, "Hologram", shapes.blade([(s * 0.2, 5.8, 26.5, 7, 0.5), (s * 5.5, 6.6, 29, 5.5, 0.4), (s * 11, 7.6, 35, 1.8, 0.15)], "y"), 8.0, 60)
            base.lathe(m, o, "Neon cyan", s * 7.1, -18, [(0, -1.5), (0.45, -1.05), (0, -0.6)], 6)

    def clear(self, path, width):
        """Return the height of the highest roof near a path."""
        tops, p = np.array(self.tops or [(1e6, 1e6, 0)]), path.p[::20]
        near = (np.linalg.norm(tops[:, None, :2] - p[None], axis=-1) < width).any(1)
        return float(tops[near, 2].max()) if near.any() else 0.0

    def run(self, name, kind, path, y, off, count, speed, wave=0.0, size=1.0):
        """Send equal things around a path. Each ends where the next one began."""
        keys, gap = np.linspace(0, LOOP, 161), path.lap / count
        ahead = max(1, round(abs(speed) * LOOP / gap)) * gap * np.sign(speed)
        for i in range(count):
            s = i * gap + keys / LOOP * ahead
            p, d = path.at(s, off)
            d = d * np.sign(speed)
            h = y + wave * np.sin(2 * np.pi * s / path.lap * max(1, round(path.lap / 260)))
            node = root(self.doc, dict(name=f"{name} {i + 1:02d}", mesh=self.stock[kind], scale=[size] * 3))
            self.move(node, "translation", keys, np.column_stack([p[:, 0], h, p[:, 1]]))
            self.move(node, "rotation", keys, [base.turn(UP, np.arctan2(-x, -z)) for x, z in d])
        return count

    def traffic(self):
        """Lanes of air cars over the boulevards, and circuits along two avenues."""
        plan, a, cars = self.plan, np.linspace(0, 2 * np.pi, 800, endpoint=False), 0
        lane = min(4.5, self.s["avenue_m"] / 2 - 4)
        ring = Path(self.track[:-1])
        busy = max(4, int(ring.lap / 110))
        for k, (y, off, speed) in enumerate(((17, lane, 24), (24, -lane, -28), (36, lane, 32), (47, -lane, -36))):
            cars += self.run(f"Air car {'ABCD'[k]}", "Air car", ring, y, off, busy, speed, 1.0)
        rings = sorted(plan.boulevards)
        spokes = sorted(p[0] for p in plan.spokes if p[2])
        if len(rings) > 1:
            lo, hi = plan.radii[rings[0]], plan.radii[rings[1]]
            for k in range(min(3, len(spokes) // 2)):  # Out one avenue, around, and back in on the next.
                b, e = spokes[2 * k], spokes[2 * k + 1]
                r, t = np.linspace(lo, hi, 120), np.linspace(b, e, 160)
                loop = [plan.place(r, b), plan.place(hi, t), plan.place(r[::-1], e), plan.place(lo, t[::-1])]
                path = Path(np.vstack(loop), 7.0)
                cars += self.run(f"Air car {'EFG'[k]}", "Air car", path, 21 + 9 * k, 0, max(4, int(path.lap / 120)), 26, 1.0)
        return cars

    def barges(self):
        """Slow barges with picture walls, above the roofs of the outer city."""
        a, R = np.linspace(0, 2 * np.pi, 600, endpoint=False), self.s["radius_m"]
        for k, (r, way) in enumerate(((0.62, 1), (0.84, -1))):
            path = Path(self.center + r * R * np.stack([np.cos(a), np.sin(a)], 1))
            self.run(f"Ad barge {k + 1}", "Ad barge", path, self.clear(path, 40) + 24, 0, 2, way * 13)

    def whale(self, height):
        """A holographic whale that swims around the spire, above every roof on its way."""
        a = np.linspace(0, 2 * np.pi, 600, endpoint=False)
        path = Path(self.center + np.stack([78 * np.cos(a), 66 * np.sin(a)], 1))
        self.run("Hologram whale", "Hologram whale", path, min(self.clear(path, 30) + 22, height * 1.05), 0, 1, 6, 5.0, 1.15)

    def lenses(self, height):
        """Still cameras for a first look."""
        R, cameras = self.s["radius_m"], self.doc.setdefault("cameras", [])
        p, d = Path(self.track[:-1]).at(np.array(40.0))
        for name, spot, look, view in (
            ("Skyline", np.array([0.56 * R, 0.50 * height, 0.92 * R]), np.array([0, 0.45 * height, 0]), 0.82),
            ("Street", np.array([p[0], 3.2, p[1]]), np.array([p[0] + 40 * d[0], 15.0, p[1] + 40 * d[1]]), 1.1)):
            z = (spot - look) / np.linalg.norm(spot - look)
            x = np.cross(UP, z) / np.linalg.norm(np.cross(UP, z))
            cameras.append(dict(type="perspective", name=name, perspective=dict(yfov=view, znear=0.3, zfar=6000.0, aspectRatio=16 / 9)))
            root(self.doc, dict(name=name, camera=len(cameras) - 1, translation=[float(q) for q in spot],
                                rotation=Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat().tolist()))

    def bake(self, size=4096):
        """Light the wet streets in the colors of the signs, on a second set of UVs."""
        half = min(self.s["extent_m"], 1.2 * self.s["radius_m"])
        px, img = 2 * half / size, np.zeros((3, size, size), np.float32)

        def drop(p, color, much):
            q = ((np.atleast_2d(p) + half) / px).astype(int)
            q = q[((q >= 0) & (q < size)).all(1)]
            for k in range(3):
                np.add.at(img[k], (q[:, 1], q[:, 0]), much * color[k])

        tint = {k: shapes.linear(c) ** 0.7 for k, c in NEON.items()}
        for k, p in enumerate(self.lamps):
            drop(p, np.array([0.55, 0.78, 1.0]) if k % 4 else tint[HUES[k // 4 % 5]], 0.75)
        for p, hue, much in self.shine:
            drop(p, tint[hue], 1.5 * much)
        rng, t = self.dice(9), np.linspace(0.05, 0.95, 10)[:, None]
        for lot, much in self.glow:
            p = np.vstack([a + (b - a) * t for a, b in zip(lot.quad, np.roll(lot.quad, -1, 0))])
            drop(p + (p - lot.center) * 0.08, tint[HUES[int(rng.integers(5))]] * 0.7 + [0.25, 0.18, 0.12], 0.10 * much)
        a = np.linspace(0, 2 * np.pi, 40)
        drop(self.center + 17 * self.scale * np.stack([np.cos(a), np.sin(a)], 1), tint["magenta"], 0.4)
        k = np.arange(-int(36 / px), int(36 / px) + 1) * px
        d2 = k[:, None] ** 2 + k[None] ** 2
        pool = ((1 + d2 / 3.6**2) ** -1.4 * np.clip(1 - np.sqrt(d2) / 36, 0, 1)).astype(np.float32)
        rim = np.clip((half - abs((np.arange(size) + 0.5) * px - half)) / 20, 0, 1)
        rim = np.minimum(rim[:, None], rim[None])
        grain = np.clip(1 + self.dice(8).normal(0, 0.06, (size, size)), 0.7, 1.3)
        out = np.empty((size, size, 3), np.uint8)
        for c in range(3):
            light = 1 - np.exp(-0.8 * np.maximum(fftconvolve(img[c], pool, mode="same"), 0))
            out[..., c] = np.sqrt(np.clip(light * grain * rim, 0, 1)) * 255
        baked = shapes.add_image(self.doc, self.data, Image.fromarray(out), 84)
        for node in self.doc["nodes"]:
            if node.get("name") in GROUND and "mesh" in node:
                part = self.doc["meshes"][node["mesh"]]["primitives"][0]
                p = accessor(self.doc, self.data, part["attributes"]["POSITION"])
                part["attributes"]["TEXCOORD_1"] = store(self.doc, self.data, (p[:, [0, 2]] + half) / (2 * half), "VEC2", target=34962)
                material = self.doc["materials"][part["material"]]
                shapes.emit(self.doc, material, [0.5] * 3 if node["name"] in ("Sidewalks", "Paving", "Grass") else [0.34] * 3, 0.55 * self.s["glow"])
                material["emissiveTexture"] = dict(baked, texCoord=1)
