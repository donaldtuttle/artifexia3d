"""The steampunk style of city.py: brick and stone under copper crowns, factories, gas lamps,
a clock tower, an elevated railway, gears and airships. In meters, +Y up.

city.py lays out the streets, blocks and lots. This module decides what stands on them, how it
is painted and what moves. Moving parts share one looping clip.
"""

import io

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import city
import city_materials as looks
import shapes
from art_scene import accessor, add_track, root, store

# Defaults of this style. Settings typed by the user always win.
PRESET = dict(
    seed=1887, radius_m=520.0, block_m=84.0, avenues=8, organic=0.85, merge=0.12, avenue_m=19.0, street_m=10.0,
    sidewalk_m=3.0, core=0.42, max_height_m=92.0, parks=0.05, industry=0.3, trees=900, lit=0.5, glow=1.6,
    downtown_colors="#7A4436,#8C7454,#57483D", midtown_colors="#83412F,#94714C,#5B4A3E",
    house_colors="#74402F,#85694C,#54504A", industry_colors="#63392C,#524B46", extent_m=1100.0,
)
LOOP = 80.0  # Seconds until everything is back where it started.
KERB, CELLS = city.KERB, looks.CELLS
DECK, RAILWAY = 10.0, 16.0  # Height of the railway, and the narrowest avenue that it fits over.
STONE, GAP = "#A08B6C", np.array([0.0, 1.0, 0.0])
# Looks without a texture: color and brightness.
GLOWS = {"Ember": ("#FF4A10", 5.0), "Window glow": ("#FFA64A", 1.7), "Lamp glass": ("#FFC070", 7.0),
         "Aether": ("#5CFFE0", 3.5), "Red lamp": ("#FF2A18", 6.0)}
# Color of the lamplight on each kind of ground.
LAMPLIT = {"Grass": [0.20, 0.26, 0.10], "Land": [0.20, 0.24, 0.10], "Sidewalks": [0.62, 0.58, 0.52],
           "Paving": [0.42, 0.38, 0.33], "Avenue road": [0.36, 0.33, 0.30], "Street road": [0.36, 0.33, 0.30],
           "Crosswalks": [0.36, 0.33, 0.30], "Asphalt": [0.36, 0.33, 0.30]}


def turn(axis, angle):
    """Return a glTF rotation."""
    return [float(x) for x in (*(np.asarray(axis, float) * np.sin(angle / 2)), np.cos(angle / 2))]


# Textures


def windows(rng, color, lit, size, works=False):
    """Sooty brick with arched windows, 8 by 8. Lamplight spills onto the wall around each one."""
    px = size // CELLS
    y, x = np.mgrid[:size, :size]
    u, v = (x % px + 0.5) / px - 0.5, (y % px + 0.5) / px
    half, top, low = (0.40, 0.30, 0.90) if works else (0.215, 0.30, 0.80)
    arch = (v < top) & (u**2 + ((v - top) * (1.6 if works else 1)) ** 2 < half**2)
    glass = ((abs(u) < half) & (v >= top) & (v < low)) | arch
    around = nd.binary_dilation(glass, iterations=max(2, px // 24), structure=np.ones((3, 3)))
    trim, panes, bars = around & ~glass, 5 if works else 2, abs(v - top) < 1.1 / px
    for k in range(1, panes):
        bars |= abs(u + half - 2 * half * k / panes) < (0.9 if works else 1.35) / px
    for q in (0.42, 0.54, 0.66, 0.78) if works else (0.50,):
        bars |= abs(v - q) < 1.1 / px
    pane = glass & ~bars
    grime = looks.noise(rng, size, 3, 14, 50)
    rows, long = px / 22, px / 7
    row = np.floor(y / rows).astype(int)
    shift = (row % 2) * long / 2
    joint = (y % rows < 1) | ((x + shift) % long < 1)
    brick = rng.normal(0, 0.09, (row.max() + 1, 60))[row, (((x + shift) % size) // long).astype(int) % 60]
    wall = looks.rgb(color) * (1 + brick + 0.10 * grime)[..., None] * (1 - 0.3 * joint)[..., None]
    course = (v > 0.955) | (v < 0.02)
    wall = np.where(course[..., None], looks.rgb(STONE) * (0.72 + 0.05 * grime)[..., None], wall)
    wall = np.where(trim[..., None], looks.rgb(STONE) * (0.85 + 0.06 * grime)[..., None], wall)
    frame = np.where(bars[..., None], looks.rgb("#2A211A"), looks.rgb("#1E2528"))
    out, light = np.where(glass[..., None], frame, wall), None
    on = rng.random((CELLS, CELLS)) < lit
    hue = np.array([[1, 0.62, 0.25], [1, 0.50, 0.15], [1, 0.74, 0.42], [0.45, 1, 0.72]])
    hue = hue[rng.choice(4, (CELLS, CELLS), p=[0.5, 0.25, 0.2, 0.05])]
    level = rng.uniform(0.45, 1, (CELLS, CELLS)) * on
    if lit > 0:
        lamp = (hue * level[..., None])[y // px, x // px]
        fall = np.clip(1.15 - 1.3 * np.hypot(u, v - 0.42), 0.25, 1)
        light = np.where(pane[..., None], lamp * fall[..., None], 0)
        halo = np.stack([nd.gaussian_filter(light[..., k], px * 0.13, mode="wrap") for k in range(3)], -1)
        light = light + np.where(glass[..., None], 0, halo * out * 2.2)
    height = np.where(glass, -4.0, 0) + 2 * trim + 2.5 * course + 1.5 * (bars & glass) - 0.5 * (joint & ~around)
    return looks.maps(out, nd.gaussian_filter(height, 0.6, mode="wrap"), np.where(pane, 0.12, 0.84), 0, 0.5,
                      np.where(glass & (v < 0.25), 0.6, 1.0), light)


def shops(rng, lit, size):
    """Shop windows with goods in silhouette."""
    im = looks.shopfront(rng, 0.33 if lit else 0, size)
    if not lit:
        return im
    light = np.asarray(im["light"]) / 255
    y, x = np.mgrid[:size, :size] / size
    goods = nd.gaussian_filter1d(rng.random(size), size / 146, mode="wrap")
    goods = (goods - goods.min()) / np.ptp(goods)
    dark = (y > 0.87 - 0.30 * goods[None]) & (y < 0.9)
    bars = (abs((x * 32) % 1 - 0.5) < 0.05) | (abs(y - 0.46) < 0.006)
    light = light * [0.62, 0.44, 0.24] * ((1 - 0.8 * dark) * (1 - 0.85 * bars) * (1.25 - 0.8 * y))[..., None]
    halo = np.stack([nd.gaussian_filter(light[..., k], size / 46, mode=("nearest", "wrap")) for k in range(3)], -1)
    return {**im, "light": looks.picture(light + halo * (np.asarray(im["color"]) / 255) * 0.9)}


def cobbles(rng, across, along, size, color="#4B4640", rails=()):
    """Rows of worn stones, with tram rails at some shares of the width."""
    y, x = np.mgrid[:size, :size]
    v = y / size * along
    row = np.floor(v).astype(int)
    u = x / size * across + 0.5 * (row % 2)
    stone = np.clip(1 - (abs(u % 1 - 0.5) * 2) ** 4 - (abs(v % 1 - 0.5) * 2) ** 4, 0, 1)
    tone = rng.uniform(0.72, 1.25, (along, across))[row % along, np.floor(u).astype(int) % across]
    grain = looks.noise(rng, size, 1, 4)
    out = looks.rgb(color) * (tone * (0.45 + 0.55 * stone**0.4) * (1 + 0.06 * grain))[..., None]
    rough, metal, height = 0.8 - 0.2 * stone, np.zeros((size, size)), stone * 3 + 0.15 * grain
    for q in rails:
        hit = abs((x + 0.5) / size - q) < 0.008
        out = np.where(hit[..., None], looks.rgb("#9A948A"), out)
        rough, metal, height = np.where(hit, 0.25, rough), np.where(hit, 1.0, metal), np.where(hit, 2.5, height)
    return looks.maps(out, nd.gaussian_filter(height, 0.5, mode="wrap"), rough, metal, 0.8)


def plates(rng, color, rough, tarnish, size=512, sheets=3):
    """Riveted metal sheets with tarnish."""
    y, x = np.mgrid[:size, :size]
    wide = size / sheets
    fu, fv = (x + 0.5) % wide, (y + 0.5) % wide
    grain, big = looks.noise(rng, size, 2, 8), looks.noise(rng, size, 20, 45)
    seam, p = (fu < 2) | (fv < 2), wide / 8
    edge = np.minimum(np.minimum(fu, wide - fu), np.minimum(fv, wide - fv))
    rivet = (abs(edge - 7) < 3.2) & (((fu % p - p / 2) ** 2 < 8) | ((fv % p - p / 2) ** 2 < 8))
    tone = rng.uniform(0.85, 1.12, (sheets, sheets))[(y // wide).astype(int) % sheets, (x // wide).astype(int) % sheets]
    k = np.clip(0.5 + 0.6 * big, 0, 1)
    out = looks.rgb(color) * (tone * (1 + 0.05 * grain) * (1 - 0.6 * k))[..., None] + looks.rgb(tarnish) * (0.6 * k)[..., None]
    return looks.maps(out * (1 - 0.45 * seam)[..., None], nd.gaussian_filter(rivet * 4.0 - seam * 3.0, 0.7, mode="wrap"),
                      np.clip(rough + 0.05 * big + 0.12 * k, 0.1, 1), 1 - 0.55 * k, 0.6)


def clock(size, lit):
    """A backlit clock face without hands."""
    y, x = (np.mgrid[:size, :size] + 0.5) / size * 2 - 1
    r, a = np.hypot(x, y), np.arctan2(x, -y) / (2 * np.pi) % 1
    ink = (abs(r - 0.93) < 0.012) | (abs(r - 0.62) < 0.008)
    ink |= (r > 0.86) & (r < 0.93) & (abs(a * 60 - np.round(a * 60)) < 0.09)
    hour = abs(a * 12 - np.round(a * 12)) * r
    ink |= (r > 0.66) & (r < 0.84) & ((hour < 0.055) | (abs(hour - 0.09) < 0.014))
    ink |= (r > 0.3) & (r < 0.6) & (abs((a * 24) % 1 - 0.5) < 0.03)
    light = (1 - 0.35 * r**2)[..., None] * np.array([1, 0.80, 0.48]) * (1 - 0.93 * ink)[..., None]
    return looks.maps(np.where(ink[..., None], 0.05, 0.75) * np.ones(3), np.zeros((size, size)), 0.4,
                      light=light if lit else None)


def carriage(rng, size, color, lit):
    """Varnished wood, brass lines and a row of windows."""
    y, x = np.mgrid[:size, :size]
    u, v = (x / size * 4) % 1 - 0.5, y / size
    pane = (abs(u) < 0.33) & (v > 0.22) & (v < 0.58)
    brass = (abs(v - 0.68) < 0.012) | (abs(v - 0.12) < 0.015) | ((abs(u) < 0.37) & (v > 0.19) & (v < 0.61) & ~pane)
    wood = looks.rgb(color) * (1 + 0.05 * looks.noise(rng, size, 2, 8))[..., None]
    out = np.where(pane[..., None], 0.1, np.where(brass[..., None], looks.rgb("#B08A3E"), wood))
    light = np.where(pane[..., None], np.array([1, 0.68, 0.32]) * (1.1 - v)[..., None], 0) if lit else None
    return looks.maps(out, brass * 2.0 - pane * 2.0, np.where(brass, 0.3, 0.45), 1.0 * brass, 0.5, light=light)


def skylight(size, lit):
    y, x = np.mgrid[:size, :size]
    bar = ((x % 64 < 5) | (y % 128 < 5))[..., None]
    light = np.where(bar, 0, np.array([1, 0.46, 0.13]) * (0.35 + 0.5 * y / size)[..., None]) if lit else None
    return looks.maps(np.where(bar, 0.08, 0.15) * np.ones(3), bar[..., 0] * 2.0, 0.25, light=light)


def canvas(rng, size, lit):
    """Doped cloth in panels, faintly lit from inside."""
    y, x = np.mgrid[:size, :size]
    grain = looks.noise(rng, size, 1, 3, 30)
    seam = (x % 128 < 3) | (y % 64 < 2)
    out = looks.rgb("#9C7B50") * ((1 + 0.05 * grain) * (1 - 0.35 * seam))[..., None]
    return looks.maps(out, seam * -1.5 + 0.2 * grain, 0.7, light=out * [0.22, 0.136, 0.066] if lit else None)


def veil(look):
    """Draw a soft RGBA strip for smoke or a searchlight. It starts at the top of the picture."""
    h, w = 512, 128
    y, x = np.mgrid[:h, :w]
    u, v = (x + 0.5) / w * 2 - 1, (y + 0.5) / h
    if look == "Beam":
        color, alpha = np.ones((h, w, 3)) * [1, 0.88, 0.62], (1 - v) ** 1.5 * 0.085 * np.clip(v * 30, 0, 1)
    else:
        rng = np.random.default_rng(5)
        cloud = nd.gaussian_filter(rng.normal(size=(h, w)), (9, 7)) * 9
        cloud += nd.gaussian_filter(rng.normal(size=(h, w)), (26, 18)) * 26
        sway = nd.gaussian_filter(rng.normal(size=h), 22)[:, None] * 3
        alpha = np.clip(1 - ((u - sway * v) / (0.8 + 0.1 * cloud)) ** 2, 0, 1) ** 1.3
        alpha = alpha * np.clip(0.75 + 0.33 * cloud, 0, 1) * (1 - v) ** 1.15 * np.clip(v * 25, 0, 1) * 0.85
        color = np.stack([0.42 + 0.30 * np.exp(-v * 7), 0.37 + 0.13 * np.exp(-v * 7), 0.36 + 0 * v], -1)
    return Image.fromarray((np.dstack([color, alpha]).clip(0, 1) * 255).astype(np.uint8), "RGBA")


def add_veil(doc, data, look):
    """Embed the strip as PNG, which keeps its transparency."""
    f = io.BytesIO()
    veil(look).save(f, "PNG", optimize=True)
    data.extend(bytes(-len(data) % 4))
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(f.getvalue())))
    data.extend(f.getvalue())
    doc["images"].append(dict(bufferView=len(doc["bufferViews"]) - 1, mimeType="image/png"))
    if shapes.SAMPLERS[0] not in doc["samplers"]:
        doc["samplers"].append(shapes.SAMPLERS[0])
    doc["textures"].append(dict(sampler=doc["samplers"].index(shapes.SAMPLERS[0]), source=len(doc["images"]) - 1))
    return dict(index=len(doc["textures"]) - 1)


# Meshes. Each helper adds to the Meshes collection `m`.


def lathe(m, owner, look, x, z, profile, sides=12, tile=4.0):
    """Spin [radius, height] points around an upright line. Corners of the profile stay crisp."""
    a, k = np.linspace(0, 2 * np.pi, sides + 1), sides + 1
    c, s, i = np.cos(a), np.sin(a), np.arange(sides)
    first, last = np.stack([i, i + k, i + 1], 1), np.stack([i + 1, i + k, i + k + 1], 1)
    for (r0, y0), (r1, y1) in zip(profile, profile[1:]):
        long = np.hypot(r1 - r0, y1 - y0)
        if long < 1e-9:
            continue
        out, up = (y1 - y0) / long, (r0 - r1) / long
        p = np.vstack([np.stack([x + r * c, np.full(k, y), z + r * s], 1) for r, y in ((r0, y0), (r1, y1))])
        n = np.tile(np.stack([out * c, np.full(k, up), out * s], 1), (2, 1))
        around = 2 * np.pi * max(r0, r1) / tile
        around = max(1, round(around)) if max(r0, r1) > 0.4 else around  # Whole repeats hide the seam.
        uv = np.vstack([np.column_stack([-a / (2 * np.pi) * around, np.full(k, -v)]) for v in (0, long / tile)])
        m.put(owner, look, p, n, uv, last if r0 < 1e-6 else first if r1 < 1e-6 else np.vstack([first, last]))


def hoop(m, owner, look, x, z, r, y, wide=0.2, out=0.22, sides=28):
    """A flat band around something round."""
    lathe(m, owner, look, x, z, [(r, y - wide), (r + out, y - wide), (r + out, y + wide), (r, y + wide)], sides)


def tube(m, owner, look, points, r, sides=7, tile=3.0):
    """Sweep a round pipe along points."""
    p = np.asarray(points, float)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d, GAP if abs(d[:, 1]).max() < 0.9 else [0.31, 0.11, 0.94])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    a, k = np.linspace(0, 2 * np.pi, sides + 1), sides + 1
    n = u[:, None] * np.cos(a)[None, :, None] + np.cross(d, u)[:, None] * np.sin(a)[None, :, None]
    v, n = (p[:, None] + r * n).reshape(-1, 3), n.reshape(-1, 3)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    i, j = (q.ravel() for q in np.meshgrid(np.arange(len(p) - 1), np.arange(sides)))
    f = np.vstack([np.stack([i * k + j, i * k + j + 1, (i + 1) * k + j], 1),
                   np.stack([i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j], 1)])
    q = v[f]
    if (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * n[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    uv = np.stack(np.broadcast_arrays(a[None] / (2 * np.pi) * max(1, round(2 * np.pi * r / tile)), s[:, None] / tile), -1)
    m.put(owner, look, v, n, uv.reshape(-1, 2), f)


def solid(m, owner, look, mesh, tile=4.0, angle=34.0):
    """Add vertices and faces, with the texture projected along the nearest axis."""
    v, n, f = shapes.crease(np.asarray(mesh[0], float), mesh[1], angle)
    side = abs(n).argmax(1)[:, None]
    uv = np.where(side == 0, v[:, [2, 1]], np.where(side == 1, v[:, [0, 2]], v[:, [0, 1]])) * [1, -1] / tile
    m.put(owner, look, v, n, uv, f)


def box(m, owner, look, *limits, taper=0.0):
    solid(m, owner, look, shapes.box(limits, taper))


def loft(m, owner, look, sections, sides=16):
    solid(m, owner, look, shapes.loft(sections, sides), 3.0, 50)


def sides_of(m, owner, look, x0, x1, y0, y1, z0, z1):
    """Four walls whose texture runs once from top to bottom."""
    m.wall(owner, look, np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], float), y0, y1, (8.0, y1 - y0), (0, 1))


def panel(m, owner, look, corners, outward, uv):
    """A flat face that looks outward."""
    v = np.asarray(corners, float)
    n = np.cross(v[1] - v[0], v[2] - v[0])
    n /= np.linalg.norm(n)
    f = city.fan(len(v))
    if n @ outward < 0:
        n, f = -n, f[:, ::-1]
    m.put(owner, look, v, np.tile(n, (len(v), 1)), np.asarray(uv, float), f)


def band(m, owner, look, p, out, y0, y1):
    """A cornice that stands out from the walls, closed above and below."""
    q = city.inset(p, -out)
    m.wall(owner, look, q, y0, y1, (4.0, 4.0))
    m.flat(owner, look, q, y1, 4.0, city.fan(len(q)))
    v = np.column_stack([q[:, 0], np.full(len(q), y0), q[:, 1]])
    m.put(owner, look, v, np.tile([0.0, -1, 0], (len(q), 1)), q / 4, city.fan(len(q)))


def slope(m, owner, look, p, q, y0, y1, cap=None):
    """Leaning roof sides from outline p up to outline q."""
    m.wall(owner, look, p, y0, y1, (4.0, 4.0), slope=q)
    if cap:
        m.flat(owner, cap, q, y1, 4.0, city.fan(len(q)))


def plume(m, owner, p, half, across):
    """Smoke along a path: three crossed strips that fade toward the end."""
    n, t = len(p), np.linspace(0, 1, len(p))
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = np.cross(d, across)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b, i = np.cross(d, a), np.arange(n - 1)
    f = np.vstack([np.stack([i, i + n, i + 1], 1), np.stack([i + 1, i + n, i + n + 1], 1)])
    uv = np.vstack([np.column_stack([np.zeros(n), t]), np.column_stack([np.ones(n), t])])
    for q in np.arange(3) * np.pi / 3 + 0.3:
        o = a * np.cos(q) + b * np.sin(q)
        m.put(owner, "Smoke", np.vstack([p - o * half[:, None], p + o * half[:, None]]), np.tile(np.cross(o, d), (2, 1)), uv, f)


class Style:
    """Everything that city.py asks a style for."""

    def __init__(self, s, plan, lots, dice):
        self.s, self.plan, self.lots, self.dice = s, plan, lots, dice
        self.rng, self.on = dice(99), s["lit"] > 0
        self.smoke, self.gears, self.glow = [], [], []  # Chimney tops, wall gears and lit fronts.
        self.tallest, self.facts = 0.0, dict(style="steampunk")
        k = min(plan.boulevards, key=lambda k: abs(plan.radii[k] - 0.5 * s["radius_m"]))
        self.track = plan.place(plan.radii[k], np.linspace(0, 2 * np.pi, 4001))
        self.far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.track, axis=0), axis=1))]
        self.lap, self.railway = self.far[-1], s["avenue_m"] >= RAILWAY
        kerbs, self.lamps = [], []
        for _, lot, _ in lots:
            if lot is None:
                continue
            for out, found in ((1.1, kerbs), (0.6, self.lamps)):
                row = city.inset(lot, -s["sidewalk_m"] + out)
                row = np.vstack([row, row[:1]])
                far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(row, axis=0), axis=1))]
                n = max(3, int(far[-1] / (1 if found is kerbs else 27)))
                found.append(np.stack([np.interp((np.arange(n) + 0.5) * far[-1] / n, far, c) for c in row.T], 1))
        self.kerbs, self.lamps = np.vstack(kerbs), np.vstack(self.lamps)

    # Materials

    def paint(self, name, walls, rng):
        """Draw the textures of one material. Return None for a look without any."""
        s, lit, half = self.s, self.s["lit"], max(256, self.s["texture"] // 2)
        if name in GLOWS or name in ("Smoke", "Beam"):
            return None
        if name in walls:
            works = name.startswith("Industrial")
            return windows(rng, walls[name][1], min(1, lit * 1.24) if works else lit, s["texture"], works)
        ground, big = looks.ground, half * 3 // 2
        return {
            "Shopfronts": lambda: shops(rng, lit, s["texture"]),
            "Avenue road": lambda: cobbles(rng, 20, 26, big, rails=(0.20, 0.36)),
            "Street road": lambda: cobbles(rng, 11, 26, big),
            "Crosswalks": lambda: cobbles(rng, 4, 8, 256),
            "Asphalt": lambda: cobbles(rng, 26, 26, big),
            "Paving": lambda: cobbles(rng, 20, 20, big, "#5A5248"),
            "Sidewalks": lambda: ground(rng, "#6E675D", 0.06, 0.6, half, 4),
            "Grass": lambda: ground(rng, "#39452A", 0.13, 0.95, half, strength=1.6),
            "Land": lambda: ground(rng, "#333A28", 0.12, 0.97, half),
            "Flat roofs": lambda: ground(rng, "#4A4641", 0.08, 0.8, half),
            "Shingles": lambda: looks.shingles(rng, "#3E3A3C", half),
            "Leaves 1": lambda: ground(rng, "#4C6B32", 0.25, 0.9, 256, strength=2),
            "Leaves 2": lambda: ground(rng, "#64803C", 0.25, 0.9, 256, strength=2),
            "Bark": lambda: ground(rng, "#5A4634", 0.2, 0.95, 256),
            "Brick": lambda: ground(rng, "#6B3B2D", 0.10, 0.9, 256, 16, 1.0),
            "Trim": lambda: ground(rng, STONE, 0.06, 0.8, 256),
            "Slate": lambda: looks.shingles(rng, "#383B42", half),
            "Lead": lambda: ground(rng, "#4A4844", 0.08, 0.95, 256, 4, 0.3),
            "Copper": lambda: plates(rng, "#DB9A68", 0.34, "#7A5138"),
            "Brass": lambda: plates(rng, "#DDB45E", 0.28, "#8A6A36", 256, 2),
            "Iron": lambda: plates(rng, "#45403C", 0.5, "#5A3624"),
            "Verdigris": lambda: plates(rng, "#7DB8A2", 0.6, "#5A947F"),
            "Tower facade": lambda: windows(rng, "#8C7454", 0.8 if lit else 0, s["texture"]),
            "Clock": lambda: clock(s["texture"], lit),
            "Carriage": lambda: carriage(rng, half, "#4B2018", lit),
            "Gondola": lambda: carriage(rng, 256, "#5A3A20", lit),
            "Skylight": lambda: skylight(256, lit),
            "Canvas": lambda: canvas(rng, half, lit),
        }[name]()

    def dice_for(self, look):
        return self.dice(7, sum(map(ord, look)))

    def strength(self, look):
        """Brightness of a light map, next to that of the windows."""
        return self.s["glow"] * {"Clock": 1.06, "Canvas": 0.62, "Skylight": 1.38, "Carriage": 1.12, "Gondola": 1.12,
                                 "Tower facade": 1.12}.get(look, 1)

    def dress(self, doc, data, look, material):
        """Finish a material that has no painted maps."""
        pbr = material["pbrMetallicRoughness"]
        pbr["metallicFactor"] = 0.0
        if look in GLOWS:
            color, bright = GLOWS[look]
            rgb = shapes.linear(color)
            pbr.update(baseColorFactor=[*([0.0] * 3 if self.on else (rgb * 0.35).tolist()), 1.0],
                       roughnessFactor=0.5 if self.on else 0.2)
            if self.on:
                shapes.emit(doc, material, rgb, bright * self.s["glow"] / PRESET["glow"])
            return
        material.update(alphaMode="BLEND", doubleSided=True, extras=dict(passable=True))
        pbr["baseColorTexture"] = add_veil(doc, data, look)
        if look == "Beam" or self.on:
            shapes.emit(doc, material, [1, 1, 1] if look == "Beam" else [0.10, 0.065, 0.045], 1.0)
            material["emissiveTexture"] = dict(pbr["baseColorTexture"])

    # Buildings

    def stack(self, m, owner, x, z, y0, y1, r, look="Brick", smoke=0.5, big=False):
        """A chimney with iron bands and a lip. Some of them smoke."""
        h, t, n = y1 - y0, r * (0.68 if big else 0.9), 14 if big else 8
        lathe(m, owner, look, x, z, [(r, y0), (t, y1 - 0.06 * h), (t * 1.25, y1 - 0.04 * h), (t * 1.25, y1), (t * 0.85, y1),
                                     (t * 0.8, y1 - 0.8)], n)
        lathe(m, owner, "Ember" if big else "Iron", x, z, [(t * 0.8, y1 - 0.8), (0, y1 - 0.8)], n)
        for q in (0.25, 0.5, 0.75) if big else (0.5,):
            hoop(m, owner, "Iron" if big else "Brass", x, z, (r + (t - r) * q / 0.94) * 0.97, y0 + q * h, 0.25, 0.1 + r * 0.03, n)
        if self.rng.random() < smoke:
            self.smoke.append((x, y1 - 0.2, z, t, big))

    def dome(self, m, owner, x, z, y, r, look, sides=20):
        """Drum, ribbed dome, lantern and finial. Return the height of its tip."""
        lathe(m, owner, "Tower facade", x, z, [(r, y), (r, y + 3.8)], sides, 28)
        lathe(m, owner, "Brass", x, z, [(r, y + 3.5), (r * 1.1, y + 3.8), (r * 1.1, y + 4.3), (r, y + 4.3)], sides)
        a = np.linspace(0, np.pi / 2 * 0.93, 8)
        curve = [(r * np.cos(t), y + 4.3 + r * 1.05 * np.sin(t)) for t in a]
        lathe(m, owner, look, x, z, curve, sides)
        e, top = curve[-1][0] + 0.15, curve[-1][1]
        lathe(m, owner, "Window glow", x, z, [(e, top - 0.1), (e, top + 1.7)], 8)
        tip = top + 2.6 + r * 0.6
        lathe(m, owner, "Brass", x, z, [(e * 1.25, top + 1.7), (0.12, top + 1.7 + r * 0.32), (0.07, tip - 0.1), (0, tip)], 8)
        for t in np.arange(8) * np.pi / 4:
            tube(m, owner, "Brass", [(x + (q + 0.05) * np.cos(t), h, z + (q + 0.05) * np.sin(t)) for q, h in curve], 0.13, 4)
        return tip

    def erect(self, m, owner, kind, wall, lot, bays, floors, rng):
        """Model one building. Return its height."""
        height = self.raise_up(m, owner, kind, wall, lot, bays, floors, rng)
        self.tallest = max(self.tallest, height)
        return height

    def raise_up(self, m, owner, kind, wall, lot, bays, floors, rng):
        plan = city.PLANS[kind]
        bay, floor = plan["bay"], plan["floor"]
        wide, deep = bays
        w, d, y = wide * bay, deep * bay, KERB

        def at(x, z):
            return lot.center + x * lot.side + z * lot.face

        def shaft(p, low, n):
            m.wall(owner, wall, p, low, low + n * floor, (CELLS * bay, CELLS * floor), rng.integers(0, CELLS, 2) / CELLS)
            return low + n * floor

        def risers(top, count):
            """Steam pipes that climb the front."""
            for _ in range(count):
                x = np.clip(rng.integers(0, wide) * bay - w / 2, 0.5 - w / 2, w / 2 - 0.5)
                r = rng.uniform(0.14, 0.26)
                z = d / 2 + 0.35 + r
                path = [(d / 2 - 0.2, y + 5.3), (z - 0.15, y + 5.3), (z, y + 5.7), (z, top + 0.9), (d / 2 + 0.1, top + 1.5),
                        (d / 2 - 1.3, top + 1.5)]
                path = [(at(x, b)[0], h, at(x, b)[1]) for b, h in path]
                tube(m, owner, str(rng.choice(["Copper", "Brass", "Iron"])), path, r)

        def dormers(z, low):
            """Small attic windows toward the street."""
            n = int((w - 2.4) / bay)
            for x in (np.arange(n) - (n - 1) / 2) * bay:
                city.crate(m, owner, "Slate", lot.box(1.5, 1.9, x, z), low, low + 2.0, 4.0)
                c = at(x, z + 0.97)
                v = [[*(c + k * lot.side)[:1], low + h, (c + k * lot.side)[1]] for k, h in
                     ((0.5, 0.45), (-0.5, 0.45), (-0.5, 1.7), (0.5, 1.7))]
                panel(m, owner, "Window glow", v, [lot.face[0], 0, lot.face[1]], [[0, 1], [1, 1], [1, 0], [0, 0]])

        if kind == "Residential":
            h = city.erect(m, owner, kind, wall, lot, bays, floors, rng)
            z = -bay / 2 if lot.deep > d + 0.1 else 0
            for side in (-1, 1) if rng.random() < 0.5 else (1,):
                x = side * (w / 2 - 0.75)
                city.crate(m, owner, "Brick", lot.box(0.9, 1.5, x, z), y, y + h + 1.3, 4.0)
                c = at(x, z)
                lathe(m, owner, "Iron", *c, [(0.22, y + h + 1.3), (0.18, y + h + 2.0), (0, y + h + 2.0)], 6)
                if rng.random() < 0.07:
                    self.smoke.append((c[0], y + h + 1.9, c[1], 0.25, False))
            return h

        if kind == "Industrial":
            if rng.random() < 0.3 and min(w, d) > 15:
                return self.gasworks(m, owner, lot, w, d, rng)
            top = shaft(lot.quad, y, floors)
            band(m, owner, "Iron", lot.quad, 0.3, top - 0.3, top + 0.2)
            n, rise = max(2, round(w / 6.5)), 3.4
            step, low = w / n, top + 0.2
            for i in range(n):  # A saw-tooth roof with skylights.
                x0, x1 = -w / 2 + i * step, -w / 2 + (i + 1) * step
                a, b, c, e = ([*q[:1], low, q[1]] for q in (at(x0, -d / 2), at(x1, -d / 2), at(x0, d / 2), at(x1, d / 2)))
                up, mid = np.array([0, rise, 0]), at((x0 + x1) / 2, 0)
                mid = np.array([mid[0], low + rise / 4, mid[1]])
                a, b, c, e = map(np.array, (a, b, c, e))
                for look, v in (("Slate", [a + up, b, e, c + up]), ("Skylight", [a, a + up, c + up, c]),
                                ("Slate", [a, b, a + up]), ("Slate", [c, e, c + up])):
                    v = np.array(v)
                    glass = [[0, 1], [0, 0], [d / 3.4, 0], [d / 3.4, 1]]
                    panel(m, owner, look, v, v.mean(0) - mid, glass if look == "Skylight" else v[:, [0, 2]] / 4)
            many = min(int(rng.integers(1, 4)), int(w / 8))
            for i in range(many):  # One slot each, so chimneys never touch.
                c = at((-0.4 + 0.8 * (i + 0.5) / many) * w, -d / 2 * rng.uniform(0.2, 0.8))
                self.stack(m, owner, *c, y, y + rng.uniform(30, 58), rng.uniform(1.6, 2.5), "Brick", 0.9, True)
            if rng.random() < 0.8:
                r = min(rng.uniform(2.2, 3.8), floors * floor / 2 - 0.4)
                for x, h, size, way, look in ((0, 0, r, 4, "Brass"), (r * 1.62, r * 0.35, r * 0.6138, -6, "Copper")):
                    c = at(x - w / 6, d / 2 + 0.75)
                    self.gears.append(((c[0], y + r + 1.0 + h, c[1]), lot.face, size, way, look))
            risers(top, int(rng.integers(1, 3)))
            self.glow.append((lot, 0.8))
            return top + rise - y

        top = y + city.SHOP
        m.wall(owner, "Shopfronts", lot.quad, y, top, (CELLS * bay, city.SHOP), (rng.integers(0, 4) / 4, 1.0))
        band(m, owner, "Brass" if rng.random() < 0.5 else "Copper", lot.quad, 0.28, top - 0.25, top + 0.15)
        self.glow.append((lot, 1.0))

        if kind == "Midtown":
            top, rise = shaft(lot.quad, top, floors), 3.9
            band(m, owner, "Brass" if rng.random() < 0.3 else "Trim", lot.quad, 0.45, top - 0.5, top + 0.1)
            look = "Slate" if rng.random() < 0.7 else "Verdigris"
            slope(m, owner, look, lot.quad, city.inset(lot.quad, 1.5), top + 0.1, top + rise, "Lead")
            dormers(d / 2 - 0.95, top + 0.1)
            for side in (-1, 1) if rng.random() < 0.6 else (1,):
                x = side * (w / 2 - 1.6)
                city.crate(m, owner, "Brick", lot.box(1.1, 2.6, x, -d / 6), top, top + rise + 2.4, 4.0)
                for k in (-0.7, 0, 0.7):
                    c = at(x, k - d / 6)
                    lathe(m, owner, "Brick", *c, [(0.24, top + rise + 2.4), (0.19, top + rise + 3.3), (0, top + rise + 3.3)], 6)
                if rng.random() < 0.09:
                    self.smoke.append((c[0], top + rise + 3.2, c[1], 0.35, False))
            if rng.random() < 0.22:  # A water tank on iron legs.
                c, r, h = at(0, -d / 8), 1.7, top + rise
                for a in np.arange(4) * np.pi / 2 + 0.78:
                    lathe(m, owner, "Iron", *(c + r * 0.75 * np.array([np.cos(a), np.sin(a)])), [(0.13, h), (0.13, h + 2.2)], 5)
                lathe(m, owner, "Copper", *c, [(0, h + 2.1), (r, h + 2.1), (r, h + 4.7), (r * 1.06, h + 4.7), (0, h + 4.7 + r * 0.7)], 14)
            if rng.random() < 0.3:
                risers(top, 1)
            return top + rise - y

        # Downtown: stepped masonry with a metal crown.
        done = 0
        for share in [1.0] if floors < 7 else [0.62, 1.0] if floors < 15 else [0.5, 0.8, 1.0]:
            n = max(1, round(floors * share) - done)
            p = lot.box(w, d)
            top, done = shaft(p, top, n), done + n
            band(m, owner, str(rng.choice(["Brass", "Copper", "Trim"])), p, 0.55, top - 0.6, top + 0.15)
            if share < 1:
                if min(w, d) / bay < 4:
                    break
                for a in (-1, 1):
                    for b in (-1, 1):
                        lathe(m, owner, "Brass", *at(a * (w / 2 - 0.7), b * (d / 2 - 0.7)), [
                            (0.45, top + 0.15), (0.45, top + 1.1), (0.12, top + 1.5), (0.1, top + 2.6), (0, top + 3.0)], 6)
                w, d = w - bay, d - bay
        p, short, c = lot.box(w, d), min(w, d), lot.center
        crown = rng.choice(["mansard", "dome", "spire", "plant"], p=[0.34, 0.26, 0.2, 0.2])
        metal = str(rng.choice(["Verdigris", "Copper"], p=[0.6, 0.4]))
        risers(top, int(rng.integers(0, 3)))
        if crown == "mansard":
            h = min(7, short * 0.4)
            q = city.inset(p, h * 0.36)
            slope(m, owner, metal if rng.random() < 0.5 else "Slate", p, q, top + 0.15, top + h, "Lead")
            dormers(d / 2 - 1.15, top + 0.2)
            band(m, owner, "Brass", q, 0.15, top + h - 0.1, top + h + 0.25)
            self.stack(m, owner, *at(w / 2 - h * 0.36 - 1, 0), top + h, top + h + 5, 0.55, "Iron", 0.25)
            return top + h + 5 - y
        m.flat(owner, "Lead", p, top + 0.16, 4.0, city.fan(4))
        if crown == "dome":
            return self.dome(m, owner, *c, top + 0.15, short * 0.4, metal) - y
        if crown == "spire":
            a = short * 0.62
            h = rng.uniform(1.5, 2.3) * a
            base, tip = lot.box(a, a), top + 4.9 + h
            m.wall(owner, "Tower facade", base, top + 0.15, top + 4.6, (17.6, 35.6), (0, 1))
            band(m, owner, "Brass", base, 0.3, top + 4.4, top + 4.9)
            slope(m, owner, metal, base, lot.box(0.25, 0.25), top + 4.9, tip)
            lathe(m, owner, "Brass", *c, [(0.5, tip - 0.5), (0.5, tip + 0.3), (0.08, tip + 0.7), (0, tip + 4.1)], 6)
            return tip + 4.1 - y
        # A steam plant on the roof: a boiler, its saddles and some stacks.
        r, long = min(2.6, short * 0.2), min(w, 12.8) * 0.7
        line = [at(t * long / 2, -d * 0.12) for t in np.linspace(-1, 1, 7)]
        tube(m, owner, "Copper", [(q[0], top + 1 + r, q[1]) for q in line], r, 16)
        for q, side in ((line[0], -1), (line[-1], 1)):
            a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            out = side * np.array([lot.side[0], 0, lot.side[1]])
            e = np.array([q[0], top + 1 + r, q[1]]) + out * 0.02
            v = e + r * 1.06 * (np.cos(a)[:, None] * GAP + np.sin(a)[:, None] * [lot.face[0], 0, lot.face[1]])
            panel(m, owner, "Brass", v, out, np.stack([np.cos(a), np.sin(a)], 1) * 0.4)
        for q in line[1::2]:
            city.crate(m, owner, "Iron", city.Lot(q, lot.face, 0.6, r * 1.6).quad, top + 0.15, top + 1.3, 4.0)
        for k in range(int(rng.integers(2, 5))):
            c = at((k - 1.2) * 2.4 * min(1, w / 14), d * 0.26)
            self.stack(m, owner, *c, top + 0.15, top + rng.uniform(7, 13), rng.uniform(0.5, 0.85), str(rng.choice(["Iron", "Copper"])), 0.45)
        return top + 12 - y

    def gasworks(self, m, owner, lot, w, d, rng):
        """Riveted tanks in iron cages, joined by pipes."""
        r, y = min(d / 2 - 1, 8.5), KERB
        n, h = max(1, int(w / (2 * r + 2))), rng.uniform(9, 15)
        spots = [lot.center + (i - (n - 1) / 2) * (2 * r + 2) * lot.side for i in range(n)]
        for c in spots:
            lathe(m, owner, "Iron" if rng.random() < 0.5 else "Copper", *c, [
                (r, y), (r, y + h), (r * 0.94, y + h + 0.5), (r * 0.6, y + h + r * 0.22), (0, y + h + r * 0.32)], 28)
            for q in (0.33, 0.66, 0.99):
                hoop(m, owner, "Brass", *c, r, y + q * h)
            for a in np.arange(10) * 0.2 * np.pi:
                lathe(m, owner, "Iron", *(c + (r + 0.9) * np.array([np.cos(a), np.sin(a)])), [(0.2, y), (0.2, y + h * 1.3), (0, y + h * 1.3)], 5)
            a = np.linspace(0, 2 * np.pi, 29)
            tube(m, owner, "Iron", np.stack([c[0] + (r + 0.9) * np.cos(a), np.full(29, y + h * 1.3), c[1] + (r + 0.9) * np.sin(a)], 1), 0.18, 5)
        for a, b in zip(spots, spots[1:]):
            tube(m, owner, "Copper", [(*(a + (b - a) * t)[:1], y + h * 0.8, (a + (b - a) * t)[1]) for t in np.linspace(0.3, 0.7, 4)], 0.5, 8)
        self.glow.append((lot, 0.6))
        return h * 1.3

    # Things between the buildings

    def plaza(self, m, lot):
        """Keep the middle free for the clock tower, and measure how much room it has."""
        self.center = lot.mean(0)
        e = np.roll(lot, -1, 0) - lot
        n = np.stack([-e[:, 1], e[:, 0]], 1) / np.linalg.norm(e, axis=1, keepdims=True)
        self.scale = float(np.clip(((self.center - lot) * n).sum(1).min() / 19, 0.3, 1))

    def trees(self, m, spots, rng):
        """Gas lamps take the place of the trees along avenues."""
        if len(spots):
            city.plant_trees(m, spots[cKDTree(self.kerbs).query(spots[:, :2])[0] > 1.2], rng)

    def on_track(self, s, off=0.0):
        """Return places and headings along the railway."""
        def read(t):
            return np.stack([np.interp(t % self.lap, self.far, c) for c in self.track.T], -1)
        s = np.asarray(s, float)
        d = read(s + 1) - read(s - 1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return read(s) + off * np.stack([-d[..., 1], d[..., 0]], -1), d

    def furnish(self, m):
        """Add the lamps, the railway and the smoke."""
        y = KERB
        for x, z in self.lamps:
            lathe(m, "Gas lamps", "Iron", x, z, [(0.26, y), (0.2, y + 0.5), (0.08, y + 0.8), (0.06, y + 4.0), (0.2, y + 4.15)], 5)
            lathe(m, "Gas lamps", "Lamp glass", x, z, [(0.15, y + 4.15), (0.27, y + 4.85)], 5)
            lathe(m, "Gas lamps", "Brass", x, z, [(0.34, y + 4.85), (0.1, y + 5.15), (0, y + 5.4)], 5)
        if self.railway:
            self.lay_track(m)
        wind, t = np.array([0.83, 0.0, 0.55]), np.linspace(0, 1, 15)
        for x, y, z, r, big in self.smoke:
            long = self.rng.uniform(55, 95) if big else self.rng.uniform(14, 26)
            rise, drift = long * (1 - np.exp(-t * 1.9)) * 0.62, long * 0.75 * t**1.6
            sway = np.sin(t * 5 + self.rng.uniform(0, 6)) * long * 0.035 * t
            p = np.stack([x + wind[0] * drift - wind[2] * sway, y + rise, z + wind[2] * drift + wind[0] * sway], 1)
            plume(m, "Smoke", p, r * 1.1 + long * 0.24 * t**0.8, [-wind[2], 0, wind[0]])

    def lay_track(self, m):
        """An iron viaduct over the boulevard, on pairs of columns."""
        name, n = "Elevated railway", int(self.lap / 6)
        s, i, k = np.linspace(0, self.lap, n + 1), np.arange(n), n + 1

        def beam(look, off0, off1, y0, y1):
            a, b = self.on_track(s, off0)[0], self.on_track(s, off1)[0]
            m.strip(name, look, a, b, y1, (0, (off1 - off0) / 4), s / 4)
            under = np.vstack([a, b])
            uv = np.vstack([np.column_stack([np.full(k, q), s / 4]) for q in (0, (off1 - off0) / 4)])
            m.put(name, look, np.column_stack([under[:, 0], np.full(2 * k, y0), under[:, 1]]), np.tile([0.0, -1, 0], (2 * k, 1)), uv,
                  np.vstack([np.stack([i, i + 1, i + k], 1), np.stack([i + 1, i + k + 1, i + k], 1)]))
            m.wall(name, look, a, y0, y1, (4.0, 4.0), closed=False)
            m.wall(name, look, b[::-1], y0, y1, (4.0, 4.0), closed=False)

        beam("Iron", -2.6, 2.6, DECK - 0.5, DECK)
        for o in (-2.6, 2.35):
            beam("Iron", o, o + 0.25, DECK - 1.5, DECK - 0.5)
        for o in (-0.8, 0.7):
            beam("Brass", o, o + 0.1, DECK, DECK + 0.18)
        for o in (-2.55, 2.5):
            beam("Copper", o, o + 0.06, DECK + 0.95, DECK + 1.05)
        for q in np.arange(0, self.lap - 3, 3.0):
            for o in (-2.52, 2.52):
                lathe(m, name, "Iron", *self.on_track(q, o)[0], [(0.05, DECK), (0.05, DECK + 1)], 4)
        self.posts = np.linspace(0, self.lap, int(self.lap / 18), endpoint=False)
        for j, q in enumerate(self.posts):
            a, b = self.on_track(q, -2.1)[0], self.on_track(q, 2.1)[0]
            for p in (a, b):
                lathe(m, name, "Iron", *p, [(0.75, 0), (0.6, 0.8), (0.3, 1.1), (0.27, DECK - 2.6), (0.6, DECK - 1.6), (0.6, DECK - 1.5)], 8)
            arch = [(*(a + (b - a) * t)[:1], DECK - 3.3 + 1.6 * np.sin(np.pi * t), (a + (b - a) * t)[1]) for t in np.linspace(0, 1, 9)]
            tube(m, name, "Brass", arch, 0.13, 5)
            if j % 2 == 0:
                lathe(m, name, "Lamp glass", *self.on_track(q, 2.9)[0], [(0.05, DECK - 1.2), (0.28, DECK - 0.9), (0.05, DECK - 0.6)], 6)

    # Moving parts

    def complete(self, doc, data, write):
        """Add the clock tower and everything that moves, then bake the lamplight.

        `write` stores a collection of meshes and returns the nodes of each owner.
        """
        self.doc, self.data, self.clip = doc, data, dict(name="Steampunk city", samplers=[], channels=[])
        m = city.Meshes()
        for look in ("Brass", "Copper"):
            self.gear(m, look)
        made = write(m)
        self.stock = {name: [dict(doc["nodes"][i]) for i in nodes] for name, nodes in made.items()}
        self.spare = [i for nodes in made.values() for i in nodes]
        self.unroot(self.spare)
        for j, (spot, face, r, turns, look) in enumerate(self.gears):
            self.place_gear(f"Factory gear {j + 1:02d}", look, spot, face, r, turns)
        tower = self.tower(write)
        m = city.Meshes()
        self.model_trains(m) if self.railway else None
        self.model_airship(m)
        made = write(m)
        self.stock = {name: [dict(doc["nodes"][i]) for i in nodes] for name, nodes in made.items()}
        self.spare = [i for nodes in made.values() for i in nodes]
        self.unroot(self.spare)
        if self.railway:
            self.run_trains()
        self.fly_airships(tower)
        # Nodes that only held a template turn into plain markers, because indices must stay put.
        for i in self.spare:
            doc["nodes"][i] = dict(name="Template")
        if self.clip["channels"]:
            doc["animations"] = [self.clip]
        if self.on:
            self.bake()
        self.facts.update(lamps=len(self.lamps), tallest_m=round(max(tower, self.tallest), 1))

    def unroot(self, nodes):
        top = self.doc["scenes"][0]["nodes"]
        for i in nodes:
            top.remove(i)

    def node(self, **k):
        """Add a node for use as a child. Reuse the ones that held the templates."""
        if self.spare:
            i = self.spare.pop()
            self.doc["nodes"][i] = k
            return i
        self.doc["nodes"].append(k)
        return len(self.doc["nodes"]) - 1

    def copies(self, kind):
        return [self.node(**x) for x in self.stock[kind]]

    def move(self, node, path, times, values):
        """Animate a node. It also rests at the first key, for programs that do not play clips."""
        self.doc["nodes"][node][path] = np.asarray(values[0], float).tolist()
        if self.s["motion"] == "on":
            add_track(self.doc, self.data, self.clip, node, path, times, values)

    def spin(self, node, axis, turns):
        n = max(4, int(abs(turns) * 4)) + 1
        angles = np.linspace(0, turns * 2 * np.pi, n)
        self.move(node, "rotation", np.linspace(0, LOOP, n), [turn(axis, a) for a in angles])

    def gear(self, m, look, teeth=22):
        """A spoked gear with a radius of 1, around Z."""
        n, name, z = teeth * 4, "Gear " + look, 0.08
        a = np.arange(n) / n * 2 * np.pi
        def circle(r, h, a=a):
            return np.column_stack([r * np.cos(a), r * np.sin(a), np.full(len(a), h)])
        r = np.where(np.arange(n) % 4 < 2, 1.0, 0.86)
        solid(m, name, look, shapes.rings([circle(r, -z), circle(r, z), circle(0.68, z), circle(0.68, -z)], loop=True), 0.9, 30)
        v, f = shapes.box([0.1, 0.72, -0.055, 0.055, -0.05, 0.05])
        for t in np.arange(6) * np.pi / 3:
            solid(m, name, look, (v @ np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]), f), 0.9)
        solid(m, name, look, shapes.rings([circle(0.2, h, a[::4]) for h in (-0.13, 0.13)]), 0.9)

    def place_gear(self, name, look, spot, face, r, turns):
        wheel = self.node(name=name + " wheel", mesh=self.stock["Gear " + look][0]["mesh"], scale=[float(r)] * 3)
        self.spin(wheel, [0, 0, 1], turns)
        return root(self.doc, dict(name=name, translation=[float(q) for q in spot],
                                   rotation=turn(GAP, np.arctan2(face[0], face[1])), children=[wheel]))

    def tower(self, write):
        """Build the clock tower around the origin, then set it on the plaza. Return its height."""
        m, name = city.Meshes(), "Tower body"  # The name of the whole belongs to its parent.
        mark = city.Lot(np.zeros(2), np.array([0.0, 1.0]), 16, 16)
        corners = [(a, b) for a in (-1, 1) for b in (-1, 1)]
        y = KERB
        for size in (24, 21, 18.5):
            city.crate(m, name, "Trim", mark.box(size, size), y, y + 0.6, 4.0)
            y += 0.6
        for size, metal, high in ((16, "Brass", 0.9), (14, "Copper", 0.9)):
            m.wall(name, "Tower facade", mark.box(size, size), y, y + 21, (16.0, 28.0), (0, 0))
            band(m, name, metal, mark.box(size, size), 0.7, y + 20.8, y + 21 + high)
            y += 21 + high
        for a, b in corners:
            lathe(m, name, "Brass", a * 8.1, b * 8.1, [(0.9, KERB + 1.8), (0.7, KERB + 22.5), (1.1, KERB + 23), (0.3, KERB + 25), (0, KERB + 27)], 10)
            lathe(m, name, "Copper", a * 7.1, b * 7.1, [(0.55, KERB + 23), (0.55, y)], 9)
            lathe(m, name, "Iron", a * 6.2, b * 6.2, [(0.8, y), (0.8, y + 10.4)], 10)
        room = y + 5.2  # An open gear room around a glowing core.
        lathe(m, name, "Skylight", 0, 0, [(2.6, y), (2.6, y + 10.4)], 20, 3.4)
        y += 10.4
        band(m, name, "Brass", mark.box(14, 14), 0.9, y - 0.2, y + 1.1)
        y += 1.1
        face = y + 7.2
        m.wall(name, "Trim", mark.box(14, 14), y, y + 14.4, (4.0, 4.0))
        y += 14.4
        band(m, name, "Copper", mark.box(14, 14), 1.0, y - 0.2, y + 1.0)
        y += 1.0
        q = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        for t in np.arange(4) * np.pi / 2:
            out, side = np.array([np.sin(t), 0, np.cos(t)]), np.array([np.cos(t), 0, -np.sin(t)])
            middle = GAP * face + out * 7.12
            def disc(r, o):
                return middle + out * o + r * (np.cos(q)[:, None] * side + np.sin(q)[:, None] * GAP)
            panel(m, name, "Clock", disc(5.9, 0), out, np.stack([0.5 + 0.5 * np.cos(q), 0.5 - 0.5 * np.sin(q)], 1))
            rim = disc(6.15, 0.2)
            tube(m, name, "Brass", np.vstack([rim, rim[:2]]), 0.38, 8)
            for angle, long, wide in ((-np.pi / 6, 5.0, 0.17), (-np.pi / 72, 3.3, 0.28)):  # Five to midnight.
                along = np.sin(angle) * side + np.cos(angle) * GAP
                across = np.cos(angle) * side - np.sin(angle) * GAP
                solid(m, name, "Iron", shapes.rings([[middle + out * o + along * a + across * b for a, b in (
                    (-0.9, wide), (-0.9, -wide), (long, -wide * 0.35), (long, wide * 0.35))] for o in (0.18, 0.34)]))
        slope(m, name, "Verdigris", mark.box(14.6, 14.6), mark.box(7, 7), y, y + 9)
        y += 9
        band(m, name, "Brass", mark.box(7, 7), 0.4, y - 0.2, y + 0.6)
        y += 0.6
        m.wall(name, "Window glow", mark.box(5, 5), y, y + 4.5, (4.0, 4.0))
        for a, b in corners:
            lathe(m, name, "Brass", a * 2.9, b * 2.9, [(0.3, y), (0.3, y + 4.5)], 8)
        y += 4.5
        band(m, name, "Brass", mark.box(6.6, 6.6), 0.3, y, y + 0.6)
        slope(m, name, "Verdigris", mark.box(7, 7), mark.box(0.3, 0.3), y + 0.6, y + 17.6)
        y += 17.6
        lathe(m, name, "Brass", 0, 0, [(0.5, y - 1), (0.5, y), (0.12, y + 0.5), (0.1, y + 4)], 8)
        for k in range(4):
            lathe(m, name, "Copper", 0, 0, [(0.2, y + 1 + k * 0.7), (0.9 - k * 0.12, y + 1.2 + k * 0.7), (0.2, y + 1.4 + k * 0.7)], 14)
        ball = [(1.1 * np.sin(t) * (0 < t < 3.14), y + 5 - 1.1 * np.cos(t)) for t in np.linspace(0, np.pi, 9)]
        lathe(m, name, "Aether", 0, 0, ball, 14)
        parts = write(m)[name]
        for a, t in enumerate(np.arange(4) * np.pi / 2):
            out, side = np.array([np.sin(t), np.cos(t)]), np.array([np.cos(t), -np.sin(t)])
            for j, (x, h, r, turns, look) in enumerate(((-1.7, 0.3, 3.9, 4, "Brass"), (3.55, -1.9, 1.95, -8, "Copper"), (3.1, 2.9, 1.55, -10, "Brass"))):
                p = out * (5.5 + 0.45 * (j % 2)) + side * x
                parts.append(self.place_gear(f"Tower gear {a + 1}{'abc'[j]}", look, (p[0], room + h, p[1]), out, r, turns))
        self.unroot(parts)
        root(self.doc, dict(name="Clock tower", translation=[float(self.center[0]), 0.0, float(self.center[1])], scale=[self.scale] * 3, children=parts))
        return (y + 6.1) * self.scale

    def model_trains(self, m):
        def wheels(name, spots, r):
            a = np.linspace(0, 2 * np.pi, 14, endpoint=False)
            for z in spots:
                for x in (-0.85, 0.85):
                    solid(m, name, "Iron", shapes.rings([np.stack([np.full(14, x + k), r + r * np.cos(a), z + r * np.sin(a)], 1) for k in (-0.08, 0.08)]), 2.0)

        o = "Locomotive"
        loft(m, o, "Copper", [(-6.2, 0, 2.3, 1.05, 1.05, 2), (2.6, 0, 2.3, 1.15, 1.15, 2)], 20)
        for z in (-6.2, -3.6, -1, 1.6):
            loft(m, o, "Brass", [(z - 0.1, 0, 2.3, 1.2, 1.2, 2), (z + 0.1, 0, 2.3, 1.2, 1.2, 2)], 20)
        loft(m, o, "Iron", [(-6.7, 0, 2.3, 0.8, 0.8, 2), (-6.2, 0, 2.3, 1.05, 1.05, 2)], 20)
        loft(m, o, "Lamp glass", [(-7.05, 0, 3.0, 0.3, 0.3, 2), (-6.7, 0, 3.0, 0.34, 0.34, 2)], 12)
        lathe(m, o, "Iron", 0, -5.1, [(0.34, 3.2), (0.3, 4.6), (0.62, 5.3), (0.62, 5.5), (0.4, 5.5), (0, 5.3)], 12)
        for z in (-2.3, 0.4):
            lathe(m, o, "Brass", 0, z, [(0.5, 3.2), (0.5, 3.8), (0.3, 4.15), (0, 4.25)], 12)
        sides_of(m, o, "Carriage", -1.35, 1.35, 1.2, 4.3, 2.6, 5.6)
        box(m, o, "Iron", -1.55, 1.55, 4.3, 4.55, 2.3, 6.0)
        box(m, o, "Iron", -1.3, 1.3, 0.75, 1.2, -6.6, 5.8)
        box(m, o, "Brass", -1.25, 1.25, 0.25, 0.95, -7.5, -6.6, taper=0.3)
        wheels(o, (-5, -2.9, -0.8, 1.3, 4.2), 0.62)
        t = np.linspace(0, 1, 15)
        p = np.stack([0.5 * np.sin(t * 7) * t, 5.4 + 5.5 * (1 - np.exp(-3 * t)), -5.1 + 46 * t**1.3], 1)
        plume(m, o, p, 0.45 + 4.2 * t**0.8, [1.0, 0, 0])
        o = "Railway car"
        sides_of(m, o, "Carriage", -1.4, 1.4, 1.0, 3.9, -6, 6)
        loft(m, o, "Iron", [(-6.3, 0, 3.9, 1.55, 0.55, 3), (6.3, 0, 3.9, 1.55, 0.55, 3)], 14)
        box(m, o, "Iron", -1.35, 1.35, 0.6, 1.05, -6.4, 6.4)
        wheels(o, (-4.6, -3.2, 3.2, 4.6), 0.45)

    def run_trains(self):
        """Space equal trains evenly. Each ends where another began, so the loop has no seam."""
        count = max(1, min(6, round(self.lap / 800)))
        ahead = max(1, round(20 * LOOP / (self.lap / count))) * self.lap / count
        keys = np.linspace(0, LOOP, 241)
        for i in range(count):
            for c in range(6):
                name = f"Train {i + 1} " + (f"car {c}" if c else "locomotive")
                p, d = self.on_track(i * self.lap / count + keys / LOOP * ahead - c * 13.6 - (c > 0))
                body = root(self.doc, dict(name=name, children=self.copies("Railway car" if c else "Locomotive")))
                self.move(body, "translation", keys, np.column_stack([p[:, 0], np.full(241, DECK + 0.18), p[:, 1]]))
                self.move(body, "rotation", keys, [turn(GAP, np.arctan2(-x, -z)) for x, z in d])
        self.facts["trains"] = count

    def model_airship(self, m):
        """A ribbed airship, 88 m long with its nose at -Z, a propeller and a searchlight."""
        o, half, r = "Airship", 44.0, 11.5
        z = np.linspace(-1, 1, 23)
        size = r * np.sqrt(np.clip(1 - abs(z * 0.995) ** 2.5, 0, 1)) * (1 - 0.10 * z) + 0.25
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        solid(m, o, "Canvas", shapes.rings([np.stack([q * np.cos(a), q * np.sin(a), np.full(24, k * half)], 1) for k, q in zip(z, size)]), 8.0, 60)
        a = np.linspace(0, 2 * np.pi, 33)
        for i in range(3, 20, 4):
            tube(m, o, "Brass", np.column_stack([(size[i] + 0.1) * np.cos(a), (size[i] + 0.1) * np.sin(a), np.full(33, z[i] * half)]), 0.2, 5)
        for t in np.arange(8) * np.pi / 4 + 0.39:
            tube(m, o, "Brass", np.column_stack([(size + 0.08) * np.cos(t), (size + 0.08) * np.sin(t), z * half]), 0.13, 4)
        loft(m, o, "Brass", [(-46.5, 0, 0, 0.1, 0.1, 2), (-44.5, 0, 0, 1.2, 1.2, 2), (-42.6, 0, 0, 4.3, 4.3, 2)], 20)
        sides_of(m, o, "Gondola", -2.6, 2.6, -16.6, -13.1, -14, 13)
        box(m, o, "Iron", -2.3, 2.3, -17.5, -16.6, -15, 13.5)
        box(m, o, "Copper", -2.9, 2.9, -13.1, -12.6, -14.5, 13.5)
        loft(m, o, "Brass", [(-17.5, 0, -15.4, 0.5, 0.5, 2.4), (-14, 0, -14.9, 2.55, 1.8, 3)], 18)
        for k in (-11, -3, 5, 12):
            for x in (-2.2, 2.2):
                tube(m, o, "Iron", [(x, -12.7, k), (x * 1.7, -9.5, k)], 0.11, 5)
        for s in (-1, 1):
            solid(m, o, "Copper", shapes.blade([(0, s * 6, 26, 15, 0.5), (0, s * 17.5, 34, 9, 0.25)], "x"))
            solid(m, o, "Copper", shapes.blade([(s * 6, 0, 26, 15, 0.5), (s * 17.5, 0, 34, 9, 0.25)], "y"))
            for k in (-7, 9):
                loft(m, o, "Copper", [(k + b, s * 7.4, -14.5, c, c, 2) for b, c in ((-2, 0.5), (-0.8, 1), (2, 0.85), (2.6, 0.3))], 14)
                tube(m, o, "Iron", [(s * 2.5, -14.8, k), (s * 6.6, -14.5, k)], 0.22, 6)
            lathe(m, o, "Red lamp" if s < 0 else "Aether", s * 7.4, -7, [(0, -13.5), (0.28, -13.25), (0, -13)], 6)
        box(m, o, "Lamp glass", -0.5, 0.5, -17.9, -17.5, -12.5, -11.5)
        o = "Propeller"
        v, f = shapes.box([0.2, 2.6, -0.28, 0.28, -0.05, 0.05])
        v[:, 2] += v[:, 1] * 0.5  # Pitch of the blades.
        for t in np.arange(4) * np.pi / 2:
            solid(m, o, "Brass", (v @ np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]), f), 2.0)
        loft(m, o, "Brass", [(-0.3, 0, 0, 0.1, 0.1, 2), (0.2, 0, 0, 0.38, 0.38, 2)], 10)
        if self.on:
            a, i = np.linspace(0, 2 * np.pi, 25), np.arange(24)
            p = np.vstack([np.column_stack([q * np.cos(a), np.full(25, h), q * np.sin(a)]) for q, h in ((0.5, 0), (15, -125))])
            m.put("Searchlight", "Beam", p, np.tile(np.column_stack([np.cos(a), 0 * a, np.sin(a)]), (2, 1)),
                  np.vstack([np.column_stack([a / (2 * np.pi), np.full(25, q)]) for q in (0.0, 1.0)]),
                  np.vstack([np.stack([i, i + 1, i + 25], 1), np.stack([i + 1, i + 26, i + 25], 1)]))

    def fly_airships(self, tower):
        """Circle four airships above every roof. One carries a camera."""
        reach = float(np.clip(self.s["radius_m"] / PRESET["radius_m"], 0.6, 1.3))
        lift = max(0.0, max(tower, self.tallest) - 111)
        cameras = self.doc.setdefault("cameras", [])
        def lens(name, yfov, near):
            cameras.append(dict(type="perspective", name=name, perspective=dict(yfov=yfov, znear=near, zfar=6000.0, aspectRatio=16 / 9)))
            return len(cameras) - 1
        for j, (r, h, start, way, beam, size) in enumerate(((205, 138, 0.4, 1, True, 1.0), (330, 172, 2.6, -1, True, 1.15),
                                                            (265, 200, 4.4, 1, False, 0.8), (430, 150, 5.6, 1, False, 0.95))):
            name, parts = f"Airship {j + 1}", self.copies("Airship")
            for s in (-1, 1):
                for z in (-7, 9):
                    blades = self.node(name=name + " propeller", translation=[s * 7.4, -14.5, z + 2.9], children=self.copies("Propeller"))
                    self.spin(blades, [0, 0, 1], 60 * s)
                    parts.append(blades)
            if beam and self.on:
                parts.append(self.node(name=name + " searchlight", translation=[0, -17.8, -12], rotation=turn([1, 0, 0], 0.28), children=self.copies("Searchlight")))
            if j == 0:
                aim = Rotation.from_euler("YX", [-0.18, -0.20]).as_quat().tolist()
                parts.append(self.node(name="Airship view", camera=lens("Airship view", 0.9, 0.5), translation=[-24, 9, 62], rotation=aim))
            hull = self.node(name=name + " hull", translation=[r * reach, 0, 0], rotation=turn(GAP, 0 if way > 0 else np.pi), scale=[size] * 3, children=parts)
            pivot = root(self.doc, dict(name=name, translation=[float(self.center[0]), h + lift, float(self.center[1])], children=[hull]))
            # The nose points along -Z at +X, so a positive turn flies forward.
            self.move(pivot, "rotation", np.linspace(0, LOOP, 33), [turn(GAP, start + way * a) for a in np.linspace(0, 2 * np.pi, 33)])
        spot, look = np.array([265 * reach, 112 + lift, 390 * reach]), np.array([-10, 52 + lift / 2, 0])
        z = (spot - look) / np.linalg.norm(spot - look)
        x = np.cross(GAP, z) / np.linalg.norm(np.cross(GAP, z))
        root(self.doc, dict(name="Skyline", camera=lens("Skyline", 0.74, 0.3), translation=spot.tolist(),
                            rotation=Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat().tolist()))

    def bake(self, size=4096):
        """Light the ground around lamps and shops with one picture, on a second set of UVs."""
        half = min(self.s["extent_m"], 1.2 * self.s["radius_m"])
        px, img = 2 * half / size, np.zeros((size, size), np.float32)

        def shine(p, much):
            q = ((p + half) / px).astype(int)
            q = q[((q >= 0) & (q < size)).all(1)]
            np.add.at(img, (q[:, 1], q[:, 0]), much)

        shine(self.lamps, 1.0)
        if self.railway:
            shine(self.on_track(self.posts[::2], 2.9)[0], 0.8)
        t = np.linspace(0.05, 0.95, 10)[:, None]
        for lot, much in self.glow:
            p = np.vstack([a + (b - a) * t for a, b in zip(lot.quad, np.roll(lot.quad, -1, 0))])
            shine(p + (p - lot.center) * 0.06, 0.13 * much)
        a = np.linspace(0, 2 * np.pi, 40)
        shine(self.center + 14 * self.scale * np.stack([np.cos(a), np.sin(a)], 1), 0.3)
        k = np.arange(-int(34 / px), int(34 / px) + 1) * px
        d2 = k[:, None] ** 2 + k[None] ** 2
        pool = (1 + d2 / 4.2**2) ** -1.5 * np.clip(1 - np.sqrt(d2) / 34, 0, 1)
        light = 1 - np.exp(-0.85 * np.maximum(fftconvolve(img, pool.astype(np.float32), mode="same"), 0))
        light = light * np.clip(1 + self.dice(8).normal(0, 0.07, (size, size)), 0.7, 1.3)
        rim = np.clip((half - abs((np.arange(size) + 0.5) * px - half)) / 20, 0, 1)
        light = light * np.minimum(rim[:, None], rim[None])
        color = np.sqrt(np.clip(light[..., None] * [1, 0.70, 0.36], 0, 1)) * 255
        baked = shapes.add_image(self.doc, self.data, Image.fromarray(color.astype(np.uint8)), 82)
        for node in self.doc["nodes"]:
            tint = LAMPLIT.get(node.get("name"))
            if tint and "mesh" in node:
                part = self.doc["meshes"][node["mesh"]]["primitives"][0]
                p = accessor(self.doc, self.data, part["attributes"]["POSITION"])
                part["attributes"]["TEXCOORD_1"] = store(self.doc, self.data, (p[:, [0, 2]] + half) / (2 * half), "VEC2", target=34962)
                material = self.doc["materials"][part["material"]]
                shapes.emit(self.doc, material, tint, 0.5 * self.s["glow"])
                material["emissiveTexture"] = dict(baked, texCoord=1)
