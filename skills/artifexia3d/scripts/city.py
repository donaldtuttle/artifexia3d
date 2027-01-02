"""Build a city with radial-organic streets, districts and textured buildings, in meters.

Tracing blocks around a street network, filling lots along each side and the skyline rule are
ported from citygen (https://github.com/hxtnv/citygen, MIT License, Copyright (c) 2026 hxtnv).
See THIRD_PARTY_NOTICES.md. The street plan, meshes, UVs and textures are new.
"""

import argparse
import importlib
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

import city_materials as looks
import shapes
from art_scene import add_mesh, add_options, root, run

def find_styles():
    """Find the style files: city_NAME.py with a PRESET and a class Style.

    They live next to this file, or in the folder that ARTIFEXIA3D_STYLES names. Only their text
    is read here. A style runs when somebody asks for it.
    """
    found, own = {"modern": Path(__file__).resolve()}, Path(__file__).resolve().parent
    for folder in (own, *([Path(os.environ["ARTIFEXIA3D_STYLES"]).resolve()] if os.environ.get("ARTIFEXIA3D_STYLES") else [])):
        for path in sorted(folder.glob("city_*.py")):
            name = path.stem[5:]
            text = path.read_text("utf-8", errors="replace")
            if re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name) and re.search(r"^PRESET\s*=", text, re.M) and re.search(r"^class Style\b", text, re.M):
                found.setdefault(name, path)
    return found


STYLE_FILES = find_styles()
DEFAULTS = dict(
    style="modern", seed=7, radius_m=620.0, block_m=92.0, avenues=7, organic=0.7, merge=0.18, avenue_m=24.0, street_m=12.0,
    sidewalk_m=3.5, core=0.34, max_height_m=170.0, parks=0.1, industry=0.15, trees=1400, lit=0.0, glow=1.5,
    downtown_colors="#7F98A8,#A89B88,#5E6B74", midtown_colors="#9A5B47,#B79B7C,#A7A29A",
    house_colors="#E6E0D3,#C9B89A,#8FA3AD", industry_colors="#A9AFB2,#B8A88E", split="district",
    motion="on", texture=1024, extent_m=1300.0,
)
NOTES = dict(
    style="modern is glass, concrete and brick today. steampunk is Victorian brick and copper by gaslight, with a "
          "clock tower, factories, trains and airships. cyberpunk is neon towers, signs, holograms and air cars. Each style "
          "has its own defaults for the settings below",
    seed="Variation of streets, districts and buildings. Every seed is another city",
    radius_m="Radius of the built-up area, 250 to 1500",
    block_m="Typical distance between streets, 70 to 160",
    avenues="Wide streets that run from the center out into the land, 3 to 12",
    organic="Bends in the streets and outline. 0 is a perfect wheel, 1 is an old town",
    merge="Share of streets left out, which joins blocks, 0 to 0.5",
    avenue_m="Width of avenues and ring boulevards between kerbs",
    street_m="Width of the other streets between kerbs",
    sidewalk_m="Width of the sidewalks",
    core="Radius of downtown as a share of the city, 0 to 0.7",
    max_height_m="Height of the tallest towers, 15 to 600",
    parks="Share of the outer blocks that become parks, 0 to 1",
    industry="Share of the circle around the center that is industrial in the outer city, 0 to 0.5",
    trees="Largest number of trees, 0 to 10000",
    lit="Share of lit windows, 0 to 1. Use 0 for daylight and about 0.35 for dusk",
    glow="Brightness of lit windows. Above about 2 blooms in viewers that support emissive strength",
    downtown_colors="Facade colors downtown, 1 to 6, comma-separated. Each is its own material",
    midtown_colors="Facade colors of the shops and apartments around downtown, 1 to 6",
    house_colors="Facade colors of the houses, 1 to 6",
    industry_colors="Facade colors of the industrial halls, 1 to 6",
    split="One mesh per district and material, one part per block, or one part per building",
    motion="off parks the trains and airships of a moving style, which flight.py needs",
    texture="Facade texture pixels per side",
    extent_m="Distance from the center to the edge of the land",
)
CHOICES = dict(style=list(STYLE_FILES), motion=["on", "off"], split=["district", "block", "building"], texture=[256, 512, 1024, 2048])
ROUTE = "City route"  # Node that flight.py and scatter.py read.

KERB, CROSS, MARGIN = 0.15, 3.5, 0.8  # Kerb height, crosswalk length and its gap to the corner.
SHOP = 4.6  # Height of a shop floor.
# Setback, gap, width and depth in window bays, and the size of one bay and story in meters.
PLANS = dict(
    Downtown=dict(setback=(0.4, 2.0), gap=(0.6, 5.0), wide=(5, 11), deep=(5, 9), bay=3.2, floor=3.8, inside=True),
    Midtown=dict(setback=(0.3, 0.8), gap=(0.1, 1.2), wide=(4, 9), deep=(4, 5), bay=3.2, floor=3.5, inside=False),
    Residential=dict(setback=(3.5, 6.5), gap=(3.0, 6.0), wide=(3, 5), deep=(3, 4), bay=2.8, floor=3.0, inside=False),
    Industrial=dict(setback=(4.0, 8.0), gap=(6.0, 12.0), wide=(4, 9), deep=(3, 5), bay=6.0, floor=5.0, inside=True),
)
STYLES = dict(Downtown=("curtain", "ribbon", "curtain"), Midtown=("punched", "punched", "ribbon"),
              Residential=("house",), Industrial=("shed",))
SETTING = dict(Downtown="downtown_colors", Midtown="midtown_colors", Residential="house_colors",
               Industrial="industry_colors")


# Plane geometry. Points are [x, z], and a positive area has its inside on the left.


def area(p):
    q = np.roll(p, -1, 0)
    return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() / 2)


def inside(poly, points):
    """Tell which points lie in a polygon."""
    a, b, p = poly[None], np.roll(poly, -1, 0)[None], np.asarray(points, float)[:, None]
    up = (a[..., 1] > p[..., 1]) != (b[..., 1] > p[..., 1])
    run = np.where(up, b[..., 1] - a[..., 1], 1)
    x = a[..., 0] + (p[..., 1] - a[..., 1]) * (b[..., 0] - a[..., 0]) / run
    return ((p[..., 0] < x) & up).sum(1) % 2 == 1


def tidy(p, gap=1e-3):
    """Drop neighbors that share a place."""
    return p[np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > gap]


def inset(p, d):
    """Move every side inward by d, keeping the number of points."""
    e = np.roll(p, -1, 0) - p
    n = np.stack([-e[:, 1], e[:, 0]], 1) / np.linalg.norm(e, axis=1, keepdims=True)
    m = n + np.roll(n, 1, 0)
    return p + m * (2 * d / np.maximum((m * m).sum(1), 0.5))[:, None]


def triangles(p):
    """Cut a simple polygon into triangles by clipping its ears."""
    left, out = list(range(len(p))), []
    while len(left) > 3:
        ids = np.array(left)
        b, a, c = p[ids], p[np.roll(ids, 1)], p[np.roll(ids, -1)]
        u, v = b - a, c - b
        turn = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        size = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12
        # Round ears first keeps the triangles from getting needlessly thin.
        order = np.argsort(np.where(turn > 1e-9 * size, np.linalg.norm(c - a, axis=1), np.inf), kind="stable")
        dull = b[turn <= 1e-9 * size]
        for i in order:
            if turn[i] <= 1e-9 * size[i]:
                raise ValueError("A block outline crosses itself")
            if len(dull):
                hit = np.ones(len(dull), bool)
                for s, t in ((a[i], b[i]), (b[i], c[i]), (c[i], a[i])):
                    w = t - s
                    hit &= w[0] * (dull[:, 1] - s[1]) - w[1] * (dull[:, 0] - s[0]) >= -1e-9
                at = (np.abs(dull[:, None] - np.stack([a[i], b[i], c[i]])[None]).sum(-1) < 1e-9).any(1)
                if (hit & ~at).any():
                    continue
            n = len(left)
            out.append([left[i - 1], left[i], left[(i + 1) % n]])
            del left[i]
            break
        else:
            raise ValueError("A block outline crosses itself")
        # Points on a straight run would stay as flat corners, so let them go.
    return np.array([*out, left])


def upright(corners):
    """Stop if a level triangle is turned over, which means that it covers its neighbor."""
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    if (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < -1e-3).any():
        raise ValueError("The ground folds over itself")


def apart(a, b):
    """Separating axis test for two convex outlines."""
    for p in (a, b):
        e = np.roll(p, -1, 0) - p
        n = np.stack([-e[:, 1], e[:, 0]], 1)
        s, t = a @ n.T, b @ n.T
        if ((s.max(0) <= t.min(0)) | (t.max(0) <= s.min(0))).any():
            return True
    return False


def straight(p, tolerance=0.6):
    """Merge the nearly straight runs of a closed outline (Douglas-Peucker)."""
    def cut(i, j):
        if j - i < 2:
            return [i]
        a, e = q[i], q[j] - q[i]
        d = abs((q[i + 1 : j] - a) @ np.array([e[1], -e[0]])) / (np.linalg.norm(e) or 1)
        k = int(d.argmax())
        return [i] if d[k] <= tolerance else cut(i, i + 1 + k) + cut(i + 1 + k, j)
    q = np.vstack([p, p[:1]])
    far = int(np.linalg.norm(p - p[0], axis=1).argmax())
    return p[cut(0, far) + cut(far, len(p))]


# Streets


class Plan:
    """A wheel of rings and spokes, bent by smooth waves. Spokes double as the rings widen."""

    def __init__(self, s, rng, ease=1.0):
        self.s, R, B = s, s["radius_m"], s["block_m"]
        amount = s["organic"] * ease
        self.edge, self.far = R, s["extent_m"]
        # Smooth waves push every street the same way at the same place, so none can cross.
        self.wave = rng.normal(size=(6, 2))
        self.wave *= (2 * np.pi / (R * rng.uniform(0.55, 1.5, 6)) / np.linalg.norm(self.wave, axis=1))[:, None]
        self.push, self.phase = rng.normal(size=(6, 2)), rng.uniform(0, 2 * np.pi, 6)
        self.lobe = rng.normal(size=4) / np.array([1.2, 2, 3, 4]), rng.uniform(0, 2 * np.pi, 4)
        self.bend = 1.0
        g = np.stack(np.meshgrid(*[np.linspace(-R, R, 41)] * 2), -1).reshape(-1, 2)
        J = np.einsum("pw,wi,wj->pij", np.cos(g @ self.wave.T + self.phase), self.push, self.wave)
        self.bend = 0.42 * amount / np.linalg.norm(J, 2, axis=(1, 2)).max()
        self.lump = 0.2 * amount / abs(self.lobes(np.linspace(0, 2 * np.pi, 400), 1)).max()

        # Rings, with ring K at the edge of the city and ring K + 1 at the edge of the land.
        first = max(0.62 * B, 1.25 * s["avenues"] * (s["avenue_m"] + 14) / (2 * np.pi))
        count = max(2, round((R - first) / B))
        gap = rng.uniform(1 - 0.22 * amount, 1 + 0.22 * amount, count)
        self.radii = np.r_[first, first + np.cumsum(gap) / gap.sum() * (R - first), self.far]
        self.K = K = count
        # Spokes: [angle, first ring, is an avenue].
        turn = rng.uniform(0, 2 * np.pi)
        step = 2 * np.pi / s["avenues"]
        jitter = rng.uniform(-0.14, 0.14, s["avenues"]) * amount * step
        spokes = [[turn + i * step + j, 0, True] for i, j in enumerate(jitter)]
        for k in range(1, K):
            order = sorted(range(len(spokes)), key=lambda j: spokes[j][0])
            if self.radii[k] * 2 * np.pi / len(spokes) > 1.5 * B:
                for i, j in enumerate(order):
                    a = spokes[j][0]
                    b = spokes[order[(i + 1) % len(order)]][0] + 2 * np.pi * (i + 1 == len(order))
                    spokes.append([a + (b - a) * (0.5 + rng.uniform(-0.1, 0.1) * amount), k, False])
        self.spokes = spokes
        self.boulevards = {k for k in range(K + 1) if k % 3 == 2} or {1}
        self.build(rng)

    def lobes(self, a, scale):
        size, phase = self.lobe
        return scale * (size * np.cos(np.asarray(a)[..., None] * np.arange(1, 5) + phase)).sum(-1)

    def place(self, r, a):
        """Turn a radius and angle on the wheel into a bent [x, z] place."""
        r, a = np.broadcast_arrays(np.asarray(r, float), np.asarray(a, float))
        t = np.clip((r - self.edge) / (0.9 * self.far - 0.9 * self.edge), 0, 1)
        calm = 1 - t * t * (3 - 2 * t)  # Fades out over the land.
        q = np.clip(r / self.edge, 0, 1)
        rr = r * (1 + self.lobes(a, self.lump) * q * q * calm)
        p = np.stack([rr * np.cos(a), rr * np.sin(a)], -1)
        return p + (np.sin(p @ self.wave.T + self.phase) @ self.push) * self.bend * calm[..., None]

    def half(self, street):
        kind, i = street
        if kind == "ring":
            if i > self.K:
                return 0.0
            return self.s["avenue_m" if i in self.boulevards else "street_m"] / 2
        return self.s["avenue_m" if self.spokes[i][2] else "street_m"] / 2

    def build(self, rng):
        """Lay the streets between nodes [ring, spoke], then leave some out to join blocks."""
        K, spokes = self.K, self.spokes
        ring = [sorted((j for j, s in enumerate(spokes) if (s[1] <= k if k <= K else s[2])),
                       key=lambda j: spokes[j][0]) for k in range(K + 2)]
        edges = {}
        for k, members in enumerate(ring):
            for i, j in enumerate(members):
                n = members[(i + 1) % len(members)]
                end = spokes[n][0] + 2 * np.pi * (i + 1 == len(members))
                edges["ring", k, j] = ((k, j), (k, n), spokes[j][0], end)
        for j, (_, start, avenue) in enumerate(spokes):
            for k in range(start, K + avenue):
                edges["spoke", j, k] = ((k, j), (k + 1, j), self.radii[k], self.radii[k + 1])

        # Only leave out an edge whose ends stay on a street that runs straight past.
        used = set()
        options = [e for e in edges if (e[0] == "ring" and 0 < e[1] < K and e[1] not in self.boulevards)
                   or (e[0] == "spoke" and not spokes[e[1]][2])]
        for i in rng.permutation(len(options)):
            e, roll = options[i], rng.random()
            a, b = edges[e][:2]
            def through(node):
                k, j = node
                if e[0] == "ring":
                    return ("spoke", j, k - 1) in edges and ("spoke", j, k) in edges
                m = ring[k]
                return ("ring", k, j) in edges and ("ring", k, m[m.index(j) - 1]) in edges
            if roll < self.s["merge"] and not {a, b} & used and through(a) and through(b):
                del edges[e]
                used |= {a, b}
        self.edges = [Edge(self, e, *v) for e, v in edges.items()]


class Edge:
    """One street between two nodes, measured along its real length."""

    def __init__(self, plan, key, a, b, t0, t1):
        self.street, self.ends, self.half = key[:2], (a, b), plan.half(key[:2])
        ring, i = key[0] == "ring", key[1]
        trace = (lambda t: plan.place(plan.radii[i], t)) if ring else (lambda t: plan.place(t, plan.spokes[i][0]))
        span = (t1 - t0) * (plan.radii[i] if ring else 1)
        t = np.linspace(t0, t1, max(9, int(span / 1.5)))
        h = (t1 - t0) * 1e-3
        self.points = trace(t)
        d = trace(t + h) - trace(t - h)
        self.left = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
        self.far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.length = self.far[-1]


class Way:
    """An edge walked in one direction. Its block lies on the left."""

    def __init__(self, edge, back):
        self.edge, self.back = edge, back
        self.street, self.half, self.length = edge.street, edge.half, edge.length
        self.start, self.end = edge.ends[::-1] if back else edge.ends
        self.own = [0.0, 0.0]  # Where the kerb leaves and meets this block's corners.
        self.zone = [0.0, 0.0]  # Length of the junctions at both ends, shared by both sides.
        self.corner = [False, False]

    def at(self, s, offset=0.0):
        """Return places at distances along the way, moved left by an offset."""
        e, s = self.edge, np.asarray(s, float)
        t = e.length - s if self.back else s
        p = np.stack([np.interp(t, e.far, c) for c in e.points.T], -1)
        n = np.stack([np.interp(t, e.far, c) for c in e.left.T], -1)
        return p + n * (-offset if self.back else offset)

    def heading(self, s):
        e = self.edge
        n = np.array([np.interp(e.length - s if self.back else s, e.far, c) for c in e.left.T])
        d = np.array([n[1], -n[0]]) / np.linalg.norm(n)
        return -d if self.back else d


def blocks(plan):
    """Walk every street with the ground on the left, turning as far left as possible."""
    ways, out = {}, {}
    for e in plan.edges:
        pair = Way(e, False), Way(e, True)
        pair[0].twin, pair[1].twin = pair[::-1]
        for w in pair:
            ways[id(w)] = w
            d = w.heading(0)
            out.setdefault(w.start, []).append((np.arctan2(d[1], d[0]), w))
    for arms in out.values():
        arms.sort(key=lambda x: x[0])
    seen, found = set(), []
    for w in ways.values():
        loop = []
        while id(w) not in seen:
            seen.add(id(w))
            loop.append(w)
            arms = [x for _, x in out[w.end]]
            w = arms[arms.index(w.twin) - 1]
        if loop:
            p = np.vstack([x.at(np.linspace(0, x.length, 12)[:-1]) for x in loop])
            if area(p) > 0:
                found.append(loop)
    return found, out


def corners(plan, found, out):
    """Round every block corner, and give each junction the same size on both sides of a street."""
    radius = plan.s["sidewalk_m"] * 1.45 + 1
    for loop in found:
        for a, b in zip(loop, loop[1:] + loop[:1]):
            if a.street == b.street:
                continue
            a.corner[1] = b.corner[0] = True
            u, v = -a.heading(a.length), b.heading(0)
            c = np.clip(u @ v, -1, 1)
            sine = max(np.sqrt(1 - c * c), 0.2)
            reach = radius / np.tan(np.arccos(c) / 2) if min(a.half, b.half) else 0.5
            a.own[1] = max(0, (b.half + a.half * c) / sine) + reach
            b.own[0] = max(0, (a.half + b.half * c) / sine) + reach
    for node, arms in out.items():
        for _, w in arms:
            if len(arms) > 2 and node[0] <= plan.K:
                w.zone[0] = w.twin.zone[1] = max(w.own[0], w.twin.own[1])
    for loop in found:
        for w in loop:
            if sum(w.own) > 0.97 * w.length:
                raise ValueError("Two streets come too close. Use a larger block_m, fewer avenues or less organic")


def stations(w, step=6.0):
    """Cut a way into lengths: junction, crosswalk, road, crosswalk, junction."""
    a, b = w.zone
    marks = [0.0]
    need = [(z + MARGIN + CROSS + MARGIN) if z else 0 for z in (a, b)]
    if sum(need) + 4 < w.length:
        for z, n in zip((a, b), need):
            marks += [z, z + MARGIN, z + MARGIN + CROSS, n] if z and not marks[1:] else []
            if z and z is b and n:
                marks += [w.length - x for x in (n, z + MARGIN + CROSS, z + MARGIN, z)]
        kinds = (["bare", "bare", "cross", "bare"] if a else []) + ["road"]
        kinds += ["bare", "cross", "bare", "bare"] if b else []
        if not a and b:
            marks = [0.0] + [w.length - x for x in (need[1], b + MARGIN + CROSS, b + MARGIN, b)]
        elif a and b:
            marks = [0.0, a, a + MARGIN, a + MARGIN + CROSS, need[0]] + [
                w.length - x for x in (need[1], b + MARGIN + CROSS, b + MARGIN, b)]
    else:
        marks = [0.0, a, w.length - b] if a and b else [0.0, a] if a else [0.0, w.length - b] if b else [0.0]
        if a + b >= w.length:
            marks = [0.0, min(max(w.own[0], w.twin.own[1]), w.length)]
            marks = [0.0, w.length * a / (a + b)]
        kinds = ["bare"] * len(marks)
    marks.append(w.length)
    parts = []
    for lo, hi, kind in zip(marks, marks[1:], kinds):
        if hi - lo > 1e-6:
            n = max(1, int(np.ceil((hi - lo) / step)))
            parts.append((kind, np.linspace(lo, hi, n + 1)))
    return parts


def arc(a, b, count=6):
    """Round a corner from the end of one way to the start of the next, without its end points."""
    if not min(a.half, b.half):
        return np.empty((0, 2))
    p, q = a.at(a.length - a.own[1], a.half), b.at(b.own[0], b.half)
    u, v = a.heading(a.length - a.own[1]), b.heading(b.own[0])
    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) < 0.05:
        return np.empty((0, 2))
    m = p + u * (((q - p)[0] * v[1] - (q - p)[1] * v[0]) / det)
    t = np.linspace(0, 1, count + 2)[1:-1, None]
    w = np.sqrt(np.clip((1 - u @ v) / 2, 0.05, 1))
    w = np.sqrt(1 - w * w)  # An exact circle when both sides match.
    return ((1 - t) ** 2 * p + 2 * w * t * (1 - t) * m + t * t * q) / ((1 - t) ** 2 + 2 * w * t * (1 - t) + t * t)


# Meshes


class Meshes:
    """Collect triangles by owner and material."""

    def __init__(self):
        self.parts = {}

    def put(self, owner, look, p, n, uv, f):
        self.parts.setdefault(owner, {}).setdefault(look, []).append((p, n, uv, f))

    def flat(self, owner, look, p, y, tile, f=None):
        """Lay a polygon level, with its texture measured in meters."""
        f = triangles(p) if f is None else np.asarray(f)
        upright(p[f])
        v = np.column_stack([p[:, 0], np.full(len(p), y), p[:, 1]])
        self.put(owner, look, v, np.tile([0.0, 1, 0], (len(p), 1)), p / tile, np.asarray(f)[:, ::-1])

    def strip(self, owner, look, a, b, y, u, v):
        """Join two level lines of points. Line b is on the left of line a."""
        n = len(a)
        p = np.vstack([a, b])
        q = np.column_stack([p[:, 0], np.full(2 * n, y), p[:, 1]])
        i = np.arange(n - 1)
        f = np.vstack([np.stack([i, i + n, i + 1], 1), np.stack([i + 1, i + n, i + n + 1], 1)])
        upright(p[f[:, ::-1]])
        uv = np.vstack([np.column_stack([np.broadcast_to(x, n), v]) for x in u])
        self.put(owner, look, q, np.tile([0.0, 1, 0], (2 * n, 1)), uv, f)

    def wall(self, owner, look, p, y0, y1, tile, start=(0.0, 0.0), closed=True, slope=None):
        """Raise outward walls on a polygon. U runs along the wall and V up, in meters over `tile`.

        `slope` gives the outline at the top, for walls that lean.
        """
        top = p if slope is None else slope
        q, t = (np.roll(x, -1, 0) for x in (p, top))
        if not closed:
            p, q, top, t = p[:-1], q[:-1], top[:-1], t[:-1]
        d = q - p
        long = np.linalg.norm(d, axis=1)
        s = np.r_[0, np.cumsum(long)]
        n = len(p)
        v = np.empty((n, 4, 3))
        for k, (x, y) in enumerate(((p, y0), (q, y0), (top, y1), (t, y1))):
            v[:, k, 0], v[:, k, 1], v[:, k, 2] = x[:, 0], y, x[:, 1]
        normal = np.cross(v[:, 2] - v[:, 0], v[:, 1] - v[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        u = start[0] - np.stack([s[:-1], s[1:], s[:-1], s[1:]], 1) / tile[0]
        w = start[1] - np.broadcast_to([0, 0, y1 - y0, y1 - y0], (n, 4)) / tile[1]
        i = np.arange(n)[:, None] * 4
        f = np.vstack([i + [0, 2, 1], i + [1, 2, 3]])
        self.put(owner, look, v.reshape(-1, 3), np.repeat(normal, 4, 0), np.stack([u, w], -1).reshape(-1, 2), f)


def fan(n):
    i = np.arange(1, n - 1)
    return np.stack([np.zeros_like(i), i, i + 1], 1)


class Lot:
    """A place for one building: its center, the way it faces and its size."""

    def __init__(self, center, face, wide, deep):
        self.center, self.face, self.wide, self.deep = center, face, wide, deep
        self.side = np.array([face[1], -face[0]])
        self.quad = self.shape([[1, 1], [-1, 1], [-1, -1], [1, -1]] * np.array([wide / 2, deep / 2]))
        self.reach = np.hypot(wide, deep) / 2

    def shape(self, local):
        """Turn [across, toward the street] points into a counterclockwise outline."""
        local = np.asarray(local, float)
        p = self.center + local[:, :1] * self.side + local[:, 1:] * self.face
        return p if area(p) > 0 else p[::-1]

    def box(self, wide, deep, x=0.0, z=0.0):
        return self.shape([[x + a * wide / 2, z + b * deep / 2] for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def flat_roof(m, owner, p, y, rim=0.9, thick=0.35):
    """Close a building with a deck behind a parapet."""
    i, look, tile = inset(p, thick), "Flat roofs", (8.0, 8.0)
    m.wall(owner, look, p, y, y + rim, tile)
    m.strip(owner, look, np.vstack([p, p[:1]]), np.vstack([i, i[:1]]), y + rim, (0, thick / 8),
            np.r_[0, np.cumsum(np.linalg.norm(np.roll(p, -1, 0) - p, axis=1))] / 8)
    m.wall(owner, look, i[::-1], y, y + rim, tile)
    m.flat(owner, look, i, y, 8.0, fan(len(i)))


def crate(m, owner, look, p, y0, y1, tile=8.0, top=None):
    """A plain box or a tapered one."""
    m.wall(owner, look, p, y0, y1, (tile, tile), slope=top)
    top = p if top is None else top
    m.flat(owner, look, top, y1, tile, fan(len(top)))


def pitched_roof(m, owner, lot, wide, deep, y, rise, gable, wall, rng, x=0.0, z=0.0, across=True, over=0.5):
    """A closed gable or hip roof. Gable ends use the color of the walls."""
    w, d = wide / 2 + over * 0.6, deep / 2 + over
    tip = w if gable else max(w - d, 0.2)
    local = [[w, d], [-w, d], [-w, -d], [w, -d], [tip, 0], [-tip, 0]]
    if not across:
        local = [[b, a] for a, b in local]
    p = lot.center + np.array([[x + a, z + b] for a, b in local]) @ np.stack([lot.side, lot.face])
    v = np.column_stack([p[:, 0], [y] * 4 + [y + rise] * 2, p[:, 1]])
    middle = v.mean(0)
    slant = np.hypot(d, rise)
    for face, look in (([0, 1, 5, 4], "Shingles"), ([2, 3, 4, 5], "Shingles"), ([1, 2, 5], None), ([3, 0, 4], None),
                       ([0, 1, 2, 3], "Shingles")):
        q = v[face]
        n = np.cross(q[1] - q[0], q[2] - q[0])
        if n @ (q.mean(0) - middle) < 0:
            face, q, n = face[::-1], q[::-1], -n
        n /= np.linalg.norm(n)
        along = q[1] - q[0]
        along /= np.linalg.norm(along)
        plain = look is None and gable
        if plain:  # A bare spot between two windows.
            uv = np.column_stack([(q - q[0]) @ along, q[:, 1] - y]) * 0.0015 + [0.004, 0.93 / 8]
        elif len(face) == 4 and abs(n[1]) < 0.999:
            level = v[1] - v[0]
            level /= np.linalg.norm(level)
            uv = np.column_stack([(q - v[0]) @ level / 5, (y + rise - q[:, 1]) / rise * slant / 5])
        else:
            uv = np.column_stack([(q - q[0]) @ np.cross([0, 1, 0], n / np.linalg.norm(n)) / 5, (y + rise - q[:, 1]) / 5]) \
                if abs(n[1]) < 0.999 else q[:, [0, 2]] / 5
        m.put(owner, wall if plain else "Shingles", q, np.tile(n, (len(q), 1)), uv, fan(len(q)))


def erect(m, owner, kind, wall, lot, bays, floors, rng):
    """Model one building on its lot. Return its height."""
    plan = PLANS[kind]
    bay, floor = plan["bay"], plan["floor"]
    tile = looks.CELLS * bay, looks.CELLS * floor
    wide, deep = bays
    y = KERB

    def shaft(p, low, stories):
        start = rng.integers(0, looks.CELLS, 2) / looks.CELLS
        m.wall(owner, wall, p, low, low + stories * floor, tile, start)
        return low + stories * floor

    def shops(p):
        m.wall(owner, "Shopfronts", p, y, y + SHOP, (looks.CELLS * bay, SHOP), (rng.integers(0, 4) / 4, 1.0))
        return y + SHOP

    def plant(w, d, top, x=0.0, z=0.0):
        """Machine rooms on a flat roof."""
        for _ in range(int(rng.integers(1, 4))):
            a, b = rng.uniform(0.18, 0.4, 2) * (w, d)
            room = np.array([w - a, d - b]) / 2 - 1.2
            if min(room) > 0:
                i, j = rng.uniform(-1, 1, 2) * room
                crate(m, owner, "Flat roofs", lot.box(a, b, x + i, z + j), top, top + rng.uniform(1.6, 3.6))

    if kind == "Downtown":
        w, d, top = wide * bay, deep * bay, y
        shape = rng.choice(["slab", "tiers", "podium", "chamfer", "round"], p=[0.24, 0.28, 0.26, 0.14, 0.08])
        if floors < 9:
            shape = "slab"
        if shape in ("slab", "tiers", "podium"):
            top = shops(lot.quad)
            if shape == "slab":
                p = lot.quad
                top = shaft(p, top, floors)
            else:
                steps = [0.2] if shape == "podium" else [0.5, 0.8] if floors > 16 else [0.6]
                done = 0
                for share in [*steps, 1.0]:
                    n = max(1, round(floors * share) - done)
                    p = lot.box(w, d)
                    top = shaft(p, top, n)
                    done += n
                    if share < 1:
                        flat_roof(m, owner, p, top)
                        take = 2 if min(w, d) / bay > 5 else 1
                        if min(w, d) / bay - take < 3:
                            break
                        w, d = w - take * bay, d - take * bay
                p = lot.box(w, d)
        elif shape == "chamfer":  # The cut corners are exactly one bay wide.
            c = bay / 2**0.5
            a, b = (wide - 2) * bay / 2, (deep - 2) * bay / 2
            p = lot.shape([[a, b + c], [-a, b + c], [-a - c, b], [-a - c, -b], [-a, -b - c], [a, -b - c], [a + c, -b], [a + c, b]])
            top = shaft(p, top, floors)
            w, d = 2 * a, 2 * b
        else:
            n = int(np.pi / np.arcsin(min(1, bay / min(w, d))))
            r, t = bay / 2 / np.sin(np.pi / n), np.arange(n) / n * 2 * np.pi
            p = lot.shape(np.stack([r * np.cos(t), r * np.sin(t)], 1))
            top = shaft(p, top, floors)
            w = d = r * 1.3
        flat_roof(m, owner, p, top, 1.3)
        plant(w, d, top)
        if floors > 26 and rng.random() < 0.45:
            a = rng.uniform(0.9, 1.6)
            tall = (top - y) * rng.uniform(0.12, 0.24)
            crate(m, owner, "Flat roofs", lot.box(a, a), top, top + tall, top=lot.box(0.15, 0.15))
            return top + tall - y
    elif kind == "Midtown":
        top = shaft(lot.quad, shops(lot.quad), floors)
        flat_roof(m, owner, lot.quad, top)
        plant(wide * bay, deep * bay, top)
    elif kind == "Residential":
        w, d, wing = wide * bay, deep * bay, lot.deep > deep * bay + 0.1
        z = -bay / 2 if wing else 0.0  # The main house stands back behind its wing.
        top = shaft(lot.box(w, d, 0, z), y, floors)
        gable, pitch = rng.random() < 0.7, rng.uniform(0.34, 0.5)
        pitched_roof(m, owner, lot, w, d, top, d * pitch, gable, wall, rng, 0, z)
        if wing:
            x = (w / 2 - bay) * rng.choice([-1, 1])
            shaft(lot.box(2 * bay, bay, x, z + d / 2 + bay / 2), y, floors)
            # Its ridge runs back into the main roof.
            pitched_roof(m, owner, lot, bay + d / 2, 2 * bay, top, min(bay * 2 * pitch, d * pitch * 0.9), True, wall, rng,
                         x, z + d / 2 + bay - (bay + d / 2) / 2, across=False, over=0.4)
        return top + d * pitch - y
    else:
        w, d = wide * bay, deep * bay
        top = shaft(lot.quad, y, floors)
        if rng.random() < 0.5:
            flat_roof(m, owner, lot.quad, top)
            plant(w, d, top)
        else:
            rise = d * 0.14
            pitched_roof(m, owner, lot, w, d, top, rise, True, wall, rng, over=0.3)
            return top + rise - y
    return top - y


def fill(outline, kind, rng, roll):
    """Find lots along every side of a block, facing the street, then inside it."""
    plan, placed = PLANS[kind], []
    low, high = outline.min(0), outline.max(0)

    def size(room):
        """Pick a width that fits, in whole bays."""
        lo, hi = plan["wide"]
        hi = min(hi, int(room / plan["bay"]))
        if hi < lo:
            return None
        wide, deep = int(rng.integers(lo, hi + 1)), int(rng.integers(plan["deep"][0], plan["deep"][1] + 1))
        wing = kind == "Residential" and wide > 3 and rng.random() < 0.45
        return wide, deep, wide * plan["bay"], (deep + wing) * plan["bay"]

    def fits(lot, gap):
        middle = (lot.quad + np.roll(lot.quad, -1, 0)) / 2
        if not inside(outline, np.vstack([lot.quad, middle])).all() or inside(lot.quad, outline).any():
            return False
        big = Lot(lot.center, lot.face, lot.wide + 2 * gap, lot.deep + 2 * gap).quad
        return all(np.linalg.norm(o.center - lot.center) > o.reach + lot.reach + 1.5 * gap or apart(big, o.quad)
                   for o, _ in placed)

    sides = straight(outline)
    for a, b in zip(sides, np.roll(sides, -1, 0)):
        long = np.linalg.norm(b - a)
        if long < 8:
            continue
        along = (b - a) / long
        face = np.array([along[1], -along[0]])
        s = rng.uniform(*plan["gap"]) / 2
        for _ in range(80):
            pick = size(long - s)
            if not pick:
                break
            wide, deep, w, d = pick
            lot = Lot(a + along * (s + w / 2) - face * (rng.uniform(*plan["setback"]) + d / 2), face, w, d)
            gap = rng.uniform(*plan["gap"])
            if fits(lot, gap):
                placed.append((lot, (wide, deep)))
                s += w + gap
            else:
                s += 2
    if plan["inside"]:
        for x in np.arange(low[0] + 6, high[0] - 6, 11):
            for z in np.arange(low[1] + 6, high[1] - 6, 11):
                pick, p = size(40), np.array([x, z])
                if not inside(outline, [p])[0]:
                    continue
                q, r = sides, np.roll(sides, -1, 0)
                e = r - q
                t = np.clip(((p - q) * e).sum(1) / (e * e).sum(1), 0, 1)
                near = int(np.linalg.norm(p - q - e * t[:, None], axis=1).argmin())
                face = np.array([e[near][1], -e[near][0]]) / np.linalg.norm(e[near])
                lot, gap = Lot(p, face, *pick[2:]), rng.uniform(*plan["gap"])
                if fits(lot, gap):
                    placed.append((lot, pick[:2]))
    return placed


def tree_shape():
    """A lumpy ball of leaves on a trunk, one unit tall."""
    i = np.arange(26) + 0.5
    polar, turn = np.arccos(1 - 2 * i / 26), np.pi * (1 + 5**0.5) * i
    ball = np.stack([np.cos(turn) * np.sin(polar), np.cos(polar), np.sin(turn) * np.sin(polar)], 1)
    hull = ConvexHull(ball)
    f = hull.simplices.copy()
    q = ball[f]
    wrong = (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * q.mean(1)).sum(1) < 0
    f[wrong] = f[wrong][:, ::-1]
    return ball, f


def plant_trees(m, spots, rng):
    """Merge all trees into two meshes."""
    if not len(spots):
        return
    ball, f = tree_shape()
    n, k = len(spots), len(ball)
    tall = rng.uniform(5.5, 10.5, n)[:, None, None]
    lump = 1 + rng.uniform(-0.16, 0.16, (n, k, 1))
    base = np.column_stack([spots[:, 0], spots[:, 2], spots[:, 1]])[:, None]
    p = ball * lump * tall * [0.30, 0.34, 0.30] + base + tall * [0, 0.64, 0]
    uv = np.column_stack([np.arctan2(ball[:, 2], ball[:, 0]) / np.pi, ball[:, 1]])
    for look, mine in (("Leaves 1", np.arange(n) % 2 == 0), ("Leaves 2", np.arange(n) % 2 == 1)):
        c = int(mine.sum())
        if c:
            faces = (f[None] + np.arange(c)[:, None, None] * k).reshape(-1, 3)
            m.put("Trees", look, p[mine].reshape(-1, 3), np.tile(ball, (c, 1)), np.tile(uv, (c, 1)), faces)
    a = np.arange(5) / 5 * 2 * np.pi
    ring = np.stack([np.cos(a), np.zeros(5), np.sin(a)], 1)
    side = np.concatenate([ring, ring + [0, 1, 0]])
    p = side * tall * [0.022, 0.4, 0.022] + base
    i, j = np.arange(5), (np.arange(5) + 1) % 5
    f = np.vstack([np.stack([i, i + 5, j], 1), np.stack([j, i + 5, j + 5], 1)])
    faces = (f[None] + np.arange(n)[:, None, None] * 10).reshape(-1, 3)
    uv = np.column_stack([np.tile(a / 6.28, 2), side[:, 1]])
    m.put("Trees", "Bark", p.reshape(-1, 3), np.tile(np.vstack([ring, ring]), (n, 1)), np.tile(uv, (n, 1)), faces)


# The whole city


def zone(s, reach, turn, avenue, wedge, rng):
    """Pick the district of a block from its distance, its streets and some chance."""
    roll = rng.random()
    if reach < s["core"] and s["core"] > 0:
        return "Downtown"
    if s["industry"] and reach > 0.55 and abs((turn - wedge + np.pi) % (2 * np.pi) - np.pi) < np.pi * s["industry"]:
        return "Industrial"
    if roll < s["parks"]:
        return "Park"
    if reach < s["core"] * 1.75 or (avenue and reach < 0.8 and roll > 0.55):
        return "Midtown"
    return "Residential"


def stories(s, kind, reach, first, rng):
    """Towers rise toward the middle into a skyline."""
    roll = rng.random()
    if kind == "Downtown":
        near = np.clip(1 - (reach - first) / max(0.05, s["core"] - first), 0, 1)
        tall = s["max_height_m"] * (0.16 + 0.84 * near**1.3) * (0.5 + 0.5 * roll**0.7)
        return max(3, int((tall - SHOP) / PLANS[kind]["floor"]))
    if kind == "Midtown":
        return max(2, min(int(3 + 5 * roll), int((s["max_height_m"] - SHOP) / 3.5)))
    return 1 + (roll > 0.3) if kind == "Residential" else 1 + (roll > 0.6)


def palettes(s):
    """Name one wall material per color."""
    found = {}
    for kind, key in SETTING.items():
        colors = [c.strip() for c in s[key].split(",") if c.strip()]
        if not 1 <= len(colors) <= 6:
            raise ValueError(f"Use 1 to 6 colors for {key}")
        styles = STYLES[kind]
        found[kind] = {f"{kind} facade {i + 1}": (styles[i % len(styles)], c) for i, c in enumerate(colors)}
        for c in colors:
            shapes.linear(c)
    return found


def paint(name, s, walls, rng):
    """Draw the textures of one material."""
    size, half = s["texture"], max(256, s["texture"] // 2)
    if name in walls:
        return looks.facade(rng, *walls[name], s["lit"], size)
    lanes = max(1, round((s["avenue_m"] / 2 - 2.2) / 3.4))
    return {
        "Shopfronts": lambda: looks.shopfront(rng, s["lit"], size),
        "Avenue road": lambda: looks.road(rng, lanes, half),
        "Street road": lambda: looks.road(rng, 1, half),
        "Crosswalks": lambda: looks.crosswalk(rng, 256),
        "Asphalt": lambda: looks.ground(rng, "#4D4D4F", 0.07, 0.88, half),
        "Sidewalks": lambda: looks.ground(rng, "#A7A39B", 0.04, 0.8, half, 4),
        "Paving": lambda: looks.ground(rng, "#B3AA9B", 0.05, 0.75, half, 8),
        "Grass": lambda: looks.ground(rng, "#5E7440", 0.13, 0.95, half, strength=1.6),
        "Land": lambda: looks.ground(rng, "#6F7B4C", 0.12, 0.97, half, strength=1.2),
        "Flat roofs": lambda: looks.ground(rng, "#8D8B87", 0.06, 0.85, half),
        "Shingles": lambda: looks.shingles(rng, "#5D5048", half),
        "Leaves 1": lambda: looks.ground(rng, "#4C6B32", 0.25, 0.9, 256, strength=2),
        "Leaves 2": lambda: looks.ground(rng, "#64803C", 0.25, 0.9, 256, strength=2),
        "Bark": lambda: looks.ground(rng, "#5A4634", 0.2, 0.95, 256),
    }[name]()


def lay_ground(m, plan, loop, land):
    """Build half of each street around a block, then its kerb and sidewalk. Return the lot."""
    kerb, s = [], plan.s
    for before, w, after in zip(loop[-1:] + loop[:-1], loop, loop[1:] + loop[:1]):
        cuts = stations(w)
        a = w.zone[0] if w.corner[0] else 0.0
        b = w.length - (w.zone[1] if w.corner[1] else 0.0)
        look = "Avenue road" if w.half == s["avenue_m"] / 2 else "Street road"
        line = np.unique(np.round(np.concatenate([t for _, t in cuts]), 9))
        if w.half:
            for kind, t in cuts:
                if t[0] < a - 1e-6 or t[-1] > b + 1e-6:
                    continue
                name = dict(road=look, cross="Crosswalks", bare="Asphalt")[kind]
                p, q = w.at(t), w.at(t, w.half)
                if kind == "bare":
                    n = len(t)
                    i = np.arange(n - 1)
                    f = np.vstack([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])
                    m.flat("Ground", name, np.vstack([p, q]), 0.0, 12.0, f)
                else:
                    across = (0, 1) if kind == "road" else (0, w.half / 2)
                    # Both sides of a street share one direction, so their dashes meet.
                    v = (w.length - t if w.back else t) / 12 if kind == "road" else (t - t[0]) / CROSS
                    m.strip("Ground", name, p, q, 0.0, across, v)
        keep = line[(line > w.own[0] + 0.4 * w.corner[0]) & (line < w.length - w.own[1] - 0.4)]
        ends = ([w.own[0]] if w.corner[0] else [0.0]), ([w.length - w.own[1]] if w.corner[1] else [])
        mine = w.at(np.r_[ends[0], keep, ends[1]], w.half)
        kerb.append(mine)
        if w.corner[1]:
            bend = arc(w, after)
            kerb.append(bend)
            if w.half and after.half:  # The corner of the junction that belongs to this block.
                t = line[line >= w.length - w.zone[1] - 1e-6]
                u = np.unique(np.round(np.concatenate([x for _, x in stations(after)]), 9))
                u = u[u <= after.zone[0] + 1e-6]
                home = [w.at(t), after.at(u[1:])]
                back = [after.at(np.r_[u[u > after.own[0] + 1e-6][::-1], after.own[0]], after.half), bend[::-1],
                        w.at(np.r_[w.length - w.own[1], t[t < w.length - w.own[1] - 1e-6][::-1]], w.half)]
                m.flat("Ground", "Asphalt", tidy(np.vstack(home + back)), 0.0, 12.0)
    kerb = tidy(np.vstack(kerb), 1e-2)
    if land:
        m.flat("Ground", "Land", kerb, 0.0, 90.0)
        return None
    lot = inset(kerb, s["sidewalk_m"])
    if area(lot) <= 50:
        raise ValueError("A block is too small for its sidewalks. Use a larger block_m or fewer avenues")
    long = np.r_[0, np.cumsum(np.linalg.norm(np.roll(kerb, -1, 0) - kerb, axis=1))] / 6
    m.wall("Ground", "Sidewalks", kerb, 0.0, KERB, (6.0, 6.0))
    m.strip("Ground", "Sidewalks", np.vstack([kerb, kerb[:1]]), np.vstack([lot, lot[:1]]), KERB,
            (0, s["sidewalk_m"] / 6), long)
    return lot


def lay_out(s, dice):
    """Plan the streets and ground. Ease the bends until every block is sound, so any seed works."""
    for ease in (1.0, 0.85, 0.7, 0.55, 0.4, 0.2, 0.0):
        plan, m = Plan(s, dice(1), ease), Meshes()
        try:
            found, out = blocks(plan)
            corners(plan, found, out)
            lots = []
            for loop in found:
                lot = lay_ground(m, plan, loop, max(w.start[0] for w in loop) > plan.K)
                lots.append((loop, lot, None if lot is None else triangles(lot)))
            return plan, m, lots, ease
        except ValueError:
            continue
    raise ValueError("These streets do not fit. Use a larger block_m, fewer avenues or narrower streets and sidewalks")


class Modern:
    """What a style decides. Other styles are files of their own, see references/city-styles.md."""

    facts = {}  # Extra notes for the route node.

    def __init__(self, s, plan, lots, dice):
        self.s, self.dice = s, dice

    def dice_for(self, look):
        """Random numbers for a material that this file does not know."""
        return self.dice(7, sum(map(ord, look)))

    def erect(self, *building):
        return erect(*building)

    def paint(self, look, walls, rng):
        return paint(look, self.s, walls, rng)

    def strength(self, look):
        return self.s["glow"]

    def plaza(self, m, lot):
        """An obelisk on steps marks the center."""
        mark = Lot(lot.mean(0), np.array([0.0, 1.0]), 10, 10)
        for i, size in enumerate((12.0, 9.0, 6.0)):
            crate(m, "Plaza", "Paving", mark.box(size, size), KERB + 0.45 * i, KERB + 0.45 * (i + 1), 12.0)
        base = KERB + 1.35
        crate(m, "Plaza", "Paving", mark.box(3, 3), base, base + 26, 12.0, mark.box(1.9, 1.9))
        crate(m, "Plaza", "Paving", mark.box(1.9, 1.9), base + 26, base + 28.5, 12.0, mark.box(0.05, 0.05))

    def trees(self, m, spots, rng):
        plant_trees(m, spots, rng)

    def furnish(self, m):
        """Add fixed things between the buildings."""

    def complete(self, doc, data, write):
        """Add parts of their own, such as moving ones."""


def load_style(name):
    """Return the class and the default settings of a style."""
    if name == "modern":
        return Modern, DEFAULTS
    if str(STYLE_FILES[name].parent) not in sys.path:
        sys.path.append(str(STYLE_FILES[name].parent))
    try:
        found = importlib.import_module(STYLE_FILES[name].stem)
        make, preset = found.Style, dict(found.PRESET)
    except Exception as exc:  # A style file can hold any mistake.
        raise ValueError(f"The style file {STYLE_FILES[name].name} does not load: {exc}") from exc
    for k, v in preset.items():
        if isinstance(DEFAULTS.get(k), float) and type(v) is int:
            preset[k] = v = float(v)
        if k not in DEFAULTS or k == "style" or type(v) is not type(DEFAULTS[k]):
            raise ValueError(f"PRESET in {STYLE_FILES[name].name} has an unknown setting or a wrong type: {k}")
    return make, {**DEFAULTS, **preset}


def styled(s):
    """Return the class of the style, and the settings with its own default colors.

    Colors are only swapped where they are still the defaults of another style. So a city keeps
    its streets and gets fitting facades when remake.py changes its style.
    """
    make, own = load_style(s["style"])
    others = []
    if any(s[k] != own[k] for k in SETTING.values()):
        for name in STYLE_FILES:
            try:
                others.append(load_style(name)[1])
            except ValueError:
                pass  # A broken file must not stop the other styles.
    swap = {k: own[k] for k in SETTING.values() if s[k] in [x[k] for x in others]}
    return make, {**s, **swap}


def finish(doc, data, m, s, walls, rng_for, style, known):
    """Write the collected meshes, with every material stored once. Return the nodes of each owner."""
    made = {}
    for owner, parts in m.parts.items():
        nodes = []
        for look, pieces in parts.items():
            start = np.cumsum([0] + [len(p[0]) for p in pieces[:-1]])
            p, n, uv = (np.concatenate([x[i] for x in pieces]) for i in range(3))
            f = np.concatenate([x[3] + k for x, k in zip(pieces, start)])
            name = look if look.startswith(owner) or owner in ("Ground", "Trees") else f"{owner} {look.lower()}"
            node = add_mesh(doc, data, name, p, n, uv, f, [1, 1, 1], 1.0, 1.0)
            if look not in known:
                known[look] = len(doc["materials"]) - 1
                material = doc["materials"][-1]
                material["name"] = look
                images = style.paint(look, walls, rng_for(look))
                if images is None:
                    style.dress(doc, data, look, material)
                    nodes.append(node)
                    continue
                material["pbrMetallicRoughness"].update(
                    baseColorTexture=shapes.add_image(doc, data, images["color"], repeat=True),
                    metallicRoughnessTexture=shapes.add_image(doc, data, images["orm"], repeat=True))
                material["occlusionTexture"] = dict(material["pbrMetallicRoughness"]["metallicRoughnessTexture"])
                material["normalTexture"] = shapes.add_image(doc, data, images["normal"], 92, repeat=True)
                if images["light"]:
                    shapes.emit(doc, material, [1, 1, 1], style.strength(look))
                    material["emissiveTexture"] = shapes.add_image(doc, data, images["light"], repeat=True)
            else:
                doc["materials"].pop()
                doc["meshes"][-1]["primitives"][0]["material"] = known[look]
            nodes.append(node)
        made[owner] = nodes
        if s["split"] != "district" and owner not in ("Ground", "Trees"):
            # One part with a surface per material.
            first, rest = nodes[0], nodes[1:]
            made[owner] = [first]
            mesh = doc["meshes"][doc["nodes"][first]["mesh"]]
            mesh["name"] = doc["nodes"][first]["name"] = owner
            for i in rest:
                mesh["primitives"] += doc["meshes"][doc["nodes"][i]["mesh"]]["primitives"]
            del doc["meshes"][-len(rest) or len(doc["meshes"]):], doc["nodes"][-len(rest) or len(doc["nodes"]):]
            top = doc["scenes"][doc.get("scene", 0)]["nodes"]
            top[:] = [i for i in top if i not in rest]
    return made


def check(s):
    if not (250 <= s["radius_m"] <= 1500 and 70 <= s["block_m"] <= 160 and 3 <= s["avenues"] <= 12
            and 0 <= s["organic"] <= 1 and 0 <= s["merge"] <= 0.5 and 8 <= s["street_m"] <= s["avenue_m"] <= 40
            and 1.5 <= s["sidewalk_m"] <= 8 and 0 <= s["core"] <= 0.7 and 15 <= s["max_height_m"] <= 600
            and 0 <= s["parks"] <= 1 and 0 <= s["industry"] <= 0.5 and 0 <= s["trees"] <= 10000
            and 0 <= s["lit"] <= 1 and 0 <= s["glow"] <= 50 and s["seed"] >= 0
            and 1.4 * s["radius_m"] <= s["extent_m"] <= 10000):
        raise ValueError("A city setting is outside its range. extent_m needs at least 1.4 radius_m")


def apply(doc, data, settings):
    """Build a city on flat land: ring streets and spokes bent by smooth waves, blocks with
    sidewalks, districts, a skyline, trees and seamless PBR textures. Every surface has UVs
    measured in meters, so windows keep their size. Fly through it with flight.py. --style steampunk
    adds a clock tower, factories, trains and airships that move in a loop.
    """
    s = {**DEFAULTS, **settings}
    check(s)
    make, s = styled(s)
    palette = palettes(s)
    walls = {name: look for group in palette.values() for name, look in group.items()}

    def dice(*key):
        return np.random.default_rng([s["seed"], *key])

    plan, m, lots, ease = lay_out(s, dice)
    style = make(s, plan, lots, dice)
    wedge, rng = dice(2).uniform(-np.pi, np.pi), dice(3)
    kinds, spots, built, count = {}, [], [], 0
    for number, (loop, lot, cut) in enumerate(lots):
        if lot is None:
            continue
        center = lot.mean(0)
        reach = np.linalg.norm(center) / s["radius_m"]
        avenue = any(w.half == s["avenue_m"] / 2 for w in loop)
        plaza = len({w.street for w in loop}) == 1
        kind = "Plaza" if plaza else zone(s, reach, np.arctan2(*center[::-1]), avenue, wedge, rng)
        kinds[kind] = kinds.get(kind, 0) + 1
        m.flat("Ground", "Grass" if kind in ("Park", "Residential") else "Paving", lot, KERB, 24.0 if kind in ("Park", "Residential") else 12.0, cut)
        mine, placed = dice(4, number), []
        if kind in PLANS:
            for place, bays in fill(lot, kind, mine, reach):
                count += 1
                owner = dict(district=kind, block=f"{kind} block {number:03d}", building=f"{kind} {count:04d}")[s["split"]]
                wall = str(mine.choice(list(palette[kind])))
                far = np.linalg.norm(place.center) / s["radius_m"]
                floors = stories(s, kind, far, 1.4 * plan.radii[0] / s["radius_m"], mine)
                tall = style.erect(m, owner, kind, wall, place, bays, floors, mine)
                placed.append(place)
                built.append((owner, tall, floors))
        elif plaza:
            style.plaza(m, lot)

        # Trees: groves in parks, gardens behind houses, rows along avenues.
        share = dict(Park=1 / 130, Residential=1 / 330, Plaza=1 / 200).get(kind, 0)
        low, high = lot.min(0), lot.max(0)
        p = mine.uniform(low, high, (int(share * np.prod(high - low)) + 1, 2)) if share else np.empty((0, 2))
        row = inset(lot, -s["sidewalk_m"] + 1.1)
        far = np.r_[0, np.cumsum(np.linalg.norm(np.roll(row, -1, 0) - row, axis=1))]
        closed = np.vstack([row, row[:1]])
        if avenue or plaza:
            t = np.arange(6, far[-1] - 6, 13.0)
            line = np.stack([np.interp(t, far, c) for c in closed.T], 1)
        else:
            line = np.empty((0, 2))
        p = p[inside(inset(lot, 2.5), p)] if len(p) else p
        for place in placed:
            if len(p):
                p = p[~inside(Lot(place.center, place.face, place.wide + 4, place.deep + 4).quad, p)]
        if plaza and len(p):
            p = p[np.linalg.norm(p - center, axis=1) > 14]
        spots += [(x, z, KERB) for x, z in np.vstack([p, line])]

    # Some woods on the land, away from the avenues.
    rng = dice(5)
    a = rng.uniform(0, 2 * np.pi, 60)
    r = rng.uniform(1.12, 1.6, 60) * s["radius_m"]
    p = (plan.place(np.minimum(r, 0.93 * s["extent_m"]), a)[:, None] + rng.normal(0, 26, (60, 14, 2))).reshape(-1, 2)
    roads = np.vstack([e.points for e in plan.edges if e.half])
    p = p[(cKDTree(roads).query(p)[0] > s["avenue_m"] / 2 + 8) & (np.linalg.norm(p, axis=1) < 0.95 * s["extent_m"])]
    edge = np.vstack([e.points for e in plan.edges if e.street == ("ring", plan.K)])
    p = p[~inside(edge, p)]
    spots += [(x, z, 0.0) for x, z in p]
    spots = np.array(spots).reshape(-1, 3)
    if len(spots) > s["trees"]:
        spots = spots[np.sort(rng.permutation(len(spots))[: s["trees"]])]
    style.trees(m, spots, rng)
    style.furnish(m)

    names = [*walls, "Shopfronts", "Avenue road", "Street road", "Crosswalks", "Asphalt", "Sidewalks", "Paving",
             "Grass", "Land", "Flat roofs", "Shingles", "Leaves 1", "Leaves 2", "Bark"]
    known = {}

    def write(meshes):
        seeds = lambda look: dice(6, names.index(look)) if look in names else style.dice_for(look)
        return finish(doc, data, meshes, s, walls, seeds, style, known)

    write(m)
    style.complete(doc, data, write)
    if s["split"] == "building":
        facts = {name: dict(height_m=round(float(tall), 2), floors=int(n)) for name, tall, n in built}
        for node in doc["nodes"]:
            if node["name"] in facts:
                node["extras"] = facts[node["name"]]

    # A closed lap on a boulevard, for flight.py.
    k = min(plan.boulevards, key=lambda k: abs(plan.radii[k] - 0.5 * s["radius_m"]))
    turn = np.linspace(0, 2 * np.pi, 1200, endpoint=False)
    facts = dict(
        route_xz_m=np.round(plan.place(plan.radii[k], turn), 2).tolist(), ground="Sidewalks", buildings=count,
        blocks=kinds, organic_used=round(s["organic"] * ease, 3), trees=len(spots),
        tallest_m=round(float(max((t for _, t, _ in built), default=0)), 1),
        streets_km=round(sum(e.length for e in plan.edges if e.half) / 1000, 2))
    root(doc, dict(name=ROUTE, extras={**facts, **style.facts}))


def options(p):
    add_options(p, DEFAULTS, NOTES, CHOICES, reads=False)


def main(argv=None):
    # A style brings its own defaults, so look for it before the other options are read.
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--style", default="modern")
    style, own = p.parse_known_args(argv)[0].style, DEFAULTS
    if style in STYLE_FILES:
        try:
            own = load_style(style)[1]
        except ValueError as exc:
            p.error(str(exc))
    run("city", lambda p: add_options(p, own, NOTES, CHOICES, reads=False), apply, lambda s: list(DEFAULTS), argv)


if __name__ == "__main__":
    main()
