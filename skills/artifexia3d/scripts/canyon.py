"""Build a looping river canyon with rock layers, water, arches and boulders, in meters."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

import shapes
from art_scene import add_mesh, add_options, closed_route, root, run
from terrain import terrain

DEFAULTS = dict(
    seed=11, radius_m=660.0, bends=1.0, river_m=46.0, wall_m=116.0, relief_m=620.0,
    strata_m=27.0, rock_colors="#5A3D3A,#8A5644,#A9745A,#6B4742,#C09A7C,#7C4E45,#94614E,#4C3638",
    dust_color="#B58F74", water_color="#0E3A40", snow_m=225.0, arches="0.19,0.40,0.915",
    boulders=3400, extent_m=6000.0, grid=560, texture=4096, route={},
)
NOTES = dict(
    seed="Variation of the mountains, walls and rocks",
    radius_m="Average radius of the river loop",
    bends="Strength of the meanders, 0 to 1.3",
    river_m="Average river width",
    wall_m="Distance over which the walls rise. Smaller is steeper",
    relief_m="Height scale of the mountains",
    strata_m="Height of one rock layer",
    rock_colors="Layer colors from low to high, 2 to 16, repeating",
    dust_color="Color of flat ground",
    water_color="Color of the river",
    snow_m="Height where snow starts. Use a large value for none",
    arches="Arch positions around the loop, 0 to 1, comma-separated. Empty for none",
    boulders="Attempts to place a rock. About half find a suitable spot",
    extent_m="Distance from the center to the edge of the land",
    grid="Vertices per side, 128 to 1024. File size grows with its square",
    texture="Texture pixels per side, 512 to 4096",
    route='Your own closed river, {"points": [[x, z], ...]} in meters around 0, 0. Typed or a .json file. Replaces radius_m and bends',
)
ROUTE = "Canyon route"  # Node that flight.py follows.


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Land:
    """Height field. Coordinates are kilometers, heights are meters."""

    def __init__(self, s):
        self.s, rng = s, np.random.default_rng([s["seed"], 5])
        self.maps = [nd.gaussian_filter(rng.normal(size=(512, 512)), 1.6, mode="wrap") for _ in range(4)]
        self.maps = [m / m.std() for m in self.maps]
        self.line = None
        self.inner, self.outer = 1.52 * s["radius_m"] / 1000, s["extent_m"] / 1000
        if s["route"]:
            curve = closed_route(s["route"]["points"])
            self.line = lambda t: curve(t)[..., [0, -1]]  # X and Z, with or without a height between
            # Cover the whole river with the fine part of the grid, and leave room for its walls.
            size = np.abs(self.line(np.linspace(0, 1, 2000))).max() / 1000
            self.inner = size + 0.12 + s["wall_m"] / 1000
            if self.outer < 1.6 * self.inner:
                raise ValueError(f"extent_m needs at least {1600 * self.inner:.0f} for this route")
        route = self.route(np.linspace(0, 1, 6000, endpoint=False))
        self.tree = cKDTree(route)
        g = np.linspace(-self.inner, self.inner, 300)
        raw = terrain(*np.meshgrid(g, g), s["seed"])
        self.low, self.mid = np.percentile(raw, 2), np.median(raw)

    def route(self, t):
        """Closed river line. Whole-numbered waves around a circle always meet up again."""
        if self.line:
            return self.line(t) / 1000
        a, b = 2 * np.pi * np.asarray(t), self.s["bends"]
        wave = (0.17 * np.sin(3 * a + 0.4) + 0.085 * np.sin(5 * a + 1.1)
                + 0.05 * np.sin(8 * a + 2) + 0.03 * np.sin(2 * a))
        r = self.s["radius_m"] / 1000 * (1 + b * wave)
        return np.stack([r * np.cos(a), r * np.sin(a)], -1)

    def warp(self, u):
        """Spend 85% of the grid on the canyon and stretch the rest to the horizon."""
        a, k = np.abs(u), 0.85
        rest = self.outer - self.inner / k
        far = a / k * self.inner + rest * np.clip((a - k) / (1 - k), 0, None) ** 2
        return np.sign(u) * np.where(a < k, a / k * self.inner, far)

    def noise(self, x, z, wave, k):
        """Smooth noise near -2..2 with a wavelength in meters."""
        at = [(z * 4000 / wave) % 512, (x * 4000 / wave) % 512]
        return nd.map_coordinates(self.maps[k], at, order=3, mode="grid-wrap")

    def height(self, x, z):
        """Return heights and the distance to the river line, both in meters."""
        s, raw = self.s, terrain(x, z, self.s["seed"])
        d = self.tree.query(np.stack([x, z], -1).reshape(-1, 2), workers=-1)[0]
        d = d.reshape(x.shape) * 1000
        scale = s["relief_m"] / 620
        far = smooth(900, 2600, np.hypot(x, z) * 1000)
        top = np.maximum((raw - self.low) * s["relief_m"] + (80 + far * 130) * scale, 30 * scale)
        w = s["river_m"] * (0.5 + 0.13 * self.noise(x, z, 420, 2).clip(-2, 2))
        # Gullies and spurs push the wall in and out. They fade near the river, which keeps
        # a clear lane for flight.
        lane = s["river_m"] / 2 + 3
        clear = smooth(lane, lane + 69, d)
        gully, spur = 1 - np.abs(self.noise(x, z, 150, 0)), self.noise(x, z, 330, 1)
        edge = d + clear * (34 * gully - 30 + 26 * spur + (raw - self.mid) * 240)
        m = smooth(lane + 8, lane + 8 + s["wall_m"], edge) ** 0.85
        bank = smooth(0, 26, d - w) * (5 + 3 * self.noise(x, z, 70, 3))
        bank = bank + (raw - self.mid) * 45 * smooth(8, 60, d - w)
        h = np.maximum(bank, 0) * (1 - m) + top * m
        # A sine step makes ledges. m * (1 - m) limits them to the walls.
        wall, step = 4 * m * (1 - m), s["strata_m"]
        h = h - step * 0.15 * wall * np.sin(2 * np.pi * (h / step + 0.25 * self.noise(x, z, 260, 2)))
        return np.maximum(h, 0) * smooth(0, 7, d - w), d


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.uint8(np.where(c < 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255 + 0.5)


def layers(level, colors):
    """Cycle through the colors by level, with a soft edge between layers."""
    i, n = np.floor(level).astype(int), len(colors)
    f = smooth(0.72, 1, level % 1)[..., None]
    return colors[i % n] * (1 - f) + colors[(i + 1) % n] * f


def surface(land, grid, H):
    """Paint color, normal and roughness for the whole land from a finer height field."""
    s, T, N = land.s, land.s["texture"], len(grid)
    g = land.warp((np.arange(T) + 0.5) / T * 2 - 1)
    fine, dist = np.empty((T, T), np.float32), np.empty((T, T), np.float32)
    # Strips limit memory. Full-height strips keep terrain() at one level of detail.
    for a in range(0, T, 256):
        fine[:, a:a + 256], dist[:, a:a + 256] = land.height(*np.meshgrid(g[a:a + 256], g))
    at = (np.arange(T) + 0.5) / T * (N - 1)
    # Only the detail that the mesh cannot hold goes into the normal map. Cubic sampling
    # avoids a visible crease along every triangle row.
    low = nd.map_coordinates(H.astype(np.float32), np.meshgrid(at, at, indexing="ij"), order=3, mode="nearest")
    rest, m = nd.gaussian_filter(fine - low, 0.8), g * 1000
    dz, dx = np.gradient(rest, m, axis=0), np.gradient(rest, m, axis=1)
    slope = np.hypot(np.gradient(fine, m, axis=0), np.gradient(fine, m, axis=1))
    x, z = np.meshgrid(g, g)
    water = fine <= 0.02
    ripple = np.gradient(0.5 * land.noise(x, z, 7, 0) + 0.35 * land.noise(z, x, 3.1, 1))
    grain = 0.8 * land.noise(x, z, 9, 2) + 0.8 * land.noise(z, x, 4.2, 3) + 0.9 * land.noise(x, z, 2.1, 1)
    rough = np.gradient(grain)
    nx = np.where(water, -ripple[1] * 0.1, -(dx + rough[1] * 0.3))
    ny = np.where(water, ripple[0] * 0.1, dz + rough[0] * 0.3)
    limit = np.maximum(1, np.hypot(nx, ny) / 1.15)
    n = np.stack([nx / limit, ny / limit, np.ones_like(nx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    del nx, ny, limit, rest, low, dx, dz, ripple, rough

    broad = land.noise(x, z, 190, 1).astype(np.float32)
    mottle = land.noise(x, z, 28, 2).astype(np.float32)
    colors = np.array([shapes.linear(c.strip()) for c in s["rock_colors"].split(",")], np.float32)
    c = layers(fine / s["strata_m"] + 0.35 * broad + 0.1 * mottle, colors)
    flat = 0.85 * (1 - smooth(0.28, 0.75, slope))[..., None]
    c = c * (1 - flat) + shapes.linear(s["dust_color"]) * (1 - 0.16 * broad[..., None]) * flat
    c = c * (1 + 0.13 * mottle + 0.10 * grain)[..., None]
    snow = smooth(s["snow_m"], s["snow_m"] + 75, fine + 22 * mottle) * (1 - smooth(0.5, 1.05, slope))
    c = c * (1 - snow[..., None]) + shapes.linear("#E9E4E2") * snow[..., None]
    wet = 1 - smooth(0, 5, fine)
    c = c * (1 - 0.55 * wet)[..., None]
    # Ground lower than its surroundings gets less sky, a cheap stand-in for occlusion.
    hollow = nd.gaussian_filter(fine, 22 * T / 4096) - fine
    c = c * np.clip(1 - hollow / 75, 0.45, 1.08)[..., None]
    deep = shapes.linear(s["water_color"]) * (0.8 + 0.2 * np.clip(dist / 20, 0, 1))[..., None]
    c = np.where(water[..., None], deep, c)
    orm = np.zeros((T, T, 3), np.uint8)
    orm[..., 0] = 255
    orm[..., 1] = np.where(water, 18, np.clip(232 - 70 * wet - 45 * snow, 0, 255))
    small = Image.fromarray(orm).resize((T // 2, T // 2), Image.BILINEAR)
    if s.get("masks"):
        flat, water = flat[..., 0], water.astype(np.float32)
        dry = 1 - water
        save_masks(s["masks"], fine, water=water, snow=dry * snow, dust=dry * (1 - snow) * flat,
                   rock=dry * (1 - snow) * (1 - flat))
    return Image.fromarray(srgb(c)), Image.fromarray(np.uint8(n * 127.5 + 127.5)), small


def save_masks(folder, height, **masks):
    """Save grayscale masks that share the land's UVs and add up to white, plus 16-bit height."""
    folder.mkdir(parents=True)
    for name, m in masks.items():
        Image.fromarray(np.uint8(np.clip(m, 0, 1) * 255 + 0.5)).save(folder / f"{name}.png")
    Image.fromarray(np.uint16(height / max(height.max(), 1e-9) * 65535)).save(folder / "height.png")
    (folder / "height.txt").write_text(f"Black is 0 m. White is {height.max():.3f} m.\n")


def rock_texture(land, rng, size=512):
    """Tileable layered rock for arches and boulders. Eight layers fill one tile."""
    y = np.mgrid[:size, :size][0] / size
    n = sum(nd.zoom(rng.normal(size=(k, k)), size / k, order=3, mode="grid-wrap", grid_mode=True)
            / k**0.6 for k in (4, 8, 16, 32, 64, 128))
    n = (n - n.mean()) / n.std()
    colors = np.array([shapes.linear(c.strip()) for c in land.s["rock_colors"].split(",")])
    c = layers(y * len(colors) + 0.14 * n, colors) * (1 + 0.16 * n[..., None])
    gy, gx = np.gradient(n)
    normal = np.stack([-gx * 3.4, gy * 3.4, np.ones_like(n)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return Image.fromarray(srgb(c)), Image.fromarray(np.uint8(normal * 127.5 + 127.5))


def arch(center, side, span, rise, thick, rng, tile):
    """Sweep a noisy tube along a half ellipse. The feet flare and run below ground."""
    A, B = 120, 36
    a, b = np.linspace(-0.12, 1.12, A) * np.pi, np.linspace(0, 2 * np.pi, B, endpoint=False)
    line = np.stack([np.cos(a) * span / 2, np.sin(a) * rise], -1)
    t = np.gradient(line, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    lumps = nd.gaussian_filter(rng.normal(size=(A, B)), (5, 3), mode=("nearest", "wrap"))
    chips = nd.gaussian_filter(rng.normal(size=(A, B)), (1.6, 1.3), mode=("nearest", "wrap"))
    foot = 1.15 * np.exp(-np.clip(line[:, 1] - 4, 0, 99) / 11)
    r = thick * (1 + 0.45 * np.cos(a) ** 2 + foot)[:, None]
    r = r * (1 + 0.20 * lumps / lumps.std() + 0.085 * chips / chips.std())
    u = line[:, None, 0] + t[:, None, 1] * np.cos(b) * r
    y = line[:, None, 1] - t[:, None, 0] * np.cos(b) * r
    w, out = np.sin(b) * r * 0.85, np.array([-side[1], side[0]])
    points = np.stack([center[0] + side[0] * u + out[0] * w, y,
                       center[1] + side[1] * u + out[1] * w], -1)
    v, n, f = shapes.crease(*shapes.rings(points), 80)
    return v, n, np.stack([(v - [center[0], 0, center[1]])[:, [0, 2]] @ (out + side) / 60, v[:, 1] / tile], -1), f


def rocks(land, grid, H, feet, rng, tile):
    """Scatter random convex stones beside the river and around the feet of the arches."""
    s, half = land.s, land.s["river_m"] / 2
    line = land.route(np.linspace(0, 1, 2001))[:-1] * 1000
    t = np.roll(line, -1, 0) - np.roll(line, 1, 0)
    across = np.stack([-t[:, 1], t[:, 0]], -1) / np.linalg.norm(t, axis=1, keepdims=True)
    gz, gx = np.gradient(H, grid * 1000, axis=0), np.gradient(H, grid * 1000, axis=1)
    slope = np.hypot(gx, gz)
    spots = [(None, True)] * s["boulders"]
    spots += [(f + rng.normal(size=2) * 13, False) for f in feet for _ in range(46)]
    meshes = []
    for spot, picky in spots:
        if picky:
            j = rng.integers(len(line))
            spot = line[j] + across[j] * rng.choice([-1, 1]) * (half + rng.uniform(1, 49))
        at = [np.interp(c / 1000, grid, np.arange(len(grid))) for c in spot[::-1]]
        ground = nd.map_coordinates(H, [[at[0]], [at[1]]], order=1)[0]
        if (ground < 0.4 and rng.random() < 0.8) or (picky and slope[round(at[0]), round(at[1])] > 0.42):
            continue
        p = rng.normal(size=(16, 3))
        p *= rng.uniform(0.82, 1.08, (16, 1)) / np.linalg.norm(p, axis=1, keepdims=True)
        hull = ConvexHull(p)
        q = p[hull.simplices]
        flip = np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]),
                         hull.equations[:, :3]) < 0
        f = np.where(flip[:, None], hull.simplices[:, ::-1], hull.simplices)
        size = min(5.0, 0.55 + 0.9 * rng.pareto(2.1))
        turn = Rotation.random(random_state=int(rng.integers(1 << 30)))
        v = turn.apply(p * size * rng.uniform(0.7, 1.3, 3)) + [spot[0], ground - 0.15 * size, spot[1]]
        meshes.append((v, f))
    if not meshes:
        return None
    v, n, f = shapes.crease(*shapes.join(meshes), 45)
    return v, n, np.column_stack([v[:, 0] / 40, v[:, 1] / tile + v[:, 2] / 300]), f


def apply(doc, data, settings):
    """Build a canyon around a closed river loop: layered walls, still water, rock arches and
    boulders. The ground is one height field, so it has no caves or overhangs. Water reflects
    the environment only and does not flow. Fly through it with flight.py.
    """
    s = {**DEFAULTS, **settings}
    if not (128 <= s["grid"] <= 1024 and s["texture"] in (512, 1024, 2048, 4096)
            and 200 <= s["radius_m"] <= 3000 and 0 <= s["bends"] <= 1.3 and 10 <= s["river_m"] <= 200
            and 40 <= s["wall_m"] <= 600 and 50 <= s["relief_m"] <= 3000 and 2 <= s["strata_m"] <= 300
            and 0 <= s["boulders"] <= 20000 and s["seed"] >= 0
            and 2.5 * s["radius_m"] <= s["extent_m"] <= 30000):
        raise ValueError("A canyon setting is outside its range. extent_m needs at least 2.5 radius_m")
    if s["route"] and (set(s["route"]) != {"points"} or not isinstance(s["route"]["points"], list)):
        raise ValueError('Use --route with {"points": [[x, z], ...]}')
    if s.get("masks") and s["masks"].exists():
        raise ValueError("Choose a new folder for --masks")
    if not 2 <= len(s["rock_colors"].split(",")) <= 16:
        raise ValueError("Use 2 to 16 rock colors")
    places = [float(x) for x in s["arches"].split(",") if x.strip()]
    if len(places) > 12 or not all(0 <= x < 1 for x in places):
        raise ValueError("Use up to 12 arch positions from 0 to just below 1")
    land, N = Land(s), s["grid"]
    grid = land.warp(np.linspace(-1, 1, N))
    X, Z = np.meshgrid(grid, grid)
    H, _ = land.height(X, Z)
    H = np.where(H > 0, nd.gaussian_filter(H, 0.8), 0)
    gz, gx = np.gradient(H, grid * 1000, axis=0), np.gradient(H, grid * 1000, axis=1)
    n = np.stack([-gx, np.ones_like(H), -gz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    uv = np.stack(np.meshgrid(*[np.linspace(0, 1, N)] * 2), -1)
    i = np.arange(N * N).reshape(N, N)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
    f = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    color, normal, orm = surface(land, grid, H)
    add_mesh(doc, data, "Canyon", np.stack([X * 1000, H, Z * 1000], -1).reshape(-1, 3),
             n.reshape(-1, 3), uv.reshape(-1, 2), f, [1, 1, 1], 0, 1)
    look = doc["materials"][-1]
    look["pbrMetallicRoughness"].update(
        baseColorTexture=shapes.add_image(doc, data, color),
        metallicRoughnessTexture=shapes.add_image(doc, data, orm))
    look["normalTexture"] = shapes.add_image(doc, data, normal, 92)

    rng, tile = np.random.default_rng([s["seed"], 6]), s["strata_m"] * len(s["rock_colors"].split(","))
    if places or s["boulders"]:
        color, normal = rock_texture(land, rng)
        color = shapes.add_image(doc, data, color, repeat=True)
        normal = shapes.add_image(doc, data, normal, 92, repeat=True)
    feet = []
    for k, t in enumerate(places, 1):
        p = land.route([t, t + 1e-4]) * 1000
        side = np.array([-(p[1] - p[0])[1], (p[1] - p[0])[0]]) / np.linalg.norm(p[1] - p[0])
        span = s["river_m"] * rng.uniform(2.55, 3.0)
        mesh = arch(p[0], side, span, span * rng.uniform(0.55, 0.68), span * rng.uniform(0.08, 0.11), rng, tile)
        add_mesh(doc, data, f"Arch {k}", *mesh, [0.9, 0.9, 0.9], 0, 0.95)
        doc["materials"][-1]["pbrMetallicRoughness"]["baseColorTexture"] = color
        doc["materials"][-1]["normalTexture"] = normal
        feet += [p[0] + side * span / 2, p[0] - side * span / 2]
    stones = rocks(land, grid, H, feet, rng, tile)
    if stones:
        add_mesh(doc, data, "Boulders", *stones, [0.62, 0.56, 0.54], 0, 0.95)
        doc["materials"][-1]["pbrMetallicRoughness"]["baseColorTexture"] = color
    line = land.route(np.linspace(0, 1, 1200, endpoint=False)) * 1000
    root(doc, dict(name=ROUTE, extras=dict(route_xz_m=np.round(line, 2).tolist())))


def options(p):
    add_options(p, DEFAULTS, NOTES, reads=False)


def more(p):
    p.add_argument("--masks", type=Path, help="New folder for rock, dust, snow, water and height PNGs, "
                   "for blending your own materials")


def main(argv=None):
    run("canyon", options, apply, lambda s: list(DEFAULTS), argv, more=more)


if __name__ == "__main__":
    main()
