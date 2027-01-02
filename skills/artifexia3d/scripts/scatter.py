"""Scatter copies of an object over any ground mesh, with zones to keep free. Units are meters."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

import recipe
import shapes
from art_scene import add_mesh, add_options, root, run
from flight import merge, meshes
from turntable import read_glb

DEFAULTS = dict(
    ground="", count=300, seed=1, size_m=1.0, variety=0.5, spacing_m=0.0, slope_max=35.0,
    height_min=-1e6, height_max=1e6, route_gap_m=0.0, route_reach_m=0.0, zones={}, upright=0.7, sink=0.15,
    color="#8A7466", name="Scatter",
)
NOTES = dict(
    ground="Name of the ground mesh. Empty picks the widest one",
    count="Number of copies, 1 to 5000. Fewer if the free area fills up",
    seed="Variation of places, sizes and turns",
    size_m="Largest side of an average copy",
    variety="Spread of sizes, 0 to 0.9",
    spacing_m="Least distance between copies. 0 lets them overlap",
    slope_max="Steepest ground to use in degrees, 0 to 90",
    height_min="Lowest ground to use in meters",
    height_max="Highest ground to use in meters",
    route_gap_m="Distance to keep from the river or route stored by canyon.py",
    route_reach_m="Stay within this distance of that route. 0 has no limit",
    zones='{"keep_out": [[x, z, radius], ...], "only": [[x, z, radius], ...]} in meters, typed or a .json file',
    upright="1 stands copies upright, 0 follows the slope",
    sink="Share of the height below ground",
    color="Color of the built-in stones",
    name="Name of the group",
)


def circles(zones, key):
    found = np.asarray(zones.get(key, []), float)
    if found.size and (found.ndim != 2 or found.shape[1] != 3 or not np.isfinite(found).all() or (found[:, 2] < 0).any()):
        raise ValueError(f"Use {key} circles such as [[x, z, radius], ...]")
    return found.reshape(-1, 3)


def places(tris, s, route, rng):
    """Return points on the ground, with normals, that satisfy every rule."""
    a, b, c = tris.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    keep = area > 1e-12
    n[keep] /= area[keep, None]
    n[n[:, 1] < 0] *= -1
    keep &= n[:, 1] >= np.cos(np.radians(s["slope_max"])) - 1e-9
    if not keep.any():
        raise ValueError("No ground is flat enough. Raise slope_max")
    a, b, c, n, area = a[keep], b[keep], c[keep], n[keep], area[keep]
    # Look from above, so a slope gets no more copies than level ground.
    weight = area * n[:, 1]
    only = circles(s["zones"], "only")
    middle, half = ((a + b + c) / 3)[:, [0, 2]], np.sqrt(area)
    near = np.ones(len(a), bool)
    if len(only):
        near &= np.any([np.hypot(*(middle - o[:2]).T) <= o[2] + half * 2 for o in only], axis=0)
    if s["route_reach_m"] and route is not None:
        near &= cKDTree(route).query(middle)[0] <= s["route_reach_m"] + half * 2
    if not near.any():
        raise ValueError("No free ground is left. Loosen the zones, slope or heights")
    share = np.cumsum(np.where(near, weight, 0))
    amount = 40 * s["count"] + 2000
    pick = np.searchsorted(share, rng.random(amount) * share[-1]).clip(0, len(a) - 1)
    u, v = rng.random((2, amount, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    p = a[pick] + u * (b - a)[pick] + v * (c - a)[pick]
    flat = p[:, [0, 2]]
    ok = (p[:, 1] >= s["height_min"]) & (p[:, 1] <= s["height_max"])
    for x, z, r in circles(s["zones"], "keep_out"):
        ok &= np.hypot(flat[:, 0] - x, flat[:, 1] - z) > r
    if len(only):
        ok &= np.any([np.hypot(flat[:, 0] - x, flat[:, 1] - z) <= r for x, z, r in only], axis=0)
    if s["route_gap_m"] or s["route_reach_m"]:
        if route is None:
            raise ValueError("The route settings need a landscape from canyon.py")
        far = cKDTree(route).query(flat)[0]
        ok &= (far >= s["route_gap_m"]) & (far <= (s["route_reach_m"] or np.inf))
    p, n = p[ok], n[pick][ok]
    if s["spacing_m"]:
        taken, chosen, gap = {}, [], s["spacing_m"]
        for i, q in enumerate(p[:, [0, 2]]):
            cell = tuple((q // gap).astype(int))
            near = [o for dx in (-1, 0, 1) for dz in (-1, 0, 1) for o in taken.get((cell[0] + dx, cell[1] + dz), [])]
            if all((q - o) @ (q - o) >= gap * gap for o in near):
                taken.setdefault(cell, []).append(q)
                chosen.append(i)
            if len(chosen) == s["count"]:
                break
        p, n = p[chosen], n[chosen]
    if not len(p):
        raise ValueError("No free ground is left. Loosen the zones, slope or heights")
    return p[:s["count"]], n[:s["count"]]


def stone(rng):
    """Return a random convex stone about 1 m across, standing on Y = 0."""
    p = rng.normal(size=(18, 3))
    p *= rng.uniform(0.8, 1.05, (18, 1)) / np.linalg.norm(p, axis=1, keepdims=True) / 2
    p *= [1, 0.72, 0.86]
    hull = ConvexHull(p)
    q = p[hull.simplices]
    flip = np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), hull.equations[:, :3]) < 0
    v, n, f = shapes.crease(p - [0, p[:, 1].min(), 0], np.where(flip[:, None], hull.simplices[:, ::-1], hull.simplices), 40)
    return v, n, v[:, [0, 2]], f


def apply(doc, data, settings):
    """Scatter stones, or copies of your own GLB, over the ground of a still scene. Every copy
    shares one mesh, so the file stays small. It checks slope, height, spacing and zones at the
    middle of each copy, not at its edge.
    """
    s = {**DEFAULTS, **settings}
    if not (1 <= s["count"] <= 5000 and s["seed"] >= 0 and 0 < s["size_m"] <= 1000 and 0 <= s["variety"] <= 0.9
            and s["spacing_m"] >= 0 and 0 <= s["slope_max"] <= 90 and s["height_min"] < s["height_max"]
            and s["route_gap_m"] >= 0 and (not s["route_reach_m"] or s["route_reach_m"] > s["route_gap_m"])
            and 0 <= s["upright"] <= 1 and 0 <= s["sink"] < 1 and s["name"].strip()):
        raise ValueError("A scatter setting is outside its range")
    if set(s["zones"]) - {"keep_out", "only"}:
        raise ValueError("zones can hold keep_out and only")
    land = list(meshes(doc, data))
    if not land:
        raise ValueError("No ground mesh in the scene")
    if s["ground"]:
        land = [m for m in land if m[0].casefold() == s["ground"].casefold()]
        if len(land) != 1:
            raise ValueError(f"Expected one mesh named {s['ground']!r}, found {len(land)}")
    _, v, f, _ = max(land, key=lambda m: np.ptp(m[1][:, [0, 2]], axis=0).prod())
    routes = [n["extras"]["route_xz_m"] for n in doc["nodes"] if "route_xz_m" in n.get("extras", {})]
    rng = np.random.default_rng([s["seed"], 9])
    p, n = places(v[f], s, routes[0] if routes else None, rng)

    nodes = doc["nodes"]
    group = root(doc, dict(name=s["name"], children=[]))
    if settings.get("item"):
        other, more = settings["item"]
        if other.get("animations"):
            raise ValueError("Use a still item")
        kids = merge(doc, data, other, more)
        shape = np.vstack([w for k in kids for _, w, _, _ in meshes(doc, data, k)])
        lo, hi = shape.min(0), shape.max(0)
        kinds = [(kids, max((hi - lo).max(), 1e-9), hi[1] - lo[1], [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])]
    else:
        kinds = []
        for k in range(min(6, s["count"])):
            add_mesh(doc, data, f"{s['name']} stone {k + 1}", *stone(rng), shapes.linear(s["color"]), 0, 0.92)
            doc["scenes"][doc.get("scene", 0)]["nodes"].pop()
            mesh = nodes.pop()["mesh"]
            kinds.append((mesh, 1.0, 0.72, [0, 0, 0]))

    def copy(i):
        """Copy a node and its children. The meshes stay shared."""
        node = {k: v for k, v in nodes[i].items() if k != "children"}
        kids = [copy(c) for c in nodes[i].get("children", [])]
        nodes.append({**node, "children": kids} if kids else node)
        return len(nodes) - 1

    sizes = s["size_m"] * np.exp(rng.normal(size=len(p)) * s["variety"]).clip(0.25, 4)
    up = np.array([0, 1, 0]) * s["upright"] + n * (1 - s["upright"])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    for i, (at, size, y) in enumerate(zip(p, sizes, up)):
        kind, whole, high, base = kinds[i % len(kinds)]
        x = np.cross(y, [0, 0, 1]) if abs(y[2]) < 0.9 else np.cross(y, [1, 0, 0])
        x /= np.linalg.norm(x)
        turn = Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], 1)) * Rotation.from_euler("y", rng.uniform(0, 360), degrees=True)
        scale = size / whole
        at = at - y * high * scale * s["sink"] - turn.apply(np.multiply(base, scale))
        node = dict(name=f"{s['name']} {i + 1}", translation=at.tolist(), rotation=turn.as_quat().tolist(), scale=[scale] * 3)
        if isinstance(kind, int):
            node["mesh"] = kind
        else:
            node["children"] = kind if i == 0 else [copy(k) for k in kind]
        nodes.append(node)
        nodes[group]["children"].append(len(nodes) - 1)
    nodes[group]["extras"] = dict(scatter=dict(placed=len(p), asked=s["count"]))


def listen(settings):
    path = settings.pop("item")
    if path is None:
        return {}
    settings["item"] = read_glb(path)
    return dict(item=recipe.note(path))


def options(p):
    add_options(p, DEFAULTS, NOTES)
    p.add_argument("--item", type=Path, help="GLB to copy, +Y up. Without it, the tool makes stones")


def main(argv=None):
    run("scatter", options, apply, lambda s: list(DEFAULTS), argv, listen)


if __name__ == "__main__":
    main()
