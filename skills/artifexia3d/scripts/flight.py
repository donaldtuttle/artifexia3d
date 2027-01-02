"""Fly a craft over a landscape on a loop, followed by a chase camera. Units are meters."""

import copy
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

import recipe
from art_scene import (
    accessor, active, add_options, add_track, closed_route, root, run, world_matrix,
)
from flythrough import _route
from inspect_glb import PACKED
from turntable import read_glb

DEFAULTS = dict(
    path="auto", ground="", duration=16.0, fps=60, altitude=27.0, climb=0.0, climb_at=0.66,
    climb_width=0.10, bank=66.0, clearance=6.0, craft_length=0.0, camera_distance=1.25,
    camera_height=0.30, camera_lag=0.0073, camera_roll=0.42, look_ahead=1.9, shake=0.0022, fov=66.0,
    route={},
)
NOTES = dict(
    path="Route. Auto follows the river of canyon.py or the boulevard of city.py, or else flies an oval",
    ground="Name of the ground mesh. Empty picks the widest one. Everything else is an obstacle",
    duration="Seconds for one loop",
    fps="Keyframes per second, 12 to 120",
    altitude="Usual height in meters above Y = 0. Rises where the ground needs it",
    climb="Extra height of one climb in meters. 0 stays low",
    climb_at="Place of the climb around the loop, 0 to 1",
    climb_width="Length of the climb as a share of the loop, 0.03 to 0.2",
    bank="Largest roll into a turn in degrees, 0 to 80",
    clearance="Least distance in meters from any part of the craft to the ground or an obstacle",
    craft_length="Resize the craft to this length in meters. 0 keeps its size",
    camera_distance="Camera distance behind, in craft lengths",
    camera_height="Camera height above the craft's path, in craft lengths",
    camera_lag="How late the camera reacts, as a share of the loop",
    camera_roll="Share of the craft's roll that the camera copies, 0 to 1",
    look_ahead="How far ahead of the craft the camera aims, in craft lengths",
    shake="Camera shake in craft lengths. 0 is steady",
    fov="Vertical field of view in degrees, 15 to 120",
    route='Your own loop, {"points": [[x, z], ...]} in meters, typed or a .json file. Use [x, y, z] to set heights too',
)
CRAFT, CAMERA = "Craft flight", "Chase camera"


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def merge(doc, data, other, more):
    """Append another GLB and return its root nodes. Every stored index moves by an offset."""
    if other.get("skins") or len(other.get("buffers", [])) != 1:
        raise ValueError("Use a craft GLB with one buffer and no skins")
    if any(x in PACKED for x in other.get("extensionsUsed", [])):
        raise ValueError("Export the craft without Draco or meshopt first")
    other = copy.deepcopy(other)
    data.extend(bytes(-len(data) % 4))
    start = len(data)
    data.extend(more[: other["buffers"][0]["byteLength"]])
    kinds = ("bufferViews", "accessors", "samplers", "images", "textures", "materials", "meshes",
             "cameras", "nodes")
    at = {k: len(doc.get(k, [])) for k in kinds}

    def textures(x):
        # Texture references look the same in every material slot and extension.
        if isinstance(x, dict):
            for key, value in x.items():
                if key.lower().endswith("texture") and isinstance(value, dict) and "index" in value:
                    value["index"] += at["textures"]
                elif key != "extras":
                    textures(value)
        elif isinstance(x, list):
            for value in x:
                textures(value)

    def move(item, key, kind):
        if key in item:
            item[key] += at[kind]

    for v in other.get("bufferViews", []):
        v["byteOffset"] = v.get("byteOffset", 0) + start
    for a in other.get("accessors", []):
        move(a, "bufferView", "bufferViews")
        for part in ("indices", "values"):
            move(a.get("sparse", {}).get(part, {}), "bufferView", "bufferViews")
    for i in other.get("images", []):
        if "uri" in i:
            raise ValueError("Use a self-contained craft GLB")
        move(i, "bufferView", "bufferViews")
    for t in other.get("textures", []):
        move(t, "sampler", "samplers")
        move(t, "source", "images")
        for e in t.get("extensions", {}).values():
            move(e, "source", "images")
    textures(other.get("materials", []))
    for m in other.get("meshes", []):
        for p in m["primitives"]:
            if "variants" in json.dumps(p.get("extensions", {})):
                raise ValueError("Export the craft with one material variant")
            move(p, "material", "materials")
            move(p, "indices", "accessors")
            for group in [p["attributes"], *p.get("targets", [])]:
                for k in group:
                    group[k] += at["accessors"]
    for n in other["nodes"]:
        if "KHR_lights_punctual" in n.get("extensions", {}):
            raise ValueError("Remove lights from the craft GLB first")
        move(n, "mesh", "meshes")
        move(n, "camera", "cameras")
        if "children" in n:
            n["children"] = [c + at["nodes"] for c in n["children"]]
    for clip in other.get("animations", []):
        for s in clip["samplers"]:
            s["input"] += at["accessors"]
            s["output"] += at["accessors"]
        for c in clip["channels"]:
            move(c["target"], "node", "nodes")
    for k in (*kinds, "animations"):
        if other.get(k):
            doc.setdefault(k, []).extend(other[k])
    for k in ("extensionsUsed", "extensionsRequired"):
        names = [*doc.get(k, []), *other.get(k, [])]
        if names:
            doc[k] = list(dict.fromkeys(names))
    return [n + at["nodes"] for n in other["scenes"][other.get("scene", 0)]["nodes"]]


def meshes(doc, data, start=None):
    """Yield (name, points, triangles) in world space."""
    for i in active(doc, start):
        node = doc["nodes"][i]
        if "mesh" not in node:
            continue
        m = world_matrix(doc, i)
        for p in doc["meshes"][node["mesh"]]["primitives"]:
            v = accessor(doc, data, p["attributes"]["POSITION"]) @ m[:3, :3].T + m[:3, 3]
            f = accessor(doc, data, p["indices"]) if "indices" in p else np.arange(len(v))
            yield node.get("name", ""), v, f.reshape(-1, 3), doc["materials"][p["material"]] if "material" in p else {}


def bank_and_heading(p, limit, k):
    """Return forward and right axes, smoothed turn rate and roll for a closed path."""

    def near(v, width):
        return gaussian_filter1d(v, width * k, axis=0, mode="wrap")

    forward = unit(near(unit(np.roll(p, -1, 0) - np.roll(p, 1, 0)), 5))
    right = unit(np.cross(forward, [0, 1, 0]))
    turn = near(((np.roll(forward, -1, 0) - np.roll(forward, 1, 0)) * right).sum(1), 9)
    # A soft limit keeps gentle turns gentle and stops sharp ones from rolling over.
    roll = np.radians(limit) * np.tanh(1.5 * turn / max(np.percentile(np.abs(turn), 93), 1e-9))
    return forward, right, turn, roll


def pose(forward, roll):
    """Rotation with -Z along forward, +Y up, rolled into the turn."""
    r = unit(np.cross(forward, [0, 1, 0]))
    u = np.cross(r, forward)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    return Rotation.from_matrix(np.stack([c * r - s * u, s * r + c * u, -forward], 2))


def rise(need, want, k):
    """Smallest smooth height that stays above need. Widening first by the full reach of the
    smoothing means no later average can dip below it."""
    reach = max(2, round(24 * k))
    w = np.hanning(2 * reach + 3)[1:-1]
    top = maximum_filter1d(np.maximum(need, want), 2 * reach + 1, mode="wrap")
    lifted = np.convolve(np.r_[top[-reach:], top, top[:reach]], w / w.sum(), "valid")
    base = gaussian_filter1d(want, 16 * k, mode="wrap")
    # Use the plain smooth path where it is already high enough.
    gap = np.convolve(np.r_[(x := maximum_filter1d(np.maximum(need - base, 0), 2 * reach + 1,
                                                   mode="wrap"))[-reach:], x, x[:reach]],
                      w / w.sum(), "valid")
    return np.minimum(lifted, base + gap)


def apply(doc, data, settings):
    """Fly a craft GLB (nose at -Z, +Y up) around a closed route over a Y-up landscape, rolling
    into turns, with a chase camera that trails it and a cockpit camera inside it. Checks the
    banked shape of the craft against the ground and every other mesh at each key. Bank is
    chosen for looks. It is not a physics model.
    """
    s = {**DEFAULTS, **settings}
    K = round(s["duration"] * s["fps"])
    if not (0 < s["duration"] <= 120 and 12 <= s["fps"] <= 120 and K >= 60):
        raise ValueError("Use up to 120 seconds, 12..120 fps and at least 60 keys")
    if not (0 <= s["bank"] <= 80 and s["clearance"] > 0 and 15 <= s["fov"] <= 120
            and 0 <= s["climb_at"] <= 1 and 0.03 <= s["climb_width"] <= 0.2 and s["climb"] >= 0
            and 0 <= s["camera_lag"] <= 0.1 and 0 <= s["camera_roll"] <= 1 and s["shake"] >= 0
            and s["camera_distance"] > 0 and s["look_ahead"] > 0 and s["craft_length"] >= 0):
        raise ValueError("A flight setting is outside its range")
    if doc.get("animations"):
        raise ValueError("Use a still landscape. Add other motion afterwards")
    k = K / 960  # Smoothing widths below are keys out of 960.

    # Landscape: one ground mesh plus obstacles.
    land = [m for m in meshes(doc, data) if (m[3].get("extras") or {}).get("passable") is not True]  # Not smoke.
    if not land:
        raise ValueError("No landscape mesh in the scene")
    # A city names its own ground, because its land has a hole where the city stands.
    named = s["ground"] or next((n["extras"]["ground"] for n in doc["nodes"]
                                 if isinstance(n.get("extras"), dict) and "route_xz_m" in n["extras"]
                                 and isinstance(n["extras"].get("ground"), str)), "")
    if named:
        picked = [m for m in land if m[0].casefold() == named.casefold()]
        if len(picked) != 1:
            raise ValueError(f"Expected one mesh named {named!r}, found {len(picked)}")
        ground = picked[0]
    else:
        ground = max(land, key=lambda m: np.ptp(m[1][:, [0, 2]], axis=0).prod())
    V = ground[1]
    lo, hi = V[:, [0, 2]].min(0), V[:, [0, 2]].max(0)

    # Route: closed, then resampled so that every key covers the same ground distance.
    routes = [n["extras"]["route_xz_m"] for n in doc["nodes"] if "route_xz_m" in n.get("extras", {})]
    kind = ("river" if routes else "oval") if s["path"] == "auto" else s["path"]
    wanted = None
    if s["route"]:
        if set(s["route"]) != {"points"}:
            raise ValueError('Use --route with {"points": [[x, z], ...]}')
        q = closed_route(s["route"]["points"])(np.linspace(0, 1, 4096, endpoint=False))
        if q.shape[1] == 3:
            wanted, q = q[:, 1], q[:, [0, 2]]
    elif kind == "river":
        if not routes:
            raise ValueError("Only canyon.py and city.py landscapes have a stored path")
        q = np.asarray(routes[0], float)
    else:
        q = _route(kind, 4096, lo, hi)[:-1]
    t = np.linspace(0, 1, 12001)
    q = np.stack([np.interp(t, np.linspace(0, 1, len(q) + 1), np.r_[c, c[:1]]) for c in q.T], 1)[:-1]
    q = gaussian_filter1d(q, 130, axis=0, mode="wrap")
    q = np.vstack([q, q[:1]])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    size = far[-1]

    def plan(d):
        return np.stack([np.interp(np.mod(d, size), far, c) for c in q.T], -1)

    # Craft: merge it, size it and keep its outline for the clearance test.
    other, more = settings["craft"]
    kids = merge(doc, data, other, more)
    craft = root(doc, dict(name=CRAFT, children=kids))
    top = doc["scenes"][doc.get("scene", 0)]["nodes"]
    solid = [v for name, v, _, look in meshes(doc, data, craft) if look.get("alphaMode") != "BLEND"]
    if not solid:
        raise ValueError("The craft has no solid parts")
    body = np.vstack(solid)
    a, b = body.min(0), body.max(0)
    length = b[2] - a[2]
    if s["craft_length"]:
        factor = s["craft_length"] / length
        doc["nodes"].append(dict(name="Craft size", scale=[factor] * 3, children=kids))
        doc["nodes"][craft]["children"] = [len(doc["nodes"]) - 1]
        body, a, b, length = body * factor, a * factor, b * factor, s["craft_length"]
    outline = body[ConvexHull(body).vertices]

    d = np.arange(K) / K * size
    share, wave = d / size, 2 * np.pi * d / size
    sway = min(10.0, 0.37 * s["altitude"])
    want = (s["altitude"] + sway * np.sin(2 * wave + 0.6) + 0.6 * sway * np.sin(5 * wave + 2)
            + s["climb"] * np.exp(-(((share - s["climb_at"] + 0.5) % 1 - 0.5) / s["climb_width"]) ** 2))
    if wanted is not None:
        want = np.interp(share, np.linspace(0, 1, 4097), np.r_[wanted, wanted[:1]])
    back = length * s["camera_distance"] * (1 + 0.18 * np.sin(2 * wave + 1) + 0.08 * np.sin(3 * wave))
    xz, trail = plan(d), plan(d - back)
    reach = 2 * np.linalg.norm(outline, axis=1).max() + 2 * (size / K) + back.max()
    close = cKDTree(q[::20]).query(V[:, [0, 2]], distance_upper_bound=reach + 60)[0] < np.inf
    if close.sum() < 4:
        raise ValueError("The route does not cross the ground")
    surface = LinearNDInterpolator(V[close][:, [0, 2]] - lo, V[close, 1])

    def floor(points):
        y = surface(points - lo)
        if np.isnan(y).any():
            raise ValueError("The flight leaves the ground mesh. Use a smaller route or wider ground")
        return y

    # Height depends on the roll, and the roll barely depends on height, so a few rounds settle.
    y = np.maximum(gaussian_filter1d(want, 16 * k, mode="wrap"), floor(xz) + s["clearance"])
    for _ in range(4):
        p = np.stack([xz[:, 0], y, xz[:, 1]], -1)
        forward, right, turn, roll = bank_and_heading(p, s["bank"], k)
        lead = np.clip(turn / max(np.abs(turn).max(), 1e-12), -1, 1)
        facing = pose(unit(forward + right * lead[:, None] * 0.10), roll)
        world = np.einsum("kij,nj->kni", facing.as_matrix(), outline)
        under = floor((world[:, :, [0, 2]] + xz[:, None]).reshape(-1, 2)).reshape(K, -1)
        need = (under - world[:, :, 1]).max(1) + s["clearance"]
        need = np.maximum(need, np.maximum(np.roll(need, 1), np.roll(need, -1)))
        y = rise(need, want, k)
    p = np.stack([xz[:, 0], y, xz[:, 1]], -1)
    low = float((world[:, :, 1] + y[:, None] - under).min())
    if low < s["clearance"] - 0.05:
        y = y + s["clearance"] - low
        p[:, 1], low = y, s["clearance"]

    # Camera: same route, later and smoother, swinging wide in turns.
    lag = round(s["camera_lag"] * K)

    def near(v, width):
        return gaussian_filter1d(v, width * k, axis=0, mode="wrap")

    behind = np.interp(np.mod(d - back, size), np.r_[d, size], np.r_[y, y[0]])
    cy = near(0.35 * behind + 0.65 * np.roll(y, lag // 2), 12)
    cy = cy + length * (s["camera_height"] + 0.07 * np.sin(3 * wave + 0.5))
    swing = near(np.roll(turn, lag), 14)
    offset = right * (-swing / max(np.abs(swing).max(), 1e-12) * 0.25 * length)[:, None]
    cam = near(np.stack([trail[:, 0], cy, trail[:, 1]], -1), 6) + offset
    tremble = near(np.random.default_rng(3).normal(size=(K, 3)), 2.2)
    tremble *= s["shake"] / max(tremble.std(), 1e-12)
    cam += tremble * length
    cam[:, 1] = rise(floor(cam[:, [0, 2]]) + 0.25 * length, cam[:, 1], k / 3)
    ahead = plan(d + s["look_ahead"] * length)
    aim = 0.62 * p + 0.38 * np.stack([ahead[:, 0], np.roll(y, -lag), ahead[:, 1]], -1)
    aim[:, 1] += 0.08 * length
    view = unit(unit(aim - cam) + tremble[:, ::-1] * 0.5)
    watching = pose(view, near(np.roll(roll, lag), 9) * s["camera_roll"])

    # Obstacles: compare the whole craft outline and the camera with their points and faces.
    nearest, events = {}, []
    for name, v, f, _ in land:
        if v is V:
            continue
        spots = np.vstack([v, v[f].mean(1), *[(v[f[:, i]] + v[f[:, i - 1]]) / 2 for i in range(3)]])
        spots = spots[cKDTree(p).query(spots, distance_upper_bound=reach + s["clearance"])[0] < np.inf]
        if not len(spots):
            continue
        tree = cKDTree(spots)
        gap = tree.query((world + p[:, None]).reshape(-1, 3))[0].reshape(K, -1).min(1)
        inside = ConvexHull(outline).equations
        rel = np.array(tree.query(p)[1])
        local = facing.inv().apply(spots[rel] - p)
        if (gap.min() < s["clearance"]) or ((local @ inside[:, :3].T + inside[:, 3]).max(1) < 0).any():
            raise ValueError(
                f"The craft passes {gap.min():.1f} m from {name or 'an obstacle'}, closer than "
                f"clearance, {gap.argmin() / s['fps']:.2f} s into the loop. Lower the bank, change "
                "the altitude or move the obstacle"
            )
        nearest[name or "Obstacle"] = [round(float(gap.min()), 1), round(float(gap.argmin() / s["fps"]), 2)]
        # One object flown past is an event. Rocks spread along the whole route are not.
        if np.ptp(v[:, [0, 2]], axis=0).max() < 0.25 * np.ptp(q, axis=0).max() and gap.min() < 60:
            events.append(dict(name=name or "Obstacle", kind="pass", at_s=round(float(gap.argmin() / s["fps"]), 4),
                               gap_m=round(float(gap.min()), 1)))
        if tree.query(cam)[0].min() < 0.1 * length:
            raise ValueError(f"The camera touches {name or 'an obstacle'}. Change camera_distance")

    lens = dict(yfov=float(np.radians(s["fov"])), znear=0.05 * length, zfar=float(4 * np.ptp(V, axis=0).max()),
                aspectRatio=16 / 9)
    cameras = doc.setdefault("cameras", [])
    first = len(cameras)
    cameras += [dict(name=CAMERA, type="perspective", perspective=lens),
                dict(name="Cockpit camera", type="perspective",
                     perspective={**lens, "yfov": float(np.radians(min(s["fov"] + 12, 120))),
                                  "znear": 0.015 * length})]
    chase = root(doc, dict(name=CAMERA, camera=first))
    top.insert(0, top.pop())
    doc["nodes"][craft]["children"].append(len(doc["nodes"]))
    doc["nodes"].append(dict(name="Cockpit camera", camera=first + 1,
                             translation=[float((a[0] + b[0]) / 2), float(a[1] + 0.55 * (b[1] - a[1])),
                                          float(a[2] - 0.03 * length)]))
    clip, times = dict(name="Flight", channels=[], samplers=[]), np.linspace(0, s["duration"], K + 1)
    # Sound, captions and quality control read the same list, so they stay in step with the motion.
    events += [dict(name=label, kind="mark", at_s=round(float(at / s["fps"]), 4))
               for label, at in (("Highest point", y.argmax()), ("Hardest turn", np.abs(roll).argmax()))]
    clip["extras"] = dict(events=sorted(events, key=lambda e: e["at_s"]))
    for node, place, turned in ((craft, p, facing.as_quat()), (chase, cam, watching.as_quat())):
        for name, v in (("translation", place), ("rotation", turned)):
            add_track(doc, data, clip, node, name, times, np.vstack([v, v[:1]]))
        doc["nodes"][node].update(translation=place[0].tolist(), rotation=turned[0].tolist())
    doc.setdefault("animations", []).append(clip)
    speed = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1) * s["fps"]
    doc["nodes"][craft]["extras"] = dict(flight=dict(
        loop_m=round(float(speed.sum() / s["fps"])), speed_m_s=[round(float(x)) for x in (speed.min(), speed.max())],
        lowest_part_above_ground_m=round(low, 2), peak_bank_deg=round(float(np.degrees(np.abs(roll)).max()), 1),
        highest_at_s=round(float(y.argmax() / s["fps"]), 2), nearest_obstacles_m_and_s=nearest))


def listen(settings):
    path = settings.pop("craft")
    if path is None:
        raise ValueError("Add --craft with the GLB that should fly")
    settings["craft"] = read_glb(path)
    return dict(craft=recipe.note(path))


def options(p):
    add_options(p, DEFAULTS, NOTES, dict(path=["auto", "river", "oval", "figure8"]))
    p.add_argument("--craft", type=Path, help="Craft GLB with its nose at -Z. Required")


def main(argv=None):
    run("flight", options, apply, lambda s: list(DEFAULTS), argv, listen)


if __name__ == "__main__":
    main()
