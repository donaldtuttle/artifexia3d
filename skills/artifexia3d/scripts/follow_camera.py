"""Add a camera that follows any part of a GLB, moving or still, with its own lag, bank and shake."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from art_scene import accessor, active, add_options, add_track, bounds, parents, resolve, root, run
from flight import meshes, pose, unit
from inspect_glb import Scene

DEFAULTS = dict(
    target="", view="path", distance=3.0, height=0.8, side=0.0, lag=0.15, look_ahead=0.0, bank=0.0,
    shake=0.0, fov=40.0, fps=30, duration=0.0, clearance=0.0, seed=3, name="Follow camera",
)
NOTES = dict(
    target="Name of the part to follow. Required",
    view="path stays behind the direction of travel, part stays behind the part's own +Z side, world keeps one direction",
    distance="Distance behind the target, in target sizes",
    height="Height above the target's middle, in target sizes",
    side="Offset to the right, in target sizes",
    lag="Seconds that the camera reacts late",
    look_ahead="Seconds that the camera aims ahead of the target",
    bank="Share of the target's roll that the camera copies, 0 to 1",
    shake="Camera shake in target sizes. 0 is steady, 0.005 is a lot",
    fov="Vertical field of view in degrees, 10 to 120",
    fps="Keyframes per second, 12 to 120",
    duration="Seconds to follow. 0 uses the longest clip",
    clearance="Least distance in meters from the camera to other parts. 0 does not check",
    seed="Variation of the shake",
    name="Name of the camera",
)


def follow(doc, data, node, times):
    """Return the world matrices of a node at these times, through every moving parent."""
    tracks = {}
    for clip in doc.get("animations", []):
        for c in clip["channels"]:
            key = c["target"].get("node"), c["target"]["path"]
            s = clip["samplers"][c["sampler"]]
            if key in tracks:
                raise ValueError("Two clips move the same part. Combine them first")
            tracks[key] = [accessor(doc, data, s[k]).astype(float) for k in ("input", "output")]
            if s.get("interpolation", "LINEAR") == "CUBICSPLINE":
                raise ValueError("Bake cubic curves to linear keys first")
    up, chain = parents(doc), []
    while node is not None:
        chain.append(node)
        node = up.get(node)
    world = np.tile(np.eye(4), (len(times), 1, 1))
    for i in reversed(chain):
        local = np.tile(Scene.local(doc["nodes"][i]), (len(times), 1, 1))
        found = {k: tracks.get((i, k)) for k in ("translation", "rotation", "scale")}
        if any(found.values()) and "matrix" in doc["nodes"][i]:
            raise ValueError("An animated part cannot also have a matrix")
        if found["rotation"] or found["scale"]:
            t, q, size = found["rotation"], found["rotation"], found["scale"]
            spin = np.tile(Rotation.from_quat(doc["nodes"][i].get("rotation", (0, 0, 0, 1))).as_matrix(), (len(times), 1, 1))
            if q:
                spin = Slerp(t[0], Rotation.from_quat(q[1]))(times.clip(t[0][0], t[0][-1])).as_matrix() if len(t[0]) > 1 else spin
            scale = np.tile(doc["nodes"][i].get("scale", (1, 1, 1)), (len(times), 1))
            if size:
                scale = np.stack([np.interp(times, size[0], c) for c in size[1].T], 1)
            local[:, :3, :3] = spin * scale[:, None]
        if found["translation"]:
            t, v = found["translation"]
            local[:, :3, 3] = np.stack([np.interp(times, t, c) for c in v.T], 1)
        world = world @ local
    return world


def apply(doc, data, settings):
    """Add a camera that follows one part. Without motion, it is a still camera placed the same
    way. It aims at the part's middle. Turn on clearance to stop it from passing through others.
    """
    s = {**DEFAULTS, **settings}
    if s["view"] not in ("path", "part", "world") or not (
        0 < s["distance"] <= 1000 and abs(s["height"]) <= 1000 and abs(s["side"]) <= 1000 and 0 <= s["lag"] <= 5
        and 0 <= s["look_ahead"] <= 10 and 0 <= s["bank"] <= 1 and 0 <= s["shake"] <= 0.1 and 10 <= s["fov"] <= 120
        and 12 <= s["fps"] <= 120 and 0 <= s["duration"] <= 600 and s["clearance"] >= 0 and s["seed"] >= 0 and s["name"].strip()
    ):
        raise ValueError("A camera setting is outside its range")
    if any(n.get("name") == s["name"] for n in doc["nodes"]):
        raise ValueError(f"The GLB already has a part named {s['name']}. Use another --name")
    node = resolve(doc, s["target"])
    ends = [doc["accessors"][x["input"]]["max"][0] for clip in doc.get("animations", []) for x in clip["samplers"]]
    seconds = s["duration"] or max(ends, default=0)
    K = max(1, round(seconds * s["fps"]))
    times = np.linspace(0, seconds, K + 1) if seconds else np.zeros(1)
    world = follow(doc, data, node, times)
    lo, hi = bounds(doc, data, node)
    size = float(np.linalg.norm(hi - lo))
    middle = np.linalg.inv(world[0]) @ np.r_[(lo + hi) / 2, 1]
    p = (world @ middle)[:, :3]
    spin = world[:, :3, :3] / np.linalg.norm(world[:, :3, :3], axis=1, keepdims=True)
    loop = len(p) > 2 and np.allclose(p[0], p[-1], atol=1e-4 * size) and np.allclose(spin[0], spin[-1], atol=1e-4)
    n = len(p) - 1 if loop else len(p)   # The last key of a loop repeats the first.
    p, spin, mode = p[:n], spin[:n], "wrap" if loop else "nearest"

    def soft(v, width):
        return gaussian_filter1d(v, width * s["fps"], axis=0, mode=mode) if n > 2 and width else v

    def shift(v, by):
        at = np.arange(n) + by * s["fps"]
        if loop:
            return np.stack([np.interp(at % n, np.arange(n + 1), np.r_[c, c[:1]]) for c in v.T], 1)
        return np.stack([np.interp(at.clip(0, n - 1), np.arange(n), c) for c in v.T], 1)

    travel = np.roll(p, -1, 0) - np.roll(p, 1, 0) if loop else np.gradient(p, axis=0) if n > 1 else p * 0
    travel = soft(travel * [1, 0, 1], 0.15)
    moving = np.linalg.norm(travel, axis=1).max(initial=0) > 1e-6 * size
    if s["view"] == "path" and moving:
        ahead = travel / np.linalg.norm(travel, axis=1, keepdims=True).clip(1e-9)
        if np.linalg.norm(ahead, axis=1).min() < 0.5:
            raise ValueError("The target stops or turns on the spot. Use --view part or world")
    elif s["view"] == "world":
        ahead = np.tile([0.0, 0, -1], (n, 1))
    else:
        ahead = -spin[:, :, 2] * [1, 0, 1]
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True).clip(1e-9)
    ahead = unit(soft(shift(ahead, -s["lag"]), s["lag"] / 2))
    right = np.cross(ahead, [0, 1, 0])
    cam = soft(shift(p, -s["lag"] / 2), s["lag"] / 3)
    cam = cam + size * (right * s["side"] - ahead * s["distance"] + np.array([0, 1, 0]) * s["height"])
    noise = np.random.default_rng(s["seed"]).normal(size=(n, 3))
    tremble = soft(noise, 0.035) if n > 2 and s["shake"] else noise * 0
    tremble *= s["shake"] / max(tremble.std(), 1e-12)
    view = unit(unit(shift(p, s["look_ahead"]) - cam - tremble * size) + tremble[:, ::-1] * 0.5)
    cam = cam + tremble * size
    # Roll is how far the part's own right side tips out of the horizon.
    roll = -np.arcsin(spin[:, 1, 0].clip(-1, 1))
    facing = pose(view, soft(shift(roll[:, None], -s["lag"]), s["lag"] / 2)[:, 0] * s["bank"])

    if s["clearance"]:
        own = set(active(doc, node))
        spots = []
        for i in active(doc):
            if i not in own and "mesh" in doc["nodes"][i]:
                for _, v, f, _ in (m for m in meshes(doc, data, i) if m):
                    spots += [v, v[f].mean(1)]
                    break
        if spots:
            gap = cKDTree(np.vstack(spots)).query(cam)[0]
            if gap.min() < s["clearance"]:
                raise ValueError(f"The camera passes {gap.min():.2f} m from another part, {gap.argmin() / s['fps']:.2f} s in. "
                                 "Change height, side or distance")
    lens = dict(yfov=float(np.radians(s["fov"])), znear=max(0.01 * size, 1e-4), zfar=float(1000 * size * max(s["distance"], 1)),
                aspectRatio=16 / 9)
    everything = bounds(doc, data)
    lens["zfar"] = float(max(lens["zfar"], 4 * np.linalg.norm(everything[1] - everything[0])))
    cameras = doc.setdefault("cameras", [])
    cameras.append(dict(name=s["name"], type="perspective", perspective=lens))
    made = root(doc, dict(name=s["name"], camera=len(cameras) - 1, translation=cam[0].tolist(), rotation=facing.as_quat()[0].tolist()))
    if seconds and (np.ptp(cam, axis=0).max() > 1e-6 * size or np.ptp(facing.as_quat(), axis=0).max() > 1e-6):
        clips = doc.get("animations") or doc.setdefault("animations", [dict(name="Camera", channels=[], samplers=[])])
        for path, v in (("translation", cam), ("rotation", facing.as_quat())):
            add_track(doc, data, clips[0], made, path, times, np.vstack([v, v[:1]]) if loop else v)


def options(p):
    add_options(p, DEFAULTS, NOTES, dict(view=["path", "part", "world"]))


def main(argv=None):
    run("follow_camera", options, apply, lambda s: list(DEFAULTS), argv)


if __name__ == "__main__":
    main()
