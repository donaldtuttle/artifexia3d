"""Shared glTF 2.0 geometry, animation and command helpers for the product tools."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation, Slerp

import recipe
from inspect_glb import Scene, PACKED
from turntable import read_glb, write_glb


def empty_scene():
    return {
        "asset": {"version": "2.0", "generator": "ArtIfexia3D"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
    }, bytearray()


def load(path):
    doc, data = read_glb(Path(path))
    if len(doc["buffers"]) != 1 or any("uri" in i for i in doc.get("images", [])):
        raise ValueError("Use a self-contained GLB")
    if any(x in PACKED for x in doc.get("extensionsUsed", []) + doc.get("extensionsRequired", [])):
        raise ValueError("Export without Draco or meshopt first")
    length = doc["buffers"][0]["byteLength"]
    if length < 0 or length > len(data):
        raise ValueError("Invalid GLB buffer length")
    return doc, data


def save(doc, data, path, steps=None):
    data.extend(bytes(-len(data) % 4))
    doc.setdefault("buffers", [{}])[0]["byteLength"] = len(data)
    warnings = recipe.stamp(doc, data, steps) if steps else []
    write_glb(path, doc, data)
    return warnings


class Reader:
    """Reuse the inspector's interleaved, sparse and normalized accessor handling."""

    view, read = Scene.view, Scene.read

    def __init__(self, doc, data):
        self.doc, self.data = doc, data


def accessor(doc, data, index):
    a = Reader(doc, data).read(index)
    return a.ravel() if doc["accessors"][index]["type"] == "SCALAR" else a


def store(doc, data, values, kind, *, indices=False, target=None, limits=False):
    arr = np.asarray(values, dtype="<u4" if indices else "<f4")
    if not len(arr) or not np.isfinite(arr).all():
        raise ValueError("GLB arrays must contain finite values")
    data.extend(bytes(-len(data) % 4))
    view = dict(buffer=0, byteOffset=len(data), byteLength=arr.nbytes)
    if target:
        view["target"] = target
    data.extend(arr.tobytes())
    views = doc.setdefault("bufferViews", [])
    views.append(view)
    a = dict(
        bufferView=len(views) - 1,
        componentType=5125 if indices else 5126,
        count=len(arr),
        type=kind,
    )
    if limits:
        a.update(min=np.atleast_1d(arr.min(0)).tolist(), max=np.atleast_1d(arr.max(0)).tolist())
    acc = doc.setdefault("accessors", [])
    acc.append(a)
    return len(acc) - 1


def root(doc, node):
    nodes = doc.setdefault("nodes", [])
    nodes.append(node)
    doc["scenes"][doc.get("scene", 0)].setdefault("nodes", []).append(len(nodes) - 1)
    return len(nodes) - 1


def add_mesh(doc, data, name, positions, normals, uv, faces, color, metallic=0.0, roughness=0.35):
    rgb = list(map(float, color))
    if len(rgb) == 3:
        rgb.append(1.0)
    if len(rgb) != 4 or not all(0 <= n <= 1 for n in [*rgb, metallic, roughness]):
        raise ValueError("Use linear colors, metallic and roughness between 0 and 1")
    p, n, tex = map(np.asarray, (positions, normals, uv))
    idx = np.asarray(faces).ravel()
    if (
        p.shape != (len(p), 3)
        or n.shape != p.shape
        or tex.shape != (len(p), 2)
        or not len(idx)
        or len(idx) % 3
        or idx.min() < 0
        or idx.max() >= len(p)
    ):
        raise ValueError("Invalid geometry for " + name)
    mats = doc.setdefault("materials", [])
    mats.append(
        dict(
            name=name,
            pbrMetallicRoughness=dict(
                baseColorFactor=rgb, metallicFactor=metallic, roughnessFactor=roughness
            ),
        )
    )
    attrs = dict(
        POSITION=store(doc, data, p, "VEC3", target=34962, limits=True),
        NORMAL=store(doc, data, n, "VEC3", target=34962),
        TEXCOORD_0=store(doc, data, tex, "VEC2", target=34962),
    )
    primitive = dict(
        attributes=attrs,
        material=len(mats) - 1,
        indices=store(doc, data, idx, "SCALAR", indices=True, target=34963),
    )
    meshes = doc.setdefault("meshes", [])
    meshes.append(dict(name=name, primitives=[primitive]))
    return root(doc, dict(name=name, mesh=len(meshes) - 1))


def add_track(doc, data, clip, node, path, times, values):
    t, v = np.asarray(times, dtype="<f4"), np.asarray(values, dtype="<f4")
    if t.ndim != 1 or len(t) < 2 or t[0] < 0 or (np.diff(t) <= 0).any():
        raise ValueError("Expected increasing nonnegative key times")
    k = 4 if path == "rotation" else 3
    if v.shape != (len(t), k) or path not in ("translation", "rotation", "scale"):
        raise ValueError("Invalid animation channel")
    if k == 4:
        lengths = np.linalg.norm(v, axis=1)
        if np.any(lengths < 1e-8):
            raise ValueError("Zero quaternion")
        v = v / lengths[:, None]
        v[1:] *= np.cumprod(np.where((v[1:] * v[:-1]).sum(1) < 0, -1.0, 1.0))[:, None]
    samplers = clip.setdefault("samplers", [])
    samplers.append(
        dict(
            input=store(doc, data, t, "SCALAR", limits=True),
            output=store(doc, data, v, "VEC" + str(k)),
            interpolation="LINEAR",
        )
    )
    clip.setdefault("channels", []).append(
        dict(sampler=len(samplers) - 1, target=dict(node=int(node), path=path))
    )


def parents(doc):
    mapping = {}
    for i, n in enumerate(doc["nodes"]):
        for j in n.get("children", []):
            if j in mapping:
                raise ValueError("Node with multiple parents")
            mapping[j] = i
    return mapping


def active(doc, index=None):
    stack = [index] if index is not None else list(doc["scenes"][doc.get("scene", 0)]["nodes"])
    visited = set()
    while stack:
        i = stack.pop()
        if i in visited or i < 0 or i >= len(doc["nodes"]):
            raise ValueError("Invalid scene hierarchy")
        visited.add(i)
        yield i
        stack.extend(doc["nodes"][i].get("children", []))


def resolve(doc, name):
    found = [
        i for i in active(doc) if doc["nodes"][i].get("name", "").casefold() == name.casefold()
    ]
    if not name or len(found) != 1:
        raise ValueError(f"Expected one active node named {name!r}, found {len(found)}")
    return found[0]


def world_matrix(doc, index):
    par, result, seen = parents(doc), np.eye(4), set()
    while index is not None:
        if index in seen:
            raise ValueError("Cycle in nodes")
        seen.add(index)
        result = Scene.local(doc["nodes"][index]) @ result
        index = par.get(index)
    return result


def mesh_points(doc, data, index):
    """Return the points that a node's mesh uses at rest, in the node's own space."""
    node = doc["nodes"][index]
    if "skin" in node or "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
        raise ValueError("Bake skinning and instances before measuring the assembly")
    mesh, found = doc["meshes"][node["mesh"]], []
    for prim in mesh["primitives"]:
        p = accessor(doc, data, prim["attributes"]["POSITION"]).astype(float)
        for w, target in zip(node.get("weights", mesh.get("weights", [])), prim.get("targets", [])):
            if w and "POSITION" in target:
                p += w * accessor(doc, data, target["POSITION"])
        if "indices" in prim:
            p = p[np.unique(accessor(doc, data, prim["indices"]))]
        found.append(p)
    return np.concatenate(found)


def bounds(doc, data, index=None):
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for i in active(doc, index):
        if "mesh" not in doc["nodes"][i]:
            continue
        mat = world_matrix(doc, i)
        p = mesh_points(doc, data, i) @ mat[:3, :3].T + mat[:3, 3]
        low, high = np.minimum(low, p.min(0)), np.maximum(high, p.max(0))
    if not np.isfinite([low, high]).all():
        raise ValueError("No measurable mesh")
    return low, high


def sample_track(keys, values, mode, path, times):
    """Evaluate an animation channel the way glTF defines it. Ends hold their value."""
    t = np.clip(times, keys[0], keys[-1])
    i = np.clip(np.searchsorted(keys, t, "right") - 1, 0, len(keys) - 1)
    if mode == "CUBICSPLINE":
        before, values, after = values[::3], values[1::3], values[2::3]
    if mode == "STEP" or len(keys) == 1:
        return values[i]
    if mode == "CUBICSPLINE":
        i = np.minimum(i, len(keys) - 2)
        h = (keys[i + 1] - keys[i])[:, None]
        u = (t - keys[i])[:, None] / h
        return (
            (2 * u**3 - 3 * u**2 + 1) * values[i]
            + h * (u**3 - 2 * u**2 + u) * after[i]
            + (3 * u**2 - 2 * u**3) * values[i + 1]
            + h * (u**3 - u**2) * before[i + 1]
        )
    if path == "rotation":
        return Slerp(keys, Rotation.from_quat(values))(t).as_quat()
    return np.column_stack([np.interp(t, keys, v) for v in values.T])


def motion_bounds(doc, data):
    """Return the bounds of the resting model and of every clip, at each key and between keys."""
    low, high = bounds(doc, data)
    up, shapes = parents(doc), {}
    for clip in doc.get("animations", []):
        tracks, times = {}, [np.zeros(1)]
        for channel in clip["channels"]:
            node, path = channel["target"].get("node"), channel["target"]["path"]
            if node is None or path not in ("translation", "rotation", "scale"):
                continue
            sampler = clip["samplers"][channel["sampler"]]
            mode = sampler.get("interpolation", "LINEAR")
            keys = accessor(doc, data, sampler["input"]).astype(float)
            values = accessor(doc, data, sampler["output"]).astype(float)
            tracks.setdefault(node, {})[path] = (keys, values, mode)
            # A turn or a curve can reach farthest between two keys.
            curved = mode == "CUBICSPLINE" or path == "rotation" and mode != "STEP"
            part = 4 if curved else 1
            at = np.arange((len(keys) - 1) * part + 1) / part
            times.append(np.interp(at, np.arange(len(keys)), keys))
        times = np.unique(np.concatenate([*times, np.linspace(0, max(map(np.max, times)), 33)]))
        locals_ = {}
        for node, paths in tracks.items():
            n, trs = doc["nodes"][node], {}
            for path, rest in (("translation", [0, 0, 0]), ("rotation", [0, 0, 0, 1]), ("scale", [1, 1, 1])):
                still = np.tile(np.asarray(n.get(path, rest), float), (len(times), 1))
                trs[path] = sample_track(*paths[path], path, times) if path in paths else still
            m = np.tile(np.eye(4), (len(times), 1, 1))
            m[:, :3, :3] = Rotation.from_quat(trs["rotation"]).as_matrix() * trs["scale"][:, None]
            m[:, :3, 3] = trs["translation"]
            locals_[node] = m
        for i in active(doc):
            chain = [i]
            while chain[-1] in up:
                chain.append(up[chain[-1]])
            if "mesh" not in doc["nodes"][i] or not tracks.keys() & set(chain):
                continue
            world = np.eye(4)[None]
            for j in chain:
                world = (locals_[j] if j in locals_ else Scene.local(doc["nodes"][j])) @ world
            if i not in shapes:
                shapes[i] = mesh_points(doc, data, i)
                try:
                    shapes[i] = shapes[i][ConvexHull(shapes[i]).vertices]
                except QhullError:
                    pass  # A flat or tiny part keeps all its points.
            for some in np.array_split(world, len(world) // 64 + 1):
                p = some[:, :3, :3] @ shapes[i].T + some[:, :3, 3:]
                low = np.minimum(low, p.min((0, 2)))
                high = np.maximum(high, p.max((0, 2)))
    return low, high


def check_settings(defaults, settings):
    if not isinstance(settings, dict) or set(settings) - set(defaults):
        raise ValueError("Unknown setting")
    for k, default in defaults.items():
        v = settings[k]
        if isinstance(default, float):
            if type(v) not in (float, int) or not math.isfinite(v):
                raise ValueError("Use a finite number for " + k)
        elif type(v) is not type(default):
            raise ValueError("Incorrect type for " + k)


def json_object(text):
    """Read a JSON object typed on the command line, or the .json file it names."""
    if text.lower().endswith(".json"):
        text = Path(text).read_text(encoding="utf-8")
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Use a JSON object")
    return value


def closed_route(points, least=4):
    """Return a smooth closed curve through [x, z] or [x, y, z] points in meters, as a function of 0..1."""
    try:
        q = np.asarray(points, float)
    except (TypeError, ValueError):
        raise ValueError("Use route points such as [[x, z], ...] in meters") from None
    if q.ndim != 2 or q.shape[1] not in (2, 3) or len(q) < least or not np.isfinite(q).all():
        raise ValueError(f"Use at least {least} route points, all [x, z] or all [x, y, z] in meters")
    if np.allclose(q[0], q[-1]):
        q = q[:-1]
    q = np.vstack([q, q[:1]])
    steps = np.linalg.norm(np.diff(q, axis=0), axis=1)
    if steps.min() < 1e-6 or np.abs(q).max() > 30000:
        raise ValueError("Route points must differ from their neighbors and stay within 30 km")
    far = np.r_[0, np.cumsum(steps)]
    curve = CubicSpline(far / far[-1], q, bc_type="periodic")
    return lambda t: curve(np.asarray(t) % 1)


def add_options(p, defaults, notes, choices=None, reads=True):
    """Add a tool's options. Each note also explains the setting to users of remake.py."""
    if reads:
        p.add_argument("input", type=Path, help="Self-contained GLB")
    p.add_argument("output", type=Path, help="New .glb path")
    for name, value in defaults.items():
        p.add_argument(
            "--" + name.replace("_", "-"),
            default=value,
            type=json_object if isinstance(value, dict) else type(value),
            choices=(choices or {}).get(name),
            help=notes[name],
        )


def run(script, options, apply, uses, argv=None, listen=None, more=None):
    """Run a tool as a command and store its settings in the result.

    `uses` returns the names of the settings that matter. `listen` replaces the path of
    another input with its content, and describes that input for the recipe. `more` adds
    options for extra files that the GLB does not depend on.
    """
    p = argparse.ArgumentParser(description=apply.__doc__)
    options(p)
    if more:
        more(p)
    a = p.parse_args(argv)
    if a.output.suffix.lower() != ".glb" or a.output.exists() or a.output.is_symlink():
        p.error("Choose a fresh .glb path")
    settings = {k: v for k, v in vars(a).items() if k not in ("input", "output")}
    try:
        inputs = listen(settings) if listen else {}
        step = recipe.step(script, p, a, uses(settings), **inputs)
        if hasattr(a, "input"):
            doc, data = load(a.input)
            steps = recipe.follow(a.input, doc, data, step)
        else:
            (doc, data), steps = empty_scene(), [step]
        apply(doc, data, settings)
        warnings = save(doc, data, a.output, steps)
    except (
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        OverflowError,
        OSError,
        struct.error,
        np.linalg.LinAlgError,
    ) as exc:
        p.error(str(exc))
    except MemoryError:
        p.error("Not enough memory for this input")
    info = dict(output=str(a.output), steps=[s["script"] for s in steps])
    print(json.dumps({**info, "warnings": warnings} if warnings else info))
