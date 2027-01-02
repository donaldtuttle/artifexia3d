"""Add glowing engine flames to a craft. Nested see-through cones fade to nothing and flicker."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

import shapes
from art_scene import (
    accessor, active, add_options, add_track, bounds, parents, resolve, run, store, world_matrix,
)

DEFAULTS = dict(
    part="", length=12.0, radius=1.0, outer_color="#1E78FF", core_color="#DDF6FF",
    strength=1.0, shells=18, flicker=0.10, bank_boost=0.28, duration=0.0, fps=60, seed=3,
)
NOTES = dict(
    part="Nozzle names, comma-separated. Empty uses every Exhaust marker",
    length="Flame length in nozzle radii",
    radius="Flame width compared with the nozzle",
    outer_color="Color of the wide, faint outer flame",
    core_color="Color of the narrow, bright core",
    strength="Brightness. 1 suits bloom with a threshold near 2",
    shells="Nested cones, 2 to 24. More look softer",
    flicker="Random change in length, 0 to 0.5. 0 holds still",
    bank_boost="Extra length in turns, if the craft is already flying. 0 turns it off",
    duration="Loop length in seconds. 0 follows the craft's flight, or uses 4",
    fps="Keyframes per second, 1 to 120",
    seed="Flicker variation",
)
# How far along the flame, and how wide. It swells slightly past the nozzle, then tapers.
PROFILE = ((0, 0.92), (0.12, 1.0), (0.35, 0.78), (0.65, 0.42), (1, 0.03))


def nozzles(doc, data, names):
    """Return (parent node, position, radius) for each flame, in the parent's space."""
    if names:
        found = [resolve(doc, n.strip()) for n in names.split(",")]
    else:
        found = [i for i in active(doc) if "exhaust_radius_m" in doc["nodes"][i].get("extras", {})]
    if not found:
        raise ValueError("No Exhaust markers here. Name the nozzles, such as --part 'Nozzle L'")
    result = []
    for i in found:
        radius = doc["nodes"][i].get("extras", {}).get("exhaust_radius_m")
        if radius:
            result.append((i, np.zeros(3), float(radius)))
            continue
        # An ordinary part: start at the middle of its rear (+Z) face, in its own space.
        par = parents(doc).get(i)
        inv = np.linalg.inv(world_matrix(doc, i))
        if par is not None and not np.allclose(inv[:3, :3] @ inv[:3, :3].T, np.eye(3), atol=1e-4):
            raise ValueError("Bake scale into the nozzle before adding a flame")
        lo, hi = bounds(doc, data, i)
        spot = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])
        result.append((i, inv[:3, :3] @ spot + inv[:3, 3], float(min(hi[:2] - lo[:2]) / 2 * 0.85)))
    return result


def flight(doc, data, node):
    """Return the clip length and bank share of the nearest flying ancestor, if there is one."""
    par, chain = parents(doc), {node}
    while node in par:
        node = par[node]
        chain.add(node)
    for clip in doc.get("animations", []):
        for c in clip["channels"]:
            if c["target"].get("node") in chain and c["target"]["path"] == "rotation":
                s = clip["samplers"][c["sampler"]]
                turn = Rotation.from_quat(accessor(doc, data, s["output"]))
                bank = np.abs(turn.apply([1, 0, 0])[:, 1])
                return accessor(doc, data, s["input"]).astype(float), bank / max(bank.max(), 1e-9)
    return None


def mix(a, b, t):
    rgb = [round(p * (1 - t) + q * t) for p, q in zip(bytes.fromhex(a[1:]), bytes.fromhex(b[1:]))]
    return "#" + bytes(rgb).hex()


def shell(doc, data, name, length, radius, color, strength, alpha):
    """Make one open cone. Vertex opacity falls to zero at the tip, so no edge shows."""
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    mesh = shapes.rings([np.stack([radius * w * np.cos(a), radius * w * np.sin(a),
                                   np.full(28, length * z)], 1) for z, w in PROFILE], cap=False)
    node = shapes.add_part(doc, data, name, mesh, color, 0.0, 1.0, strength, 60.0)
    doc["materials"][-1].update(alphaMode="BLEND", doubleSided=True)
    attrs = doc["meshes"][-1]["primitives"][0]["attributes"]
    fade = alpha * np.clip(1 - accessor(doc, data, attrs["POSITION"])[:, 2] / length, 0, 1) ** 1.7
    rgba = np.column_stack([np.ones((len(fade), 3)), fade])
    attrs["COLOR_0"] = store(doc, data, rgba, "VEC4", target=34962)
    return node


def apply(doc, data, settings):
    """Add engine flames at the Exhaust markers of hardsurface.py, or behind named nozzles.
    Flames point along the nozzle's own +Z, away from a nose at -Z. They glow but do not light
    other objects. Turn on bloom in the viewer. Run this after flight.py to stretch them in turns.
    """
    s = {**DEFAULTS, **settings}
    for color in (s["outer_color"], s["core_color"]):
        shapes.linear(color)
    if not (0 < s["length"] <= 200 and 0 < s["radius"] <= 10 and 0 < s["strength"] <= 100
            and 2 <= s["shells"] <= 24 and 0 <= s["flicker"] <= 0.5
            and 0 <= s["bank_boost"] <= 2 and 0 <= s["duration"] <= 600 and 1 <= s["fps"] <= 120):
        raise ValueError("A flame setting is outside its range")
    rng, clip = np.random.default_rng(s["seed"]), dict(name="Thrust", channels=[], samplers=[])
    for i, spot, r in nozzles(doc, data, s["part"]):
        kids, r, length = [], r * s["radius"], r * s["length"]
        for n, f in enumerate(np.linspace(0, 1, s["shells"]), 1):
            # Outside: wide, long, blue and faint. Inside: narrow, short, white and bright.
            share = 9 / s["shells"]
            kids.append(shell(doc, data, f"Flame {n}", length * (1 - 0.72 * f),
                              r * (1 - 0.715 * f), mix(s["outer_color"], s["core_color"], f**0.8),
                              s["strength"] * (2.2 + 13 * f**2),
                              min(1, share * (0.055 + 0.20 * f**1.6))))
        node = len(doc["nodes"])
        doc["nodes"].append(dict(name=f"Thrust {doc['nodes'][i].get('name', i)}", children=kids,
                                 translation=spot.tolist()))
        doc["nodes"][i].setdefault("children", []).append(node)
        flying = flight(doc, data, i)
        end = s["duration"] or (flying[0][-1] if flying else 4.0)
        if not s["flicker"] and not (flying and s["bank_boost"]):
            continue
        keys = max(2, round(end * s["fps"]))
        t = np.linspace(0, end, keys + 1)
        # Smoothing wraps around, and the last key repeats the first, so the loop has no jump.
        noise = gaussian_filter1d(rng.normal(size=keys), 1.1 * s["fps"] / 60, mode="wrap")
        wave = 1 + s["flicker"] * np.clip(noise / noise.std(), -2, 2)
        wave = np.append(wave, wave[0])
        boost = 1 + s["bank_boost"] * np.interp(t, *flying) if flying else 1
        scale = np.column_stack([wave**0.3, wave**0.3, wave * boost])
        add_track(doc, data, clip, node, "scale", t, scale)
    if clip["channels"]:
        doc.setdefault("animations", []).append(clip)


def options(p):
    add_options(p, DEFAULTS, NOTES)


def main(argv=None):
    run("plume", options, apply, lambda s: list(DEFAULTS), argv)


if __name__ == "__main__":
    main()
