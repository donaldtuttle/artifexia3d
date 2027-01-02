"""Model an aircraft or other hard-surface object from lofts, blades, boxes and rings in meters."""

import shapes
from art_scene import add_options, root, run

DEFAULTS = dict(
    preset="fighter", name="Craft", hull_color="#D9D5CC", dark_color="#24272E",
    metal_color="#5B616B", accent_color="#F2A900", parts={},
)
NOTES = dict(
    preset="Starting design. None uses only the entries in parts",
    name="Name of the group that holds every part",
    hull_color="Main color, used by parts that say hull",
    dark_color="Color used by parts that say dark",
    metal_color="Color used by parts that say metal",
    accent_color="Color used by parts that say accent",
    parts="Extra or replacement parts by name, as JSON. Null removes a preset part",
)
PART = dict(
    shapes=[], mirror=False, color="hull", metallic=0.0, roughness=0.4, glow=0.0, crease=34.0,
    exhaust=[],
)
# Lofts: [z, x, y, half width, half height, power]. Blades: [x, y, z, chord, thickness].
# Boxes: [x0, x1, y0, y1, z0, z1]. The nose points to -Z.
FIGHTER = {
    "Hull": dict(metallic=0.1, roughness=0.36, crease=28, shapes=[dict(loft=[
        [-11, 0, -0.25, 0.10, 0.07, 2], [-10.2, 0, -0.22, 0.34, 0.20, 2.1],
        [-8, 0, -0.10, 0.85, 0.48, 2.3], [-5, 0, 0.02, 1.35, 0.78, 2.6],
        [-2, 0, 0.10, 1.72, 1.02, 3], [1.5, 0, 0.14, 1.90, 1.14, 3.4],
        [5, 0, 0.14, 1.85, 1.06, 3.6], [7.4, 0, 0.12, 1.45, 0.82, 3.6]])]),
    "Canopy": dict(color="#0A1016", roughness=0.05, crease=50, shapes=[dict(sides=32, loft=[
        [-7, 0, 0.42, 0.08, 0.05, 2], [-6.2, 0, 0.52, 0.50, 0.34, 2],
        [-4.9, 0, 0.72, 0.78, 0.58, 2], [-3.3, 0, 0.90, 0.86, 0.60, 2.1],
        [-1.9, 0, 1.05, 0.70, 0.38, 2.2], [-1.2, 0, 1.10, 0.40, 0.12, 2.2]])]),
    "Spine": dict(color="dark", metallic=0.3, roughness=0.45, shapes=[
        dict(box=[-0.62, 0.62, 1.0, 1.62, -1.3, 6.6], taper=0.22),
        dict(box=[-0.3, 0.3, 1.55, 1.85, 1.2, 5.8], taper=0.12)]),
    "Nacelles": dict(mirror=True, metallic=0.1, roughness=0.36, crease=28, shapes=[dict(loft=[
        [-1.2, 2.75, 0.05, 0.92, 0.84, 2.6], [-0.2, 2.75, 0.05, 1.08, 1.0, 2.6],
        [3, 2.75, 0.05, 1.14, 1.06, 2.5], [6.6, 2.75, 0.05, 1.08, 1.0, 2.3],
        [8.1, 2.75, 0.05, 0.95, 0.90, 2]])]),
    "Intakes": dict(mirror=True, color="#07090C", roughness=0.7, shapes=[dict(loft=[
        [-1.34, 2.75, 0.05, 0.74, 0.66, 2.6], [-1.15, 2.75, 0.05, 0.78, 0.70, 2.6]])]),
    "Nozzles": dict(mirror=True, color="metal", metallic=0.9, roughness=0.32, shapes=[
        dict(ring=[2.75, 0.05], profile=[[7.9, 1.0], [8.3, 1.04], [9.3, 0.86], [9.3, 0.74],
                                         [8.4, 0.80], [7.95, 0.80]])]),
    "Engine glow": dict(mirror=True, color="#58C8FF", glow=26, shapes=[dict(sides=36, loft=[
        [8.02, 2.75, 0.05, 0.78, 0.78, 2], [8.62, 2.75, 0.05, 0.70, 0.70, 2]])]),
    "Wings": dict(mirror=True, metallic=0.1, roughness=0.38, shapes=[
        dict(blade=[[3.4, -0.1, -0.2, 6.9, 0.46], [6.3, -0.42, 2.5, 4.7, 0.28]])]),
    "Wing bands": dict(mirror=True, color="accent", roughness=0.42, shapes=[
        dict(blade=[[6.3, -0.42, 2.5, 4.7, 0.29], [7.1, -0.51, 3.25, 4.1, 0.25]])]),
    "Wing tips": dict(mirror=True, color="dark", metallic=0.3, roughness=0.42, shapes=[
        dict(blade=[[7.1, -0.51, 3.25, 4.1, 0.245], [9.2, -0.74, 5.2, 2.5, 0.14]])]),
    "Fins": dict(mirror=True, metallic=0.1, roughness=0.38, shapes=[
        dict(thick="x", blade=[[2.95, 0.85, 3.9, 4.3, 0.30], [3.75, 3.0, 6.2, 2.6, 0.17]])]),
    "Fin caps": dict(mirror=True, color="accent", roughness=0.42, shapes=[
        dict(thick="x", blade=[[3.75, 3.0, 6.2, 2.6, 0.175], [4.0, 3.65, 6.9, 2.05, 0.11]])]),
    "Canards": dict(mirror=True, color="dark", metallic=0.3, roughness=0.42, shapes=[
        dict(blade=[[0.9, -0.1, -7.6, 2.3, 0.2], [2.9, -0.3, -6.2, 1.1, 0.09]])]),
    "Panels": dict(mirror=True, color="metal", metallic=0.6, roughness=0.42, shapes=[
        dict(box=[1.0, 1.55, 1.02, 1.19, 0, 1.6], taper=0.05),
        dict(box=[1.0, 1.55, 1.00, 1.17, 2.1, 3.0], taper=0.05),
        dict(box=[1.0, 1.50, 0.98, 1.13, 3.5, 5.8], taper=0.05),
        dict(box=[2.35, 3.15, 0.95, 1.17, 1.0, 4.4], taper=0.07),
        dict(box=[4.2, 5.6, -0.02, 0.18, 3.2, 4.6], taper=0.05)]),
    "Tail plate": dict(color="dark", metallic=0.4, shapes=[
        dict(box=[-1.15, 1.15, -0.42, 0.66, 7.35, 7.62], taper=0.06)]),
    "Nose stripe": dict(color="accent", roughness=0.42, shapes=[
        dict(box=[-0.13, 0.13, 0.18, 0.47, -9.0, -7.1], taper=0.04)]),
    "Port light": dict(color="#FF2A1A", glow=14, shapes=[dict(sides=12, loft=[
        [7.4, -9.2, -0.74, 0.1, 0.1, 2], [7.85, -9.2, -0.74, 0.14, 0.1, 2]])]),
    "Starboard light": dict(color="#22FF6A", glow=14, shapes=[dict(sides=12, loft=[
        [7.4, 9.2, -0.74, 0.1, 0.1, 2], [7.85, 9.2, -0.74, 0.14, 0.1, 2]])]),
    # Empty markers at the nozzle exits: [x, y, z, radius]. plume.py puts flames there.
    "Exhaust": dict(mirror=True, exhaust=[2.75, 0.05, 8.7, 0.84]),
}
KINDS = dict(
    loft=(("loft", "sides"), lambda s: shapes.loft(s["loft"], s.get("sides", 40))),
    blade=(("blade", "thick"), lambda s: shapes.blade(s["blade"], s.get("thick", "y"))),
    box=(("box", "taper"), lambda s: shapes.box(s["box"], s.get("taper", 0.0))),
    ring=(("ring", "profile", "sides"),
          lambda s: shapes.ring(s["ring"], s["profile"], s.get("sides", 36))),
)


def build(shape):
    """Turn one JSON shape into a mesh."""
    kinds = [k for k in KINDS if isinstance(shape, dict) and k in shape]
    if len(kinds) != 1:
        raise ValueError("Each shape needs exactly one of " + ", ".join(KINDS))
    keys, make = KINDS[kinds[0]]
    if set(shape) - set(keys):
        raise ValueError(f"A {kinds[0]} accepts only {', '.join(keys)}")
    sides = shape.get("sides", 40)
    if type(sides) is not int or not 3 <= sides <= 256:
        raise ValueError("Use 3 to 256 sides")
    return make(shape)


def apply(doc, data, settings):
    """Model a hard-surface craft with named parts. Start from the fighter preset, restyle it
    with colors, and change, add or remove parts with JSON. Units are meters, -Z is the nose
    and +Y is up. Parts overlap like a display model and are not one printable solid.
    """
    s = {**DEFAULTS, **settings}
    if s["preset"] not in ("fighter", "none"):
        raise ValueError("Use preset fighter or none")
    parts = dict(FIGHTER) if s["preset"] == "fighter" else {}
    for name, entry in s["parts"].items():
        if entry is None:
            if parts.pop(name, None) is None:
                raise ValueError(f"The preset has no part named {name}")
            continue
        if not isinstance(entry, dict) or set(entry) - set(PART):
            raise ValueError(f"{name} accepts only {', '.join(PART)}")
        parts[name] = {**parts.get(name, {}), **entry}
    if not any(p.get("shapes") for p in parts.values()) or len(parts) > 200:
        raise ValueError("Use 1 to 200 parts, with at least one shape")
    children = []
    for name, entry in parts.items():
        p = {**PART, **entry}
        if p["exhaust"]:
            x, y, z, radius = map(float, p["exhaust"])
            sides = [("left", -x), ("right", x)] if p["mirror"] else [("", x)]
            for side, x in sides:
                doc["nodes"].append(dict(name=f"{name} {side}".strip(), translation=[x, y, z],
                                         extras=dict(exhaust_radius_m=radius)))
                children.append(len(doc["nodes"]) - 1)
            continue
        if not p["shapes"]:
            raise ValueError(f"{name} has no shapes")
        mesh = shapes.join([build(x) for x in p["shapes"]])
        if p["mirror"]:
            mesh = shapes.join([mesh, shapes.mirror(mesh)])
        color = s.get(f"{p['color']}_color", p["color"])
        children.append(shapes.add_part(doc, data, name, mesh, color, p["metallic"],
                                        p["roughness"], p["glow"], p["crease"]))
    root(doc, dict(name=s["name"] or "Craft", children=children))


def options(p):
    add_options(p, DEFAULTS, NOTES, dict(preset=["fighter", "none"]), reads=False)


def main(argv=None):
    run("hardsurface", options, apply, lambda s: list(DEFAULTS), argv)


if __name__ == "__main__":
    main()
