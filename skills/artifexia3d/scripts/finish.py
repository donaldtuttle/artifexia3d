"""Change named materials of any GLB, or give named parts another material."""

import copy

import numpy as np

from art_scene import active, add_options, resolve, run
from shapes import linear

DEFAULTS = dict(materials={}, parts={})
NOTES = dict(
    materials='{"Glass": {"color": "#A5580F", "roughness": 0.05}}, typed or a .json file. An unknown name makes a new material',
    parts='{"Cap": "Brass"} gives a part, with everything below it, a material by name',
)
# Every value that a finish can set, with its range. Colors are #RRGGBB.
VALUES = dict(metallic=(0, 1), roughness=(0, 1), opacity=(0, 1), glow=(0, 1000), clearcoat=(0, 1),
              clearcoat_roughness=(0, 1), transmission=(0, 1), ior=(1, 3))
OTHERS = ("color", "glow_color", "plain")


def check(name, look):
    if not isinstance(look, dict) or set(look) - {*VALUES, *OTHERS}:
        raise ValueError(f"{name}: a finish can set {', '.join((*OTHERS, *VALUES))}")
    for key, value in look.items():
        if key in VALUES:
            low, high = VALUES[key]
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"{name}: {key} must be between {low} and {high}")
        elif key == "plain" and type(value) is not bool:
            raise ValueError(f"{name}: plain is true or false")
        elif key != "plain":
            linear(value)


def paint(doc, material, look):
    """Apply one finish. Values that it leaves out stay as they are."""
    pbr = material.setdefault("pbrMetallicRoughness", {})
    extras = material.setdefault("extensions", {})

    def extension(name, **values):
        extras.setdefault(name, {}).update(values)
        used = doc.setdefault("extensionsUsed", [])
        if name not in used:
            used.append(name)

    if look.get("plain"):
        for holder in (pbr, material, *extras.values()):
            for key in [k for k in holder if k.endswith("Texture")]:
                del holder[key]
    rgba = list(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0)))
    if "color" in look:
        rgba[:3] = linear(look["color"]).tolist()
    if "opacity" in look:
        rgba[3] = float(look["opacity"])
        material["alphaMode"] = "BLEND" if rgba[3] < 1 else "OPAQUE"
    if "color" in look or "opacity" in look:
        pbr["baseColorFactor"] = rgba
    for key, slot in (("metallic", "metallicFactor"), ("roughness", "roughnessFactor")):
        if key in look:
            pbr[slot] = float(look[key])
    if "glow" in look or "glow_color" in look:
        color = linear(look.get("glow_color", look.get("color", "#FFFFFF")))
        if "glow_color" in look or not any(material.get("emissiveFactor", (0, 0, 0))):
            material["emissiveFactor"] = color.tolist()
        level = float(look.get("glow", 1))
        if level:
            extension("KHR_materials_emissive_strength", emissiveStrength=level)
        else:
            material["emissiveFactor"] = [0.0, 0.0, 0.0]
    if "clearcoat" in look or "clearcoat_roughness" in look:
        extension("KHR_materials_clearcoat", **{slot: float(look[key]) for key, slot in (
            ("clearcoat", "clearcoatFactor"), ("clearcoat_roughness", "clearcoatRoughnessFactor")) if key in look})
    if "transmission" in look:
        extension("KHR_materials_transmission", transmissionFactor=float(look["transmission"]))
    if "ior" in look:
        extension("KHR_materials_ior", ior=float(look["ior"]))
    if not extras:
        del material["extensions"]


def apply(doc, data, settings):
    """Change colors and finishes by material name, or swap the material of a part. Geometry and
    motion stay untouched. A color on a textured material tints its texture. Add "plain": true to
    remove the textures first.
    """
    s = {**DEFAULTS, **settings}
    if not s["materials"] and not s["parts"]:
        raise ValueError("Name at least one material or part")
    materials = doc.setdefault("materials", [])

    def named(name):
        return [i for i, m in enumerate(materials) if m.get("name", "").casefold() == name.casefold()]

    fresh = []
    for name, look in s["materials"].items():
        check(name, look)
        if not named(name):
            if "color" not in look:
                known = ", ".join(dict.fromkeys(m.get("name", "unnamed") for m in materials)) or "none"
                raise ValueError(f"There is no material named {name}. Give it a color to create it. Materials: {known}")
            materials.append(dict(name=name, pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=0.5)))
            fresh.append(name)
        for i in named(name):
            paint(doc, materials[i], look)
    owners = np.bincount([n["mesh"] for n in doc["nodes"] if "mesh" in n] or [0])
    for part, name in s["parts"].items():
        if not isinstance(name, str) or len(named(name)) != 1:
            raise ValueError(f"{part}: expected one material named {name!r}, found {len(named(str(name)))}")
        changed = 0
        for i in active(doc, resolve(doc, part)):
            node = doc["nodes"][i]
            if "mesh" not in node:
                continue
            if owners[node["mesh"]] > 1:   # Another part shares this mesh and keeps its look.
                owners[node["mesh"]] -= 1
                doc["meshes"].append(copy.deepcopy(doc["meshes"][node["mesh"]]))
                node["mesh"] = len(doc["meshes"]) - 1
                owners = np.append(owners, 1)
            for p in doc["meshes"][node["mesh"]]["primitives"]:
                p["material"] = named(name)[0]
                changed += 1
        if not changed:
            raise ValueError(f"{part} has no mesh")
    seen = {p.get("material") for i in active(doc) if "mesh" in doc["nodes"][i]
            for p in doc["meshes"][doc["nodes"][i]["mesh"]]["primitives"]}
    idle = [n for n in s["materials"] if not seen & set(named(n))]
    if idle:
        raise ValueError(f"No visible part uses {', '.join(idle)}. Assign it with parts")


def options(p):
    add_options(p, DEFAULTS, NOTES)


def main(argv=None):
    run("finish", options, apply, lambda s: list(DEFAULTS), argv)


if __name__ == "__main__":
    main()
