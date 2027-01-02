"""Hard-surface building blocks: lofts, blades, boxes, rings, mirroring and crease-aware normals.

Every builder returns (vertices, faces) in meters with outward faces. +Y is up, -Z is the nose
and +X is the right side. Closed shapes are watertight.
"""

import io

import numpy as np

from art_scene import add_mesh

SAMPLERS = [dict(magFilter=9729, minFilter=9987, wrapS=w, wrapT=w) for w in (33071, 10497)]


def linear(color):
    """Turn #RRGGBB into the linear values that glTF stores."""
    try:
        if len(color) != 7 or color[0] != "#":
            raise ValueError
        c = np.array(list(bytes.fromhex(color[1:]))) / 255
    except (ValueError, TypeError):
        raise ValueError(f"Use a color such as #D9D5CC, not {color!r}") from None
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def volume(v, f):
    """Six times the signed volume. Positive means the faces point outward."""
    q = v[f]
    return np.einsum("ij,ij->", q[:, 0], np.cross(q[:, 1], q[:, 2]))


def rings(stations, cap=True, loop=False):
    """Skin equal-sized rings of points. Cap the ends, or join the last ring to the first."""
    r = np.asarray(stations, float)
    if r.ndim != 3 or r.shape[0] < 2 or r.shape[1] < 3 or not np.isfinite(r).all():
        raise ValueError("Use two or more rings with the same number of points")
    n, k = r.shape[:2]
    v, i, j = r.reshape(-1, 3), *np.meshgrid(np.arange(n if loop else n - 1), np.arange(k))
    i, j = i.ravel(), j.ravel()
    a, b = i * k + j, i * k + (j + 1) % k
    c, d = (i + 1) % n * k + j, (i + 1) % n * k + (j + 1) % k
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    if cap and not loop:
        v, j, end = np.vstack([v, r[0].mean(0), r[-1].mean(0)]), np.arange(k), (n - 1) * k
        first = np.stack([np.full(k, n * k), (j + 1) % k, j], 1)
        last = np.stack([np.full(k, n * k + 1), end + j, end + (j + 1) % k], 1)
        f = np.concatenate([f, first, last])
    return v, (f if volume(v, f) >= 0 else f[:, ::-1])


def loft(sections, sides=40):
    """Skin superellipses along Z. Each section is [z, x, y, half width, half height, power].

    Power 2 is an ellipse. 2.5 to 3.5 gives the boxy but soft look of a fuselage.
    """
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    c, s, out = np.cos(a), np.sin(a), []
    for z, x, y, w, h, power in sections:
        if min(w, h) <= 0 or not 1 <= power <= 12:
            raise ValueError("Loft sections need positive half sizes and a power from 1 to 12")
        px = x + w * np.sign(c) * abs(c) ** (2 / power)
        py = y + h * np.sign(s) * abs(s) ** (2 / power)
        out.append(np.stack([px, py, np.full(sides, z)], 1))
    return rings(out)


# Chord position and thickness of a faceted wing section, from nose to trailing edge.
SECTION = ((0, 0), (0.28, 0.5), (0.7, 0.42), (1, 0.06), (1, -0.06), (0.7, -0.42), (0.28, -0.5))


def blade(stations, thick="y"):
    """Skin a wing or fin. Each station is [x, y, z of the leading edge, chord, thickness].

    Thickness runs along y for a wing and along x for an upright fin.
    """
    if thick not in ("x", "y"):
        raise ValueError("Blade thickness runs along x or y")
    n, out = np.eye(3)["xy".index(thick)], []
    for x, y, z, chord, t in stations:
        if min(chord, t) <= 0:
            raise ValueError("Blade stations need a positive chord and thickness")
        out.append([np.array([x, y, z + chord * f]) + n * t * s for f, s in SECTION])
    return rings(out)


def box(limits, taper=0.0):
    """Make a box from [x0, x1, y0, y1, z0, z1]. Taper insets the top, like a raised panel."""
    x0, x1, y0, y1, z0, z1 = limits
    if not (x0 < x1 and y0 < y1 and z0 < z1 and 0 <= 2 * taper < min(x1 - x0, z1 - z0)):
        raise ValueError("Box limits must increase, with a taper below half the width")
    t = taper
    front = [(x0, y0, z0), (x1, y0, z0), (x1 - t, y1, z0 + t), (x0 + t, y1, z0 + t)]
    back = [(x0, y0, z1), (x1, y0, z1), (x1 - t, y1, z1 - t), (x0 + t, y1, z1 - t)]
    return rings([front, back])


def ring(center, profile, sides=36):
    """Spin a closed [z, radius] outline around a line parallel to Z. Makes nozzles and trim."""
    a, (x, y) = np.linspace(0, 2 * np.pi, sides, endpoint=False), center
    if len(profile) < 3 or min(r for _, r in profile) <= 0:
        raise ValueError("A ring needs three or more [z, radius] points with positive radii")
    c, s = np.cos(a), np.sin(a)
    return rings([np.stack([x + r * c, y + r * s, np.full(sides, z)], 1) for z, r in profile], loop=True)


def join(meshes):
    """Merge meshes without welding them."""
    start = np.cumsum([0] + [len(v) for v, _ in meshes[:-1]])
    return np.vstack([v for v, _ in meshes]), np.vstack([f + n for (_, f), n in zip(meshes, start)])


def mirror(mesh):
    """Reflect across the center line and keep faces outward."""
    return mesh[0] * [-1, 1, 1], mesh[1][:, ::-1]


def crease(v, f, angle=34.0):
    """Split corners and average only the faces that meet below the angle.

    This keeps panel edges crisp and curved skin smooth on one mesh.
    """
    q = v[f]
    area = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    size = np.linalg.norm(area, axis=1)
    keep = size > 1e-12
    f, q, area, unit = f[keep], q[keep], area[keep], area[keep] / size[keep, None]
    spot = np.unique(np.round(v, 6), axis=0, return_inverse=True)[1].ravel()[f].ravel()
    face = np.repeat(np.arange(len(f)), 3)
    order = np.argsort(spot, kind="stable")
    cuts = np.flatnonzero(np.diff(spot[order])) + 1
    limit, normals = np.cos(np.radians(angle)), np.empty((len(spot), 3))
    for group in np.split(order, cuts):
        near = face[group]
        normals[group] = (unit[near] @ unit[near].T > limit - 1e-9) @ area[near]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return q.reshape(-1, 3), normals, np.arange(len(spot)).reshape(-1, 3)


def add_part(doc, data, name, mesh, color, metallic=0.0, roughness=0.4, glow=0.0, angle=34.0):
    """Add a creased mesh outside the scene root, ready to become a child. Return its node.

    Glow above zero makes the color emissive, in multiples of white. Values above about 2
    bloom in viewers that support KHR_materials_emissive_strength.
    """
    v, n, f = crease(*mesh, angle)
    rgb = linear(color)
    base = [0, 0, 0] if glow else rgb
    node = add_mesh(doc, data, name, v, n, v[:, [0, 2]] * 0.1, f, base, metallic, roughness)
    doc["scenes"][doc.get("scene", 0)]["nodes"].remove(node)
    if glow:
        emit(doc, doc["materials"][-1], rgb, glow)
    return node


def emit(doc, material, rgb, strength):
    """Set a glowing material, and name the extension that allows values above one."""
    name = "KHR_materials_emissive_strength"
    material["emissiveFactor"] = [float(x) for x in rgb]
    material.setdefault("extensions", {})[name] = dict(emissiveStrength=float(strength))
    if name not in doc.setdefault("extensionsUsed", []):
        doc["extensionsUsed"].append(name)


def add_image(doc, data, image, quality=90, repeat=False):
    """Embed a picture as JPEG and return a texture reference."""
    f = io.BytesIO()
    image.save(f, "JPEG", quality=quality)
    raw = f.getvalue()
    data.extend(bytes(-len(data) % 4))
    views, images = doc.setdefault("bufferViews", []), doc.setdefault("images", [])
    views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw)))
    data.extend(raw)
    images.append(dict(bufferView=len(views) - 1, mimeType="image/jpeg"))
    wrap, samplers = SAMPLERS[int(repeat)], doc.setdefault("samplers", [])
    if wrap not in samplers:
        samplers.append(wrap)
    textures = doc.setdefault("textures", [])
    textures.append(dict(sampler=samplers.index(wrap), source=len(images) - 1))
    return dict(index=len(textures) - 1)
