"""Prepare an HDR environment for Export Viewer.

Writes OUTPUT-spheres.glb (gloss black, chrome and 50% grey balls) and OUTPUT-shot.json with starting
settings: an environment yaw that puts the image center behind the product, a level camera and an exposure.
The report OUTPUT-handoff.json records the brightest light and how directional the lighting is.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from files import new_file
from hdri_core import cv2, lum, rays
from radiance import read_hdr

# Measured in Export Viewer v1.0.1: at azimuth 0 this yaw puts the image center behind the product.
CENTER_YAW = 90.0


def ball(radius, center, rings=48, sides=96):
    v, u = np.meshgrid(np.linspace(0, np.pi, rings + 1), np.linspace(0, 2 * np.pi, sides + 1), indexing="ij")
    n = np.stack([np.sin(v) * np.cos(u), np.cos(v), np.sin(v) * np.sin(u)], 2).reshape(-1, 3)
    i = (np.arange(rings)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    faces = np.vstack([np.stack([i, i + 1, i + sides + 1], 1), np.stack([i + 1, i + sides + 2, i + sides + 1], 1)])
    p = n * radius + center
    area = np.linalg.norm(np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]), axis=1)
    return p.astype(np.float32), n.astype(np.float32), faces[area > 1e-12].astype(np.uint32)


def write_spheres(path, size=0.1):
    """Three balls along Z, so they stand side by side in the viewer's front view."""
    looks = (("Gloss black", [0.02, 0.02, 0.022], 0, 0.12), ("Chrome", [0.95, 0.95, 0.95], 1, 0.02), ("Grey 50", [0.5] * 3, 0, 1))
    data, views, access, meshes, nodes, mats = b"", [], [], [], [], []

    def put(a, kind, target, **extra):
        nonlocal data
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": a.nbytes, "target": target})
        access.append({"bufferView": len(views) - 1, "componentType": 5125 if a.dtype == np.uint32 else 5126,
                       "count": a.size if kind == "SCALAR" else len(a), "type": kind, **extra})
        data += a.tobytes()
        return len(access) - 1

    for k, (name, color, metal, rough) in enumerate(looks):
        p, n, f = ball(size / 2, [0, size / 2, (k - 1) * size * 1.12])
        prim = {"attributes": {"POSITION": put(p, "VEC3", 34962, min=p.min(0).tolist(), max=p.max(0).tolist()),
                               "NORMAL": put(n, "VEC3", 34962)}, "indices": put(f.ravel(), "SCALAR", 34963), "material": k}
        meshes.append({"name": name, "primitives": [prim]})
        nodes.append({"name": name, "mesh": k})
        mats.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*color, 1], "metallicFactor": metal, "roughnessFactor": rough}})
    doc = {"asset": {"version": "2.0", "generator": "ArtIfexia3D"}, "scene": 0, "scenes": [{"nodes": [0, 1, 2]}], "nodes": nodes,
           "meshes": meshes, "materials": mats, "accessors": access, "bufferViews": views, "buffers": [{"byteLength": len(data)}]}
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with new_file(path) as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(data), b"BIN\0") + data)


def analyze(pano):
    """Strongest direction of incoming light, its dominance, and light arriving at the front of a product."""
    if pano.shape[1] != 2 * pano.shape[0]:
        raise ValueError("Expected a full 2:1 equirectangular Radiance HDR")
    small = cv2.resize(pano, (1024, 512), interpolation=cv2.INTER_AREA)
    az, el = rays(1024)
    d = np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], 2)
    w = np.cos(el) * (2 * np.pi / 1024) * (np.pi / 512) * lum(small)
    total = float(w.sum(dtype=np.float64))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The HDR must contain finite, nonzero lighting")
    flux = (d * w[..., None]).sum((0, 1), dtype=np.float64)
    strength = float(np.linalg.norm(flux))
    k = flux / max(strength, 1e-9)
    hot = np.argmax(cv2.GaussianBlur(lum(small), (0, 0), 4, borderType=cv2.BORDER_REPLICATE))
    y, x = np.unravel_index(hot, el.shape)
    front = np.array([0, 0.35, -0.94])  # surface facing the camera, tilted slightly up
    lit = float((w * np.maximum(d @ front, 0)).sum() / np.pi)
    deg = lambda v: round(float(np.degrees(v)), 1)
    return {"average_light_from": {"azimuth": deg(np.arctan2(k[0], k[2])), "elevation": deg(np.arcsin(k[1]))},
            "directionality": round(strength / total, 3),
            "brightest_area": {"azimuth": deg(az[y, x]), "elevation": deg(el[y, x])},
            "white_surface_facing_camera": round(lit, 4)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hdr", type=Path)
    p.add_argument("output", type=Path, help="output name without an extension")
    p.add_argument("--target", type=float, default=0.18, help="linear tone of a 50%% grey surface facing the camera")
    a = p.parse_args()
    out = [a.output.with_name(a.output.name + t) for t in ("-spheres.glb", "-shot.json", "-handoff.json")]
    if any(q.exists() for q in out):
        raise SystemExit("Output exists. Choose a fresh name.")
    if not np.isfinite(a.target) or a.target <= 0:
        p.error("--target must be finite and positive")
    try:
        light = analyze(read_hdr(a.hdr))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    gain = round(float(np.clip(a.target / max(0.5 * light["white_surface_facing_camera"], 1e-6), 0.25, 8)), 2)
    shot = {"azimuth": 0, "elevation": 4, "fov": 50, "fill": 0.5, "hdriRotation": CENTER_YAW, "showHDR": True, "reflectHDR": True,
            "environment": 1, "key": 0, "exposure": gain}
    if light["directionality"] >= 0.2:
        # The ground shadow follows the key light, not the HDR. Aim a nearly dark sun along the real light.
        az, el = (np.radians(light["average_light_from"][k]) for k in ("azimuth", "elevation"))
        el = max(el, np.radians(20))
        shot["sun"] = {"direction": [round(float(v), 3) for v in (np.cos(el) * np.sin(az), np.sin(el), -np.cos(el) * np.cos(az))],
                       "intensity": 0.01}
        shot["shadow"] = round(0.5 * light["directionality"], 2)
    else:
        shot["shadow"] = 0  # even light casts no clear shadow, contact occlusion stays
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_spheres(out[0])
    for q, v in ((out[1], shot), (out[2], {"hdr": a.hdr.name, "light": light, "notes": {
            "azimuth": "0 is the image center, + is right. Above 90 or below -90 is behind the camera.",
            "directionality": "0 is even from all sides, 1 is a single direction. Below about 0.2 matte objects look flat, so add a light.",
            "orbit": "To orbit by N degrees and keep the same background, add N to azimuth and to hdriRotation, and turn sun.direction by N around Y."}})):
        with new_file(q) as f:
            f.write(json.dumps(v, indent=2).encode())
    print(json.dumps({"light": light, "shot": shot, "files": [str(q) for q in out]}, indent=2))


if __name__ == "__main__":
    main()
