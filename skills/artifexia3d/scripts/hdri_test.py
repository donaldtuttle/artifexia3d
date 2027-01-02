"""Look at an HDR environment: six flat views, a pushed-exposure check and an optional sphere render."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from files import new_file
from hdri_core import cv2, to_srgb
from radiance import read_hdr

VIEWS = ((0, 8, 95), (-90, 8, 95), (90, 8, 95), (180, 8, 95), (0, 89, 100), (0, -89, 100))


def view(pano, yaw, pitch, fov, w=800, h=560):
    ph, pw = pano.shape[:2]
    f = w / 2 / np.tan(np.radians(fov / 2))
    a, b = np.meshgrid((np.arange(w) + 0.5 - w / 2) / f, -(np.arange(h) + 0.5 - h / 2) / f)
    p, q = np.radians(pitch), np.radians(yaw)
    y, z = b * np.cos(p) + np.sin(p), np.cos(p) - b * np.sin(p)
    x, z = a * np.cos(q) + z * np.sin(q), z * np.cos(q) - a * np.sin(q)
    az, el = np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))
    return cv2.remap(pano, ((az / 2 / np.pi + 0.5) * pw - 0.5).astype(np.float32), ((0.5 - el / np.pi) * ph - 0.5).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def spheres(pano, samples):
    """Gloss black, chrome and 50% grey on a grey disk, seen with the image center behind them."""
    import mitsuba as mi

    mi.set_variant("llvm_ad_rgb" if "llvm_ad_rgb" in mi.variants() else "scalar_rgb")
    t = mi.ScalarTransform4f
    rgb = lambda v: {"type": "rgb", "value": v}
    ball = lambda x, b: {"type": "sphere", "center": [x, 1, 0], "radius": 0.95, "b": b}
    env = np.ascontiguousarray(cv2.resize(pano, (2048, 1024), interpolation=cv2.INTER_AREA))
    scene = mi.load_dict({
        "type": "scene", "i": {"type": "path", "max_depth": 6},
        "e": {"type": "envmap", "bitmap": mi.Bitmap(env)},
        "a": ball(-2.1, {"type": "diffuse", "reflectance": rgb(0.5)}),
        "c": ball(0, {"type": "conductor", "material": "none"}),
        "d": ball(2.1, {"type": "roughplastic", "alpha": 0.12, "diffuse_reflectance": rgb([0.02, 0.02, 0.022])}),
        "g": {"type": "disk", "to_world": t().rotate([1, 0, 0], -90).scale(4.6),
              "b": {"type": "roughplastic", "alpha": 0.3, "diffuse_reflectance": rgb(0.18)}},
        "s": {"type": "perspective", "fov": 48, "to_world": t().look_at([0, 1.7, -8.6], [0, 1.15, 0], [0, 1, 0]),
              "film": {"type": "hdrfilm", "width": 1400, "height": 700, "rfilter": {"type": "gaussian"}},
              "sampler": {"type": "independent", "sample_count": samples}}})
    return np.array(mi.render(scene))[..., :3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hdr", type=Path)
    p.add_argument("output", type=Path, help="output name without an extension")
    p.add_argument("--spheres", action="store_true", help="render test spheres, needs mitsuba")
    p.add_argument("--samples", type=int, default=256)
    a = p.parse_args()
    pano = read_hdr(a.hdr)

    def put(tag, rgb):
        path = a.output.with_name(a.output.name + tag)
        with new_file(path) as f:
            Image.fromarray((to_srgb(rgb) * 255 + 0.5).astype(np.uint8)).save(f, "PNG")
        print(path)

    v = [view(pano, *q) for q in VIEWS]
    put("-views.png", np.vstack([np.hstack(v[i:i + 2]) for i in (0, 2, 4)]))
    put("-pushed.png", cv2.resize(pano, (2000, 1000), interpolation=cv2.INTER_AREA) * 8)
    if a.spheres:
        s = spheres(pano, a.samples)
        put("-spheres.png", s)
        print("disk tone in front of the spheres, linear:", np.round(s[640:680, 600:800].mean((0, 1)), 3).tolist())


if __name__ == "__main__":
    main()
