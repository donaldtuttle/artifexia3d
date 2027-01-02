"""Recover the camera of a render before extending it into an HDR environment.

lines    vanishing point and horizon from two or more image lines that are parallel in the scene
drum     horizontal coverage of a panorama slice from the outline of a cylinder
floor    straighten the floor to a top view, to judge the camera and read joint positions
wall     straighten a side wall, to read seams, bands and columns
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from files import new_file
from hdri_core import load_display, sample


def vanishing_point(lines):
    """Least squares point closest to all lines, each x0,y0,x1,y1. Also the worst miss in pixels."""
    p = np.array(lines, float).reshape(-1, 4)
    if len(p) < 2:
        raise SystemExit("Give at least two lines")
    d = p[:, 2:] - p[:, :2]
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
    if np.linalg.svd(n, compute_uv=False)[-1] < 1e-3:
        raise SystemExit("These lines are parallel in the image, so they have no usable vanishing point")
    b = (n * p[:, :2]).sum(1)
    x, *_ = np.linalg.lstsq(n, b, rcond=None)
    return x, float(np.abs(n @ x - b).max())


def drum_scale(horizon, left, right, center_top, edge_top):
    """Pixels per degree at which the outline fits a real cylinder seen from outside.

    With s = sin(half width), tan(center elevation) / tan(edge elevation) = sqrt((1 + s) / (1 - s)).
    """
    half, up, side = (right - left) / 2, abs(horizon - center_top), abs(horizon - edge_top)
    p = np.linspace(max(half, up) / 89.5, max(half, up) / 5, 20000)
    s = np.sin(np.radians(half / p))
    miss = np.log(np.tan(np.radians(up / p)) / np.tan(np.radians(side / p))) - 0.5 * np.log((1 + s) / (1 - s))
    error = np.abs(np.expm1(miss))
    return float(p[error.argmin()]), float(error.min()), p[error < 0.03]


def write_png(path, rgb):
    with new_file(path) as f:
        Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(f, "PNG")


def project(a, x, y, z):
    """World direction to source pixel. z is forward."""
    if a.focal:
        f = z > 0.02
        return a.cx + a.focal * x / np.where(f, z, 1), a.horizon - a.focal * y / np.where(f, z, 1), f
    az = np.degrees(np.arctan2(x, z))
    return a.cx + az * a.px_per_deg, a.horizon - np.degrees(np.arctan2(y, np.hypot(x, z))) * a.px_per_deg, np.ones_like(x, bool)


def straighten(a, x, y, z, scale=1.0):
    img = load_display(a.image)
    h, w = img.shape[:2]
    px, py, front = project(a, x, y, z)
    ok = front & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    return np.where(ok[..., None], sample(img, px, py) * scale, np.array([0.25, 0, 0.35]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("lines")
    q.add_argument("line", nargs="+", help="x0,y0,x1,y1")
    q = sub.add_parser("drum")
    for n in ("horizon", "left", "right", "center-top", "edge-top", "image-width"):
        q.add_argument("--" + n, type=float, required=True)
    for name in ("floor", "wall"):
        q = sub.add_parser(name)
        q.add_argument("image", type=Path)
        q.add_argument("output", type=Path)
        q.add_argument("--cx", type=float, required=True)
        q.add_argument("--horizon", type=float, required=True)
        g = q.add_mutually_exclusive_group(required=True)
        g.add_argument("--focal", type=float, help="perspective source: focal length in pixels")
        g.add_argument("--px-per-deg", type=float, help="panorama slice")
        if name == "wall":
            q.add_argument("--vp", type=float, required=True, help="column of the wall's own vanishing point (perspective)")
            q.add_argument("--side", choices=("left", "right"), required=True)
    a = p.parse_args()
    if a.mode == "lines":
        (x, y), miss = vanishing_point([[float(v) for v in s.split(",")] for s in a.line])
        print(json.dumps({"vanishing_point": [round(x, 1), round(y, 1)], "worst_miss_px": round(miss, 2)}))
    elif a.mode == "drum":
        best, error, fits = drum_scale(a.horizon, a.left, a.right, a.center_top, a.edge_top)
        cover = lambda v: round(a.image_width / v, 1)
        print(json.dumps({"px_per_deg": round(best, 2), "coverage_deg": cover(best), "proportion_error": round(error, 4),
                          "within_3_percent": {"px_per_deg": [round(float(v), 2) for v in (fits.min(), fits.max())],
                                               "coverage_deg": [cover(fits.max()), cover(fits.min())]} if len(fits) else None}))
    elif a.mode == "floor":
        x, z = np.meshgrid(np.linspace(-6, 6, 1200), np.linspace(8, -3, 1100))
        write_png(a.output, straighten(a, x, -np.ones_like(x), z, 1.5))
        print("floor view: 100 px per eye height, x -6 to 6, z 8 to -3, camera at z 0")
    else:
        if not a.focal:
            raise SystemExit("wall needs --focal")
        sign, t = (-1 if a.side == "left" else 1), np.arctan((a.vp - a.cx) / a.focal)
        s, h = np.meshgrid(np.linspace(1.5, 8, 1500), np.linspace(3, -0.5, 808))
        write_png(a.output, straighten(a, s * np.sin(t) + sign * np.cos(t), h, s * np.cos(t) - sign * np.sin(t)))
        print(f"wall view: unit = distance to the wall plane, along 1.5 to 8, height 3 to -0.5, wall direction {np.degrees(t):.2f} deg")


if __name__ == "__main__":
    main()
