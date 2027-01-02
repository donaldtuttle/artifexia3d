"""Close a wide panorama slice (more than 180 degrees) into a full 360 by 180 HDR environment.

The measured slice keeps its own pixels. The gap behind the camera reflects both crop edges, zenith
and nadir are filled in polar space, and clipped lights regain intensity. Settings come from a JSON file.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hdri_core import (PolarFill, add_stars, concrete, joint, load_display, lum, noise_tile, rays, recover_emitters,
                       render_rows, sample, save, smooth, upscale)

FACTOR = 3


class Slice:
    def __init__(self, source, c):
        display = load_display(source)
        self.h, self.w = display.shape[:2]
        self.p, self.cx, self.hz = (float(c[k]) for k in ("px_per_deg", "cx", "horizon"))
        self.lo, self.hi = -self.cx / self.p, (self.w - self.cx) / self.p  # azimuth limits in degrees
        if not 180 < self.hi - self.lo < 360:
            raise SystemExit("The slice must cover between 180 and 360 degrees. Check px_per_deg.")
        lin = recover_emitters(display, c.get("emitters", []))
        for e in c.get("neutralize", []):  # remove colored fringes in a box
            x0, y0, x1, y1 = e["box"]
            part = lin[y0:y1, x0:x1]
            tint = np.array(e.get("tint", [1, 1, 1]), np.float32)
            part[:] = part * (1 - e["amount"]) + lum(part)[..., None] * tint / lum(tint) * e["amount"]
        for e in c.get("bridge_rows", []):  # replace a dark fringe by a blend of the rows around it
            x0, y0, x1, y1 = e["box"]
            ramp = e.get("ramp", 80)
            xs = np.arange(x0, x1)
            k = smooth(ramp, 0, np.minimum(xs, self.w - 1 - xs)) if e.get("edge_only", True) else np.ones(len(xs))
            t = ((np.arange(y0, y1) - y0 + 0.5) / (y1 - y0))[:, None, None]
            fill = lin[y0 - 1, x0:x1] * (1 - t) + lin[y1, x0:x1] * t
            lin[y0:y1, x0:x1] = lin[y0:y1, x0:x1] * (1 - k[None, :, None]) + fill * k[None, :, None]
        self.img = upscale(lin.astype(np.float32), FACTOR, c.get("sharpen", 0.2))
        r = c["rear"]
        self.left, self.right = float(r["left_to"]), float(r["right_to"])
        self.meet = np.radians(r.get("blend_deg", 5))

    def rows(self, el):
        return self.hz - np.degrees(el) * self.p

    def color(self, az, el):
        """Source inside its limits, reflected crop edges behind the camera."""
        deg, y = np.degrees(az), self.rows(el)
        inside = (deg >= self.lo) & (deg <= self.hi)
        middle = (self.lo + self.hi) / 2 + 180  # the azimuth opposite the slice
        behind = np.where(deg > self.hi, deg, deg + 360)
        k = np.clip((behind - self.hi) / (middle - self.hi), 0, 1)
        rx = (self.w - 1) + (self.right - self.w + 1) * k
        q = np.clip((self.lo + 360 - behind) / (self.lo + 360 - middle), 0, 1)
        lx = self.left * q
        src = sample(self.img, self.cx + deg * self.p, y, FACTOR)
        if inside.all():
            return src
        off = np.radians(behind - middle)
        t = smooth(-self.meet, self.meet, off)[..., None]
        rear = sample(self.img, rx, y, FACTOR) * (1 - t) + sample(self.img, lx, y, FACTOR) * t
        return np.where(inside[..., None], src, rear)


def build(source, c, width, supersample):
    rng = np.random.default_rng(c.get("seed", 1))
    tiles = noise_tile(rng, 1024, 2, 50), noise_tile(rng, 2048, 2, 1000), noise_tile(rng, 2048, 24, 1000, 0.8)
    s = Slice(source, c)
    sky, floor = c.get("sky", {}), c.get("floor", {})
    top0, top1 = sky.get("fade_rows", [4, 70])  # source rows over which the zenith fill takes over
    bot0, bot1 = floor.get("fade_rows", [s.h - 12, s.h - 90])
    az, el = rays(2048)
    low, y = s.color(az, el), s.rows(el)
    zenith = PolarFill(low, (y > top0 + 4) & (y < top1 + 120) & (el > 0), 1)
    nadir = PolarFill(low, (y < bot0 - 4) & (y > bot1 - 60) & (el < 0), -1)
    under = np.array(floor.get("tone", [0.03, 0.03, 0.03]), np.float32)
    xs, zs, width_j = floor.get("joints_x", []), floor.get("joints_z", []), floor.get("joint_width", 0.006)

    def shade(az, el, full):
        y = s.rows(el)
        out = s.color(az, el)
        if el.max() > 0 and y.min() < top1:
            k = smooth(top0, top1, y)[..., None]
            out = out * k + zenith(az, el) * (1 - k)
        if el.min() < 0 and y.max() > bot1:
            d = 1 / np.maximum(np.tan(np.maximum(-el, 0.05)), 1e-6)
            x, z = d * np.sin(az), d * np.cos(az)  # floor position in eye heights
            foot = (d * d + 1) * 2 * np.pi / full
            t = concrete(tiles, x, z, foot)
            for q, lines in ((x, xs), (z, zs)):
                for v in lines:
                    t = t * joint(np.abs(q - v), width_j, foot)
            deep = smooth(50, 80, -np.degrees(el))[..., None]
            base = nadir(az, el) * (1 - deep) + under * deep
            k = smooth(bot0, bot1, y)[..., None]
            out = out * k + base * np.maximum(t, 0.05)[..., None] * (1 - k)
        return out

    pano = render_rows(shade, width, supersample)
    if sky.get("stars"):
        edge = np.radians((s.hz - top1) / s.p)
        add_stars(pano, rng, sky["stars"], np.degrees(edge), peak=sky.get("star_peak", 0.5))
    return pano * float(c.get("exposure", 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path, help="output name without an extension")
    p.add_argument("--width", type=int, default=4096, choices=(2048, 4096, 6144, 8192))
    p.add_argument("--supersample", type=int, default=2, choices=(1, 2, 3))
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    print(json.dumps(save(build(a.source, c, a.width, a.supersample), a.output), indent=2))


if __name__ == "__main__":
    main()
