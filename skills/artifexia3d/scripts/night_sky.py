"""Paint an HDR night sky with a moon, stars, thin clouds and a glow over the horizon. Made for
lit cities, which look like daytime under a bright environment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from radiance import write_hdr
from shapes import linear
from space_sky import aim


def paint(a):
    """Return the panorama as linear RGB."""
    w, h, rng = a.width, a.width // 2, np.random.default_rng(a.seed)
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    lon = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi
    up, az = np.meshgrid(lat, lon, indexing="ij")
    rays = np.stack([np.cos(up) * np.cos(az), np.sin(up), np.cos(up) * np.sin(az)], -1)
    high, k = np.clip(up, 0, None), w / 2048

    def fade(speed):
        return np.exp(-high * speed)[..., None]

    def soft(x, *size):
        return nd.gaussian_filter(x, [q * k for q in size], mode=("nearest", "wrap"))

    zenith, glow = linear(a.zenith) * 2.4, linear(a.glow) * a.smog
    sky = zenith + fade(7.5) * glow + fade(2.2) * zenith
    cloud = sum(soft(rng.normal(size=(h, w)), 0.55 * q, 1.8 * q) * q for q in (8, 18, 42, 90))
    cloud = np.clip((cloud - cloud.mean()) / cloud.std() * 0.5 + 0.15, 0, 1)[..., None] * min(1, a.clouds)
    off = np.degrees(np.arccos(np.clip(rays @ aim(a.moon_azimuth, a.moon_elevation), -1, 1)))
    halo = (0.07 * np.exp(-off / 3.5) + 0.016 * np.exp(-off / 20))[..., None] * [0.75, 0.85, 1.0] * (a.moon / 1.6)
    # Draw stars with the density of the sphere, so they do not crowd near the poles.
    stars = (rng.random((h, w)) < 0.0011 / k**2 * np.cos(up) * a.stars) * rng.gamma(1.1, 0.15, (h, w)) * (off > 4)
    sky = sky * (1 - 0.35 * cloud) + cloud * (glow * 0.3 * fade(2) + halo * 0.6) + halo
    sky += (stars * (1 - cloud[..., 0]) * np.clip(high * 4, 0, 1))[..., None]
    if a.moon > 0 and a.moon_radius > 0:
        face = (1 - 0.28 * np.clip(soft(rng.normal(size=(h, w)), 5, 5) * 9 * k, 0, 1)) ** 2
        disc = np.clip((a.moon_radius - off) / 0.2 + 0.5, 0, 1)[..., None]
        sky = sky * (1 - disc) + disc * (a.moon * face)[..., None] * [1, 0.95, 0.84]
    below = np.clip(-up * 6, 0, 1)[..., None]
    return (sky * (1 - below) + 0.28 * glow * below).astype(np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New .hdr panorama")
    p.add_argument("--width", type=int, default=2048, help="Pixels across, 512 to 8192. Height is half")
    p.add_argument("--seed", type=int, default=1887)
    p.add_argument("--zenith", default="#0A111D", help="Sky color overhead")
    p.add_argument("--glow", default="#4C3320", help="Color of the city glow over the horizon")
    p.add_argument("--smog", type=float, default=1.0, help="Strength of that glow, 0 to 10")
    p.add_argument("--moon", type=float, default=1.6, help="Brightness of the moon, 0 to 1000. 0 leaves it out")
    p.add_argument("--moon-radius", type=float, default=1.9, help="Degrees, 0 to 20. The real moon has 0.26")
    p.add_argument("--moon-azimuth", type=float, default=-118.7, help="Degrees from +X toward +Z")
    p.add_argument("--moon-elevation", type=float, default=12.4)
    p.add_argument("--stars", type=float, default=1.0, help="Number of stars, 0 to 10. 1 is normal")
    p.add_argument("--clouds", type=float, default=1.0, help="Cloud cover, 0 to 1")
    a = p.parse_args(argv)
    if a.output.suffix.lower() != ".hdr" or a.output.exists() or a.output.is_symlink():
        p.error("Choose a fresh .hdr path")
    try:
        if not (512 <= a.width <= 8192 and a.width % 2 == 0 and a.seed >= 0 and 0 <= a.smog <= 10 and 0 <= a.moon <= 1000
                and 0 <= a.moon_radius <= 20 and -90 <= a.moon_elevation <= 90 and abs(a.moon_azimuth) <= 360
                and 0 <= a.stars <= 10 and 0 <= a.clouds <= 1):
            raise ValueError("A sky setting is outside its range")
        sky = paint(a)
        write_hdr(a.output, sky)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(dict(output=str(a.output), size=[a.width, a.width // 2], peak=round(float(sky.max()), 2))))


if __name__ == "__main__":
    main()
