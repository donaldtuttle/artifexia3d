"""Paint an HDR sky panorama with a sun, stars, thin clouds and a ringed planet."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from flight_audio import track
from radiance import write_hdr
from shapes import linear


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def aim(azimuth, elevation):
    """Direction for an azimuth measured from +X toward +Z, as in a glTF viewer."""
    a, e = np.radians([azimuth, elevation])
    return np.array([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])


def planet(sky, rays, sun, center, radius, tilt, colors, ring, noise):
    """Draw a banded ball lit by the sun. The ring passes in front below and behind above."""
    x = np.cross(center, [0, 1, 0])
    x /= np.linalg.norm(x)
    y, front = np.cross(x, center), rays @ center
    scale = np.maximum(front, 0.2) * np.tan(np.radians(radius))
    px = np.where(front > 0.2, rays @ x / scale, 9)
    py = np.where(front > 0.2, rays @ y / scale, 9)
    r2 = px**2 + py**2
    depth = np.sqrt(np.clip(1 - r2, 0, 1))
    normal = px[..., None] * x + py[..., None] * y - depth[..., None] * center
    lit = np.clip(normal @ sun * 1.15 + 0.12, 0, 1) ** 0.9
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    along, across = px * c - py * s, px * s + py * c
    band = 0.5 + 0.5 * np.sin(across * 17 + 1.3 * np.sin(across * 7 + 1) + 0.18 * noise(along * 20, across * 3, 3))
    base = colors[0] * (1 - band[..., None]) + colors[1] * band[..., None]
    haze = 0.42 * (1 - smooth(0, 0.45, np.clip(rays[..., 1], 0, 1))) + 0.05
    disc = 1 - smooth(0.985, 1.0, np.sqrt(r2))
    body = base * lit[..., None] * 1.15 + sky * haze[..., None] + 0.02
    sky = sky * (1 - disc[..., None]) + disc[..., None] * body
    if ring:
        rr = np.hypot(along, across / ring)
        grooves = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(rr * 34) * np.sin(rr * 11 + 1))
        gap = 1 - 0.85 * np.exp(-(((rr - 1.93) / 0.03) ** 2))
        alpha = grooves * gap * smooth(1.35, 1.45, rr) * (1 - smooth(2.15, 2.3, rr)) * 0.75
        alpha = np.where((front <= 0.2) | ((r2 < 1) & (across > 0)), 0, alpha)[..., None]
        sky = sky * (1 - 0.55 * alpha) + alpha * np.array([0.95, 0.76, 0.63])
    return sky


def paint(a):
    """Return the panorama as linear RGB, with the sun direction."""
    w, h, rng = a.width, a.width // 2, np.random.default_rng(a.seed)
    lon, lat = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    rays = np.stack([np.cos(la) * np.cos(lo), np.sin(la), np.cos(la) * np.sin(lo)], -1)
    maps = [nd.gaussian_filter(rng.normal(size=(512, 512)), 1.6, mode="wrap") for _ in range(4)]
    maps = [m / m.std() for m in maps]

    def noise(x, z, k):
        return nd.map_coordinates(maps[k], [(z * 4) % 512, (x * 4) % 512], order=3, mode="grid-wrap")

    heading = a.planet_azimuth
    sun = aim(heading + a.sun_from_planet, a.sun_elevation)
    facing, up = rays @ sun, np.clip(rays[..., 1], 0, 1)
    warm = np.clip(facing, 0, 1)
    low, middle, high = (linear(c) for c in (a.horizon, a.middle, a.zenith))
    t, u = smooth(0, 0.30, up)[..., None], smooth(0.16, 0.85, up)[..., None]
    sky = (low * (1 - t) + middle * t) * (1 - u) + high * u
    glow = (0.55 * warm**6 + 1.6 * warm**60) * (1 - 0.5 * up)
    sky = sky + np.array([1.0, 0.52, 0.22]) * glow[..., None]

    if a.stars:
        star, z = np.zeros((h, w)), np.arcsin(rng.uniform(0.08, 1, a.stars))
        at = ((0.5 - z / np.pi) * h).astype(int), rng.integers(0, w, a.stars)
        np.maximum.at(star, at, rng.pareto(2.2, a.stars) * 0.35 + 0.15)
        star = np.minimum(nd.gaussian_filter(star, 0.75, mode="wrap") * 5, 3)
        star *= smooth(0.25, 0.8, up) * (1 - warm**2)
        sky += star[..., None] * np.array([0.85, 0.92, 1.1])
    if a.clouds:
        # Sampling a flat layer overhead makes the clouds stretch toward the horizon.
        k = 1 / np.maximum(up, 0.045)
        x, z = rays[..., 0] * k, rays[..., 2] * k
        c = noise(x * 0.83, z * 2.7, 0) + 0.55 * noise(x * 1.8, z * 5.5, 1) + 0.3 * noise(x * 4.2, z * 11.7, 2)
        c = smooth(0.35, 2.1, c) * smooth(0.06, 0.2, up) * (1 - smooth(0.5, 0.95, up))
        c = np.clip(c * a.clouds, 0, 1)[..., None] * 0.6
        light = np.array([0.98, 0.60, 0.50]) + np.array([1.6, 0.9, 0.45]) * (warm**5)[..., None]
        sky = sky * (1 - c) + c * light
    if a.planet_radius:
        colors = [linear(x) for x in (a.planet_color, a.band_color)]
        sky = planet(sky, rays, sun, aim(heading, a.planet_elevation), a.planet_radius, -24, colors,
                     a.ring, noise)
        if a.moon:
            moon = [linear(x) for x in ("#CFDCE6", "#B3BFCE")]
            sky = planet(sky, rays, sun, aim(heading - 32, a.planet_elevation + 8),
                         a.planet_radius / 6, 0, moon, 0, noise)
    angle = np.degrees(np.arccos(np.clip(facing, -1, 1)))
    disc = a.sun * (1 - smooth(0.75, 1.0, angle)) + 2.2 * np.exp(-angle / 2.2)
    sky += np.array([1, 0.80, 0.55]) * disc[..., None]
    below = smooth(0.10, 0.45, -rays[..., 1])[..., None]
    return np.maximum(sky * (1 - below) + np.array([0.20, 0.135, 0.105]) * below, 0), sun


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New .hdr panorama")
    p.add_argument("--flight", type=Path, help="GLB from flight.py. Puts the planet ahead of its highest point")
    p.add_argument("--viewer", choices=["export", "gltf"], default="export",
                   help="Where --flight aims the sky. export is Export Viewer, gltf is a viewer that keeps the "
                        "file's own axes, such as three.js. No effect without --flight")
    p.add_argument("--width", type=int, default=3072, help="Pixels across, 256 to 8192. Height is half")
    p.add_argument("--seed", type=int, default=8)
    p.add_argument("--horizon", default="#EFBCA2", help="Sky color at the horizon")
    p.add_argument("--middle", default="#958BAE", help="Sky color partway up")
    p.add_argument("--zenith", default="#303C69", help="Sky color overhead")
    p.add_argument("--sun", type=float, default=70.0, help="Sun disc brightness")
    p.add_argument("--sun-from-planet", type=float, default=105.0, help="Degrees between sun and planet. Near 90 half-lights it")
    p.add_argument("--sun-elevation", type=float, default=27.0)
    p.add_argument("--stars", type=int, default=5200)
    p.add_argument("--clouds", type=float, default=1.0, help="Cloud cover, 0 to 2")
    p.add_argument("--planet-azimuth", type=float, default=0.0, help="Degrees from +X toward +Z. --flight replaces it")
    p.add_argument("--planet-elevation", type=float, default=13.0)
    p.add_argument("--planet-radius", type=float, default=11.5, help="Degrees. 0 removes planet and moon")
    p.add_argument("--planet-color", default="#F9CEB5")
    p.add_argument("--band-color", default="#BFA2AE")
    p.add_argument("--ring", type=float, default=0.24, help="Ring openness, 0 for none, 1 for a full circle")
    p.add_argument("--moon", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args(argv)
    if a.output.suffix.lower() != ".hdr" or a.output.exists() or a.output.is_symlink():
        p.error("Choose a fresh .hdr path")
    numbers = [v for v in vars(a).values() if isinstance(v, float)]
    if not (256 <= a.width <= 8192 and a.width % 2 == 0 and np.isfinite(numbers).all()
            and 0 <= a.planet_radius <= 40 and 0 <= a.ring <= 1 and 0 <= a.clouds <= 2
            and 0 <= a.stars <= 100000 and a.sun >= 0 and a.seed >= 0):
        p.error("A sky setting is outside its range")
    try:
        if a.flight:
            spots = track(a.flight)[1]
            i = int(spots[:, 1].argmax())
            way = spots[(i + 1) % len(spots)] - spots[i - 1]
            # Export Viewer turns imports a quarter turn, so file (x, z) becomes world (z, -x).
            # Other glTF viewers keep the file's axes.
            x, z = (way[2], -way[0]) if a.viewer == "export" else (way[0], way[2])
            a.planet_azimuth = float(np.degrees(np.arctan2(z, x))) + 13
        sky, sun = paint(a)
        write_hdr(a.output, sky.astype(np.float32))
    except (ValueError, LookupError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(dict(output=str(a.output), sun_direction=[round(float(x), 5) for x in sun],
                          planet_azimuth=round(a.planet_azimuth, 1))))


if __name__ == "__main__":
    main()
