"""Shared tools for turning one 8-bit render into a closed, linear HDR environment."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from files import new_file, require_8_bit
from radiance import read_hdr, write_hdr

try:
    import cv2
except ImportError as exc:
    raise SystemExit("Install opencv-python-headless to use the HDRI tools") from exc

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lum(c):
    return c @ LUMA


def smooth(a, b, x):
    """Smoothstep. Works with a > b for a falling edge."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def to_linear(s):
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(c):
    c = np.maximum(c, 0)
    return np.clip(np.where(c < 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055), 0, 1)


def load_display(path):
    """Read an 8-bit render as sRGB floats and soften 8-bit banding in dark gradients."""
    with Image.open(path) as im:
        require_8_bit(im, path)
        s = np.asarray(im.convert("RGB"), np.float32) / 255
    soft = cv2.bilateralFilter(s, 9, 0.018, 4)
    return np.where((np.abs(soft - s).max(2) < 0.012)[..., None], soft, s)


def recover_emitters(display, emitters):
    """Linearize, then lift clipped lights.

    Each emitter has gain, a box [x0, y0, x1, y1] or a polygon [[x, y], ...], and optional threshold
    [low, high] and tint. Where regions overlap, the strongest lift wins. Gains never multiply.
    Gain is an art-directed estimate. Clipped pixels hold no measurement of the real intensity.
    """
    lin = to_linear(display)
    h, w = lin.shape[:2]
    lift, glow = np.zeros((h, w), np.float32), lin.copy()
    peak = cv2.GaussianBlur(display.max(2), (0, 0), 0.7)
    for e in emitters:
        if "polygon" in e:
            outline = e["polygon"]
        else:
            x0, y0, x1, y1 = e["box"]
            outline = [[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]]
        inside = np.zeros((h, w), np.float32)
        cv2.fillPoly(inside, [np.round(outline).astype(np.int32)], 1.0)
        low, high = e.get("threshold", [0.80, 0.99])
        k = smooth(low, high, peak) ** 1.6 * cv2.GaussianBlur(inside, (0, 0), 1.5)
        tint = np.array(e.get("tint", [1, 1, 1]), np.float32)
        tint /= lum(tint)
        core = lum(lin)[..., None] * tint
        mine = lin * (1 - k[..., None]) + core * (k * (1 + e["gain"]))[..., None]
        win = k * e["gain"] > lift
        glow[win], lift = mine[win], np.maximum(lift, k * e["gain"])
    return glow.astype(np.float32)


def upscale(lin, factor=3, sharpen=0.22):
    """Enlarge in log space, so bright lights do not ring."""
    q = np.log(lin + 2e-3)
    h, w = q.shape[:2]
    q = cv2.resize(q, (w * factor, h * factor), interpolation=cv2.INTER_CUBIC)
    q += sharpen * (q - cv2.GaussianBlur(q, (0, 0), factor * 0.8))
    return np.maximum(np.exp(q) - 2e-3, 0).astype(np.float32)


def sample(img, x, y, factor=1):
    """Bilinear lookup in original pixel coordinates."""
    return cv2.remap(img, ((x + 0.5) * factor - 0.5).astype(np.float32), ((y + 0.5) * factor - 0.5).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def noise_tile(rng, n, low, high, power=1.0):
    """Tileable band-limited noise with unit deviation."""
    f = np.fft.rfft2(rng.standard_normal((n, n)))
    k = np.hypot(np.fft.rfftfreq(n)[None] * n, np.fft.fftfreq(n)[:, None] * n)
    f *= np.where((k >= low) & (k <= high), 1 / np.maximum(k, 1) ** power, 0)
    t = np.fft.irfft2(f, s=(n, n))
    return (t / t.std()).astype(np.float32)


def noise(tile, x, y, sx, sy, ox=0.0, oy=0.0):
    n = tile.shape[0]
    return cv2.remap(tile, ((x * sx + ox) % 1 * n).astype(np.float32), ((y * sy + oy) % 1 * n).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def rays(width, r0=0, r1=None):
    """Azimuth and elevation in radians for rows r0 to r1. Azimuth 0 is the image center, + is right."""
    h = width // 2
    r1 = h if r1 is None else r1
    az = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    el = (0.5 - (np.arange(r0, r1) + 0.5) / h) * np.pi
    return np.meshgrid(az.astype(np.float32), el.astype(np.float32))


class PolarFill:
    """Fill a pole from the known ring around it, without a pinch.

    Works in azimuthal equidistant space with normalized convolution over widening blurs.
    """

    def __init__(self, color, known, sign, n=768, limit=0.6):
        h, w = known.shape
        self.n, self.sign = n, sign
        g = (np.arange(n) + 0.5) / n * 2 - 1
        gx, gz = np.meshgrid(g, g)
        el, az = sign * (1 - np.hypot(gx, gz)) * np.pi / 2, np.arctan2(gx, gz)
        mx = ((az / 2 / np.pi + 0.5) * w - 0.5).astype(np.float32)
        my = ((0.5 - el / np.pi) * h - 0.5).astype(np.float32)
        k = (cv2.remap(known.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) > 0.99)
        k = (k & (np.hypot(gx, gz) < 0.97)).astype(np.float32)
        p = np.minimum(cv2.remap(color, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), limit) * k[..., None]
        num, den = 0, 0
        for sigma, weight in ((6, 1), (16, 0.05), (42, 2e-3), (100, 1e-4), (240, 1e-6)):
            num = num + weight * cv2.GaussianBlur(p, (0, 0), sigma)
            den = den + weight * cv2.GaussianBlur(k, (0, 0), sigma)
        self.map = (num / np.maximum(den, 1e-12)[..., None]).astype(np.float32)

    def __call__(self, az, el):
        r = 1 - self.sign * el / (np.pi / 2)
        x = ((r * np.sin(az) + 1) / 2 * self.n - 0.5).astype(np.float32)
        y = ((r * np.cos(az) + 1) / 2 * self.n - 0.5).astype(np.float32)
        return np.maximum(cv2.remap(self.map, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0)


def concrete(tiles, x, z, footprint):
    """Detail multiplier for a worn concrete floor. Octaves fade as they fall below a pixel."""
    broad, full, fine = tiles
    fade = lambda f: 1 / (1 + (footprint * f) ** 2)
    t = 1 + 0.09 * noise(broad, x, z, 0.12, 0.12) + 0.08 * noise(full, x, z, 0.33, 0.33, 0.3, 0.1) * fade(6)
    t += 0.07 * noise(fine, x, z, 0.9, 0.9, 0.7, 0.2) * fade(90) + 0.05 * noise(fine, x, z, 3.1, 3.1, 0.2, 0.6) * fade(300)
    worn = noise(full, x, z, 0.5, 0.5, 0.6, 0.4) + 0.5 * noise(fine, x, z, 0.7, 0.7, 0.1, 0.3)
    return t * (1 - 0.3 * smooth(0.9, 2.4, worn) * fade(20))


def joint(distance, width, footprint, depth=0.8):
    """Dark joint that keeps its energy when thinner than a pixel."""
    w = np.maximum(width, footprint * 0.7)
    return 1 - depth * np.minimum(width / w, 1) * np.exp(-((distance / w) ** 2))


def add_stars(pano, rng, count, min_elevation, allowed=None, peak=1.2):
    """Round stars of constant angular size. Skips bright sky and, with allowed(az, el), other areas."""
    h, w = pano.shape[:2]
    v = rng.standard_normal((count, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    size = max(w / 8192 * 1.15, 0.6)
    for x, y, z in v[v[:, 1] > np.sin(np.radians(min_elevation))]:
        power, tone = min(0.02 * rng.pareto(1.5) + 0.02, peak), rng.uniform(-0.12, 0.12)
        az, el = np.arctan2(x, z), np.arcsin(y)
        if allowed is not None and not allowed(az, el):
            continue
        px, py = (az / 2 / np.pi + 0.5) * w - 0.5, (0.5 - el / np.pi) * h - 0.5
        wide = size / max(np.cos(el), 0.02)
        xs = np.arange(int(px - 3 * wide), int(px + 3 * wide) + 2)
        ys = np.arange(max(int(py - 3 * size), 0), min(int(py + 3 * size) + 2, h))
        if not len(ys) or pano[min(max(round(py), 0), h - 1), round(px) % w].max() > 0.08:
            continue
        g = np.exp(-0.5 * ((ys[:, None] - py) / size) ** 2 - 0.5 * ((xs[None] - px) / wide) ** 2)
        pano[np.ix_(ys, xs % w)] += (power * g)[..., None] * np.array([1 + tone, 1, 1 - tone], np.float32)


def render_rows(shade, width, supersample=2, rows=128):
    """Call shade(az, el, footprint_width) in strips and average supersamples."""
    h, k = width // 2, supersample
    out = np.empty((h, width, 3), np.float32)
    for r in range(0, h, rows):
        end = min(r + rows, h)
        az, el = rays(width * k, r * k, end * k)
        q = shade(az, el, width * k)
        out[r:end] = cv2.resize(q, (width, end - r), interpolation=cv2.INTER_AREA) if k > 1 else q
    return out


def check(pano):
    """Numbers that catch a broken panorama. They do not replace looking at it."""
    h, w = pano.shape[:2]
    y = lum(pano)
    area = np.cos((0.5 - (np.arange(h) + 0.5) / h) * np.pi)[:, None] * (2 * np.pi / w) * (np.pi / h)
    steps = np.abs(np.diff(np.log(y + 1e-3), axis=1)).mean(0)
    seam = np.abs(np.log(y[:, 0] + 1e-3) - np.log(y[:, -1] + 1e-3)).mean()
    low = float(np.percentile(y[::4, ::4], 1))
    return {
        "size": [w, h],
        "finite": bool(np.isfinite(pano).all()),
        "peak": round(float(y.max()), 2),
        "median": round(float(np.median(y)), 4),
        "mean_radiance": round(float((y * area).sum() / (4 * np.pi)), 4),
        "stops_1pct_to_peak": round(float(np.log2(y.max() / max(low, 1e-6))), 1),
        "wrap_step_vs_typical": round(float(seam / max(np.median(steps), 1e-9)), 2),
        "share_of_light_from_0.1pct_pixels": round(float(np.sort((y * area).ravel())[-y.size // 1000:].sum() / (y * area).sum()), 3),
    }


def save(pano, prefix, half_exr=True):
    """Write PREFIX.hdr, a half-size EXR when OpenEXR is installed, and a display preview."""
    prefix = Path(prefix)
    paths = [prefix.with_name(prefix.name + s) for s in (".hdr", "-half.exr", "-preview.jpg", ".json")]
    for p in paths:
        if p.exists():
            raise SystemExit(f"{p} already exists. Choose a fresh output name.")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pano = np.maximum(pano, 1e-5).astype(np.float32)
    write_hdr(paths[0], pano)
    report, files = check(pano), [paths[0]]
    back = read_hdr(paths[0])
    top = pano.max(2)
    errors = (np.abs(back - pano).max(2) / top)[top > 0.01]
    report["rgbe_max_error"] = round(float(errors.max()), 4) if errors.size else None
    half = cv2.resize(pano, (pano.shape[1] // 2, pano.shape[0] // 2), interpolation=cv2.INTER_AREA)
    if half_exr:
        try:
            import OpenEXR

            header = {"type": OpenEXR.scanlineimage, "compression": OpenEXR.ZIP_COMPRESSION}
            OpenEXR.File(header, {"RGB": half.astype(np.float16)}).write(str(paths[1]))
            files.append(paths[1])
        except ImportError:
            report["exr"] = "skipped, OpenEXR is not installed"
    small = cv2.resize(pano, (2400, 1200), interpolation=cv2.INTER_AREA)
    with new_file(paths[2]) as f:
        Image.fromarray((to_srgb(small) * 255 + 0.5).astype(np.uint8)).save(f, "JPEG", quality=92)
    files.append(paths[2])
    report["files"] = {str(p): os.path.getsize(p) for p in files}
    with new_file(paths[3]) as f:
        f.write(json.dumps(report, indent=2).encode())
    return report
