"""Seeded textures, parametric meshes, waveform tori and linear studio lighting."""

import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.io import wavfile
from PIL import Image
from mesh import grid, export

tau = 2 * np.pi


def texture(kind, n, seed):
    y, x = np.mgrid[:n, :n] / n
    rng = np.random.default_rng(seed)
    noise = sum(
        nd.zoom(rng.normal(size=(k, k)), n / k, mode="grid-wrap", grid_mode=True)
        / k**0.65
        for k in (4, 8, 16, 32, 64)
    )
    if kind == "weave":
        a, b = x * 32, y * 32
        z = np.where(
            (np.floor(a) + np.floor(b)) % 2,
            np.sin(np.pi * (a % 1)),
            np.sin(np.pi * (b % 1)),
        )
        z += 0.12 * noise
    elif kind == "marble":
        z = np.abs(np.sin(tau * (3 * x + y + 0.85 * noise))) ** 0.35
    else:
        z = noise
    z = (z - z.min()) / max(np.ptp(z), 1e-9)
    return Image.fromarray(np.uint8(255 * z)).convert("RGB")


def waveform(path, n):
    _, v = wavfile.read(path)
    unsigned = v.dtype == np.uint8
    v = v.astype(float) - (128 if unsigned else 0)
    if v.ndim == 2:
        v = v.mean(1)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid WAV samples")
    envelope = np.max(
        abs(v[np.linspace(0, len(v) - 1, n * 64).astype(int)]).reshape(n, 64), axis=1
    )
    return nd.gaussian_filter1d(envelope, 1, mode="wrap") / max(envelope.max(), 1e-12)


def shape(kind, n, seed, distance, phase, wav):
    focus = np.exp(-0.2 * distance)
    if kind == "torus":
        u, v = np.meshgrid(np.arange(n) * tau / n, np.arange(n) * tau / n)
        wave = waveform(wav, n) if wav else 0.5 + 0.5 * np.cos(7 * u + phase)
        r = 0.023 + 0.012 * focus * wave
        radius = 0.08 + r * np.cos(v)
        mesh = grid(radius * np.cos(u), radius * np.sin(u), r * np.sin(v))
        idx = np.arange(n * n).reshape(n, n)
        right, down = np.roll(idx, -1, 1), np.roll(idx, -1, 0)
        diag = np.roll(right, -1, 0)
        faces = np.concatenate(
            [
                np.stack(s, 2).reshape(-1, 3)
                for s in [(idx, right, down), (right, diag, down)]
            ]
        )
        return mesh[0], faces, mesh[2] * (n - 1) / n
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(1, -1, n))
    if kind == "cymatics":
        z = np.cos(3 * np.pi * x + phase) * np.cos(5 * np.pi * y) - np.cos(
            5 * np.pi * x
        ) * np.cos(3 * np.pi * y + phase)
    else:
        rng = np.random.default_rng(seed)
        z = sum(
            np.sin(2**i * x * np.pi + phase + rng.uniform(0, tau))
            * np.cos(2**i * y * np.pi + rng.uniform(0, tau))
            / 1.7**i
            for i in range(min(7, int(np.log2(n)) - 1))
        )
    return grid(0.1 * x, 0.1 * y, 0.012 * z * focus)


def lighting(width, angle, exposure):
    h = width // 2
    lon = ((np.arange(width) + 0.5) / width - 0.5) * tau - np.radians(angle)
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    frame = np.zeros((h, width, 3), np.float32) + 0.035
    for az, el, sx, sy, power, color in [
        (-45, 35, 0.32, 0.21, 12, (1, 0.91, 0.8)),
        (65, 18, 0.45, 0.3, 3, (0.73, 0.84, 1)),
        (150, 15, 0.09, 0.32, 16, (1, 1, 1)),
    ]:
        d = lon - np.radians(az)
        x = np.arctan2(np.sin(d), np.cos(d)) / sx
        y = (lat[:, None] - np.radians(el)) / sy
        panel = np.exp(-(x**8 + y**8)) * np.cos(lat[:, None]) ** 2
        frame += panel[:, :, None] * power * np.array(color)
    return frame * 2.0**exposure


def rgbe(path, rgb):
    # Radiance scanlines with literal packets for each channel.
    h, w, _ = rgb.shape
    with path.open("xb") as f:
        f.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode())
        for row in rgb:
            _, exp = np.frexp(row.max(axis=1))
            channels = np.column_stack(
                [np.ldexp(row, 8 - exp[:, None]), exp + 128]
            ).astype("uint8")
            f.write(bytes([2, 2, w >> 8, w & 255]))
            for channel in channels.T:
                for j in range(0, w, 128):
                    block = channel[j : j + 128]
                    f.write(bytes([len(block)]) + block.tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "kind",
        choices=["weave", "marble", "noise", "torus", "cymatics", "fractal", "studio"],
    )
    p.add_argument("output", type=Path)
    p.add_argument("--size", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--distance", type=float, default=0)
    p.add_argument("--phase", type=float, default=0)
    p.add_argument("--wav", type=Path)
    p.add_argument("--rotate", type=float, default=0)
    p.add_argument("--ev", type=float, default=0)
    a = p.parse_args()
    out = a.output
    if out.exists() or (a.wav and a.kind != "torus"):
        p.error("Choose a fresh path and use WAV only with torus")
    if a.kind == "studio":
        n = a.size or 2000
        preview = out.with_suffix(".png")
        if (
            out.suffix != ".hdr"
            or n % 2
            or not 64 <= n <= 4096
            or not -16 <= a.ev <= 16
            or preview.exists()
        ):
            p.error("Use .hdr, even width 64..4096, EV +/-16 and a free PNG sibling")
        frame = lighting(n, a.rotate, a.ev)
        rgbe(out, frame)
        Image.fromarray(np.uint8(255 * (frame / (1 + frame)) ** (1 / 2.2))).save(
            preview
        )
    elif a.kind in ("weave", "noise", "marble"):
        n = a.size or 512
        if out.suffix != ".png" or not 64 <= n <= 4096:
            p.error("Choose a PNG at 64..4096 px")
        texture(a.kind, n, a.seed).save(out)
    else:
        n = a.size or 128
        if not 16 <= n <= 512 or not a.distance >= 0:
            p.error("Choose 16..512 samples and nonnegative distance")
        export(out, shape(a.kind, n, a.seed, a.distance, a.phase, a.wav))


if __name__ == "__main__":
    main()
