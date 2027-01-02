"""Synthesize a looping stereo flight sound that follows the motion stored in a GLB."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from art_scene import accessor, bounds, load, resolve
from files import new_file

RATE = 48000


def track(path, name="Craft flight"):
    """Return key times, positions, share of peak bank, turn rate and the times of close passes."""
    doc, data = load(path)
    node, found, events = resolve(doc, name), {}, None
    for clip in doc.get("animations", []):
        for c in clip["channels"]:
            if c["target"].get("node") == node:
                events = clip.get("extras", {}).get("events", events)
                s = clip["samplers"][c["sampler"]]
                found[c["target"]["path"]] = [accessor(doc, data, s[k]).astype(float) for k in ("input", "output")]
    if not {"translation", "rotation"} <= found.keys():
        raise ValueError(f"{name} has no flight. Make it with flight.py")
    t, p = found["translation"]
    q = Rotation.from_quat(found["rotation"][1])
    if len(found["rotation"][1]) != len(t) or np.abs(p[0] - p[-1]).max() > 1e-3:
        raise ValueError("Use a looping flight with matching position and rotation keys")
    p, bank = p[:-1], np.abs(q.apply([1, 0, 0])[:-1, 1])
    way = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    angle = np.unwrap(np.arctan2(way[:, 0], -way[:, 2]))
    turn = np.angle(np.exp(1j * (np.roll(angle, -1) - angle)))
    if events is None:
        # A flight from an older version. Look for the arches instead.
        arches = [np.mean(bounds(doc, data, i), 0) for i, n in enumerate(doc["nodes"])
                  if n.get("name", "").startswith("Arch ") and "mesh" in n]
        gaps = [np.hypot(p[:, 0] - c[0], p[:, 2] - c[2]) for c in arches]
        passes = [float(t[g.argmin()]) for g in gaps if g.min() <= 60]
    else:
        passes = [float(e["at_s"]) % float(t[-1]) for e in events if e.get("kind") == "pass"]
    return t, p, bank / max(bank.max(), 1e-9), turn / max(np.abs(turn).max(), 1e-9), passes


def synthesize(t, p, bank, turn, passes, a):
    """Mix engine, air, echo and pad. Every layer completes whole cycles, so the loop is seamless."""
    seconds, K = float(t[-1]), len(p)
    N = round(seconds * RATE)
    now, rng = np.arange(N) / RATE, np.random.default_rng(a.seed)

    def up(v):
        return np.interp(np.arange(N) / N * K, np.arange(K + 1), np.append(v, v[0]))

    def noise(lo, hi):
        # Shaping a whole-length spectrum gives noise that repeats without a seam.
        f, x = np.fft.rfftfreq(N, 1 / RATE), np.fft.rfft(rng.normal(size=N))
        x *= np.exp(-((np.log(np.maximum(f, 1) / np.sqrt(lo * hi)) / np.log(hi / lo) * 1.7) ** 2))
        x = np.fft.irfft(x, N)
        return x / x.std()

    def tone(hz, bend):
        # Nudge the pitch so that the phase closes after one loop.
        f = hz * (1 + bend * (load - load.mean()))
        cycles = f.sum() / RATE
        return 2 * np.pi * np.cumsum(f * max(round(cycles), 1) / cycles) / RATE

    load = up(bank)
    pan = np.clip(up(gaussian_filter1d(turn, 20 * K / 960, mode="wrap")), -1, 1)
    span = np.ptp(p[:, 1])
    # Openness runs from 0 deep in the canyon to 1 above the rim.
    sky = up((p[:, 1] - p[:, 1].min()) / span) if span > 60 else np.zeros(N)
    e = tone(a.engine_hz, 0.35)
    m = 0.16 * sum(np.sin(k * e + 0.3 * k * k) / k**1.15 for k in range(1, 9))
    e = tone(a.engine_hz * 1.507, 0.35)
    m += 0.112 * sum(np.sin(k * e) / k**1.3 for k in range(1, 7))
    whine = np.sin(tone(a.engine_hz * 16.2, 0.2)) + 0.5 * np.sin(tone(a.engine_hz * 24.3, 0.2))
    m += 0.018 * whine * (0.4 + load)
    m += 0.20 * noise(60, 420) * (0.8 + 0.5 * load) + 0.045 * noise(900, 5200) * (0.35 + 0.65 * load)
    m += 0.075 * a.wind * noise(220, 1500) * (0.25 + 0.9 * sky)
    echo = (0.30 * np.roll(m, int(0.061 * RATE)) + 0.18 * np.roll(m, int(0.113 * RATE))) * (1 - sky) * a.echo
    left = m * (1 - 0.45 * pan) + 0.8 * echo
    right = m * (1 + 0.45 * pan) + 0.8 * np.roll(echo, int(0.017 * RATE))
    out = np.stack([left, right], 1) * 0.62

    if a.music:
        pad, peak = np.zeros((N, 2)), float(p[:, 1].argmax()) / K
        # Four chords around the loop. The brightest swells at the highest point.
        for at, width, chord in ((0.97, 0.50, (73.4, 146.8, 220, 261.6)), (0.41, 0.38, (58.3, 146.8, 233.1, 349.2)),
                                 (0.68, 0.41, (87.3, 174.6, 261.6, 392, 523.3, 659.3)), (0.87, 0.26, (65.4, 164.8, 196, 293.7))):
            x = ((now / seconds - (at - 0.68 + peak) + 0.5) % 1 - 0.5) / width
            swell = np.where(np.abs(x) < 0.5, np.cos(np.pi * x).clip(0) ** 1.2, 0)
            for hz in chord:
                for c, side in ((0, -1), (1, 1)):
                    w = 2 * np.pi * (round(hz * seconds) + side) / seconds * now
                    pad[:, c] += swell * (np.sin(w) + 0.35 * np.sin(2 * w) + 0.15 * np.sin(3 * w))
        out += 0.05 * a.music * pad * (0.75 + 0.7 * sky[:, None])
    events, rush = [], noise(300, 2400)
    for when in passes:
        events.append(round(when, 3))
        x = ((now - when) / seconds + 0.5) % 1 - 0.5
        out += (0.16 * rush * np.exp(-((x * seconds / 0.16) ** 2)))[:, None]
    out = np.tanh(out * 1.1)
    return out * 0.85 / np.abs(out).max(), events


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="GLB from flight.py")
    p.add_argument("output", type=Path, help="New .wav")
    p.add_argument("--part", default="Craft flight", help="Animated node to listen to")
    p.add_argument("--engine-hz", type=float, default=58.0, help="Engine pitch, 20 to 300")
    p.add_argument("--wind", type=float, default=1.0, help="Wind level, 0 to 3")
    p.add_argument("--echo", type=float, default=1.0, help="Canyon echo level, 0 to 2")
    p.add_argument("--music", type=float, default=1.0, help="Chord pad level, 0 to 2. 0 is none")
    p.add_argument("--seed", type=int, default=4)
    a = p.parse_args(argv)
    if a.output.suffix.lower() != ".wav" or a.output.exists() or a.output.is_symlink():
        p.error("Choose a fresh .wav path")
    if not (20 <= a.engine_hz <= 300 and 0 <= a.wind <= 3 and 0 <= a.echo <= 2 and 0 <= a.music <= 2 and a.seed >= 0):
        p.error("A sound setting is outside its range")
    try:
        out, events = synthesize(*track(a.input, a.part), a)
        with new_file(a.output) as f:
            wavfile.write(f, RATE, (out * 32767).astype("<i2"))
    except (ValueError, LookupError, OSError) as exc:
        p.error(str(exc))
    step = np.abs(np.diff(out, axis=0))
    print(json.dumps(dict(output=str(a.output), seconds=round(len(out) / RATE, 3), arch_passes_s=events,
                          loop_step=round(float(np.abs(out[0] - out[-1]).max()), 4),
                          usual_step=round(float(step.mean()), 4))))


if __name__ == "__main__":
    main()
