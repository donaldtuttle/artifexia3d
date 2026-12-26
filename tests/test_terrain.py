"""Check that fractal terrain has no preferred grid and keeps its controls."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts")
)
from studio import shape


def heights(n=128, seed=7, distance=0, phase=0):
    return shape("fractal", n, seed, distance, phase, None)[0][:, 1].reshape(n, n)


def direction_peak(z):
    """Detail energy in the strongest of 18 directions, relative to their mean."""
    n = len(z)
    window = np.outer(np.hanning(n), np.hanning(n))
    power = np.abs(np.fft.fftshift(np.fft.fft2((z - z.mean()) * window))) ** 2
    y, x = np.mgrid[:n, :n] - n // 2
    radius = np.hypot(x, y)
    band = (radius >= 8) & (radius < 32)
    angle = np.degrees(np.arctan2(y, x))[band] % 180
    # Whiten by radius so a few large features do not decide the result.
    energy = power[band] * radius[band] ** 3
    bins = np.minimum((angle / 10).astype(int), 17)
    mean = np.bincount(bins, energy, 18) / np.bincount(bins, minlength=18)
    return mean.max() / mean.mean()


class TestTerrain(unittest.TestCase):
    def test_detail_has_no_dominant_direction(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                self.assertLess(direction_peak(heights(seed=seed)), 4)

    def test_seed_controls_the_shape(self):
        np.testing.assert_array_equal(heights(seed=3), heights(seed=3))
        self.assertLess(
            abs(np.corrcoef(heights(seed=3).ravel(), heights(seed=4).ravel())[0, 1]),
            0.6,
        )

    def test_phase_is_smooth_and_loops(self):
        start = heights(phase=0)
        span = np.ptp(start)
        np.testing.assert_allclose(heights(phase=2 * np.pi), start, atol=1e-9)
        step = np.abs(heights(phase=0.02) - start).max()
        self.assertGreater(step, 0)
        self.assertLess(step, 0.05 * span)
        self.assertGreater(np.abs(heights(phase=np.pi) - start).max(), 0.2 * span)

    def test_distance_scales_the_relief(self):
        np.testing.assert_allclose(
            heights(distance=2), heights() * np.exp(-0.4), atol=1e-12
        )

    def test_size_adds_detail_without_changing_the_landform(self):
        coarse, fine = heights(n=65), heights(n=257)[::4, ::4]
        self.assertGreater(np.corrcoef(coarse.ravel(), fine.ravel())[0, 1], 0.95)

    def test_relief_is_plausible_for_every_size(self):
        for n in (16, 17, 64, 200, 512):
            with self.subTest(n=n):
                self.assertTrue(0.01 < np.ptp(heights(n=n)) < 0.05)


if __name__ == "__main__":
    unittest.main()
