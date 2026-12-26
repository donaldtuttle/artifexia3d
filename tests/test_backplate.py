"""Backplate CLI regression tests. Run with python -m unittest discover -s tests."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts/backplate.py"


def directional_panorama(width=512):
    """Encode world directions as RGB so the output can be checked per pixel."""
    height = width // 2
    lon = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(height) + 0.5) / height)[:, None] * np.pi
    xyz = np.stack(
        (
            np.cos(lat) * np.sin(lon),
            np.broadcast_to(np.sin(lat), (height, width)),
            np.cos(lat) * np.cos(lon),
        ),
        axis=-1,
    )
    return Image.fromarray(np.rint(127.5 * (1 + xyz)).astype("uint8"))


def expected_rgb(x, y, width, height, yaw, pitch, hfov):
    """Form a ray from a pinhole through the center of a square sensor pixel."""
    azimuth, elevation = map(math.radians, (yaw, pitch))
    right = np.array([math.cos(azimuth), 0, -math.sin(azimuth)])
    forward = np.array(
        [
            math.sin(azimuth) * math.cos(elevation),
            math.sin(elevation),
            math.cos(azimuth) * math.cos(elevation),
        ]
    )
    up = np.cross(forward, right)
    focal_px = width / (2 * math.tan(math.radians(hfov) / 2))
    ray = (
        focal_px * forward + (x + 0.5 - width / 2) * right + (height / 2 - y - 0.5) * up
    )
    return 127.5 * (1 + ray / np.linalg.norm(ray))


class BackplateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source image.png"
        directional_panorama().save(self.source)
        self.output = self.root / "camera view"

    def project(self, width=240, height=120, yaw=0, pitch=0, hfov=90):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPT),
                str(self.source),
                str(self.output),
                "--width",
                str(width),
                "--height",
                str(height),
                "--yaw",
                str(yaw),
                "--pitch",
                str(pitch),
                "--hfov",
                str(hfov),
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )

    def check_view(self, width, height, yaw, pitch, hfov):
        original = self.source.read_bytes()
        result = self.project(width, height, yaw, pitch, hfov)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.source.read_bytes(), original)
        metadata = json.loads((self.output / "camera.json").read_text(encoding="utf-8"))
        self.assertIsInstance(metadata, dict)
        self.assertTrue(metadata)
        with Image.open(self.output / "review.png") as review:
            review.verify()
        with Image.open(self.output / "backplate.png") as plate:
            self.assertEqual(plate.size, (width, height))
            pixels = np.asarray(plate.convert("RGB"))
        for y in (0, height // 2, height - 1):
            for x in (0, width // 4, width // 2, 3 * width // 4, width - 1):
                with self.subTest(x=x, y=y):
                    expected = expected_rgb(x, y, width, height, yaw, pitch, hfov)
                    np.testing.assert_allclose(pixels[y, x], expected, atol=2, rtol=0)

    def test_centered_view(self):
        self.check_view(240, 120, 0, 0, 90)

    def test_yaw_across_antimeridian(self):
        self.check_view(240, 120, 178, 15, 104)

    def test_pitched_view_with_different_aspect(self):
        self.check_view(240, 160, -62, -23, 64)

    def test_reject_non_panoramic_input(self):
        Image.new("RGB", (256, 256)).save(self.source)
        self.assertNotEqual(self.project().returncode, 0)
        self.assertFalse((self.output / "backplate.png").exists())

    def test_reject_invalid_fov(self):
        for fov in (0, 180):
            with self.subTest(hfov=fov):
                self.output = self.root / f"invalid-{fov}"
                self.assertNotEqual(self.project(hfov=fov).returncode, 0)
                self.assertFalse((self.output / "backplate.png").exists())

    def test_preserve_existing_destination(self):
        self.output.mkdir()
        existing = self.output / "backplate.png"
        existing.write_bytes(b"existing output")
        self.assertNotEqual(self.project().returncode, 0)
        self.assertEqual(existing.read_bytes(), b"existing output")
        self.assertEqual(list(self.output.iterdir()), [existing])


if __name__ == "__main__":
    unittest.main()
