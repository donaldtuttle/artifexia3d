"""Round-trip checks across the studio environment and matched backplate tools."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts"
sys.path.insert(0, str(SCRIPTS))
import backplate
from radiance import read_hdr


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_view(self, name, src, *settings):
        out = self.root / name
        with patch.object(sys, "argv", ["backplate.py", str(src), str(out), *settings]):
            backplate.main()
        return json.loads((out / "camera.json").read_text(encoding="utf-8"))

    def test_studio_linear_plate_and_preview_exposure(self):
        hdr = self.root / "softbox.hdr"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPTS / "studio.py"),
                "studio",
                str(hdr),
                "--size",
                "512",
            ],
            check=True,
        )
        opts = [
            "--yaw",
            "-45",
            "--pitch",
            "35",
            "--lens-mm",
            "18",
            "--width",
            "120",
            "--samples",
            "2",
        ]
        meta = self.run_view("a", hdr, *opts)
        self.run_view("b", hdr, *opts, "--ev", "-4")
        self.assertEqual(meta["size_px"], [120, 60])
        self.assertAlmostEqual(meta["hfov_deg"], 90)
        self.assertEqual(meta["samples_per_pixel"], 4)
        self.assertAlmostEqual(
            meta["horizon_fraction_from_top"], 0.5 + math.tan(math.radians(35))
        )
        raw = read_hdr(self.root / "a/backplate.hdr")
        self.assertEqual(raw.shape, (60, 120, 3))
        self.assertGreater(raw[30, 60, 0], 6)
        np.testing.assert_array_equal(raw, read_hdr(self.root / "b/backplate.hdr"))
        self.assertNotEqual(
            (self.root / "a/backplate.png").read_bytes(),
            (self.root / "b/backplate.png").read_bytes(),
        )

    def test_seam_warning_and_audit_only(self):
        src = self.root / "broken.png"
        pixels = np.zeros((120, 240, 3), np.uint8)
        pixels[:, :120] = 255
        Image.fromarray(pixels).save(src)
        info = self.run_view(
            "audit", src, "--width", "200", "--pitch", "0", "--check-only"
        )
        self.assertEqual(info["horizon_fraction_from_top"], 0.5)
        self.assertTrue(info["seam"]["inspect_join"])
        self.assertEqual(info["seam"]["join_mean_rgb_step"], 255.0)
        self.assertEqual(
            {f.name for f in (self.root / "audit").iterdir()},
            {"review.png", "camera.json"},
        )

    def test_srgb_linear_interpolation_at_join(self):
        fixture = np.zeros((16, 32, 3), np.uint8)
        fixture[:, 0, :] = 255
        frame = backplate.project(fixture, 21, 11, math.pi, 0, math.pi / 2)
        center = backplate.display(frame, False, 0)[5, 10]
        np.testing.assert_array_equal(center, [188] * 3)

    def test_jpeg_and_lens_match(self):
        src = self.root / "level.jpg"
        Image.new("RGB", (320, 160), (46, 48, 70)).save(src)
        info = self.run_view(
            "plate",
            src,
            "--width",
            "128",
            "--height",
            "80",
            "--lens-mm",
            "50",
            "--sensor-mm",
            "36",
            "--pitch",
            "-3",
        )
        self.assertAlmostEqual(info["hfov_deg"], math.degrees(2 * math.atan(18 / 50)))
        self.assertAlmostEqual(info["focal_length_mm"], 50)
        self.assertLess(info["horizon_fraction_from_top"], 0.5)
        self.assertFalse(info["seam"]["inspect_join"])
        self.assertFalse((self.root / "plate/backplate.hdr").exists())

    def test_reject_alpha(self):
        src = self.root / "transparent.png"
        Image.new("RGBA", (32, 16), (0, 0, 0, 128)).save(src)
        with self.assertRaises(ValueError):
            backplate.read_panorama(src)

    def test_poles_are_clamped(self):
        src = np.zeros((12, 24, 3), np.float32)
        src[0] = 1
        src[-1] = 4
        for sign, expected in [(1, 1), (-1, 4)]:
            plate = backplate.project(src, 17, 17, 0, sign * math.pi / 2, 1.0)
            np.testing.assert_array_equal(plate[8, 8], [expected] * 3)


if __name__ == "__main__":
    unittest.main()
