"""Run with python -m unittest discover -s tests."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts")
)
from radiance import read_hdr, write_hdr

HEADER = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n"
ROW = HEADER + b"-Y 1 +X 8\n" + bytes([2, 2, 0, 8])


class TestRadiance(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.hdr"

    def test_roundtrip_black_and_hdr(self):
        for width in (4, 8, 128, 257):
            path = self.path.with_name(f"{width}.hdr")
            src = np.random.default_rng(width).random((6, width, 3)) * 21
            src[0] = 0
            src[1] = [0.125, 2, 16]
            write_hdr(path, src)
            got = read_hdr(path)
            self.assertEqual(got.dtype, np.float32)
            np.testing.assert_array_equal(got[:2], src[:2])
            self.assertTrue(
                (abs(got - src) <= src.max(axis=2, keepdims=True) / 128).all()
            )
            with self.assertRaises(FileExistsError):
                write_hdr(path, src)

    def test_mixed_packets_and_zero_exponent(self):
        # Red 128, green 0..7, blue 64. The first pixel's exponent encodes black.
        self.path.write_bytes(
            ROW + bytes([136, 128, 8, *range(8), 136, 64, 1, 0, 135, 130])
        )
        expected = np.array([[0, 0, 0]] + [[2, i / 64, 1] for i in range(1, 8)])
        np.testing.assert_array_equal(read_hdr(self.path)[0], expected)

    def test_bad_inputs(self):
        for data in (
            b"",
            HEADER + b"+Y 1 +X 8\n",
            HEADER + b"-Y 1 +X 16385\n",
            HEADER + b"-Y 8000 +X 8000\n",
            HEADER + b"-Y 1 +X 8\n" + bytes([2, 2, 0, 9]),
            ROW + bytes([0]),
            ROW + bytes([137, 10]),
            ROW + bytes([8, 10]),
        ):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                read_hdr(self.path)

    def test_bad_samples(self):
        for value in (-1, np.inf, np.nan, 2.0**127):
            with self.assertRaises(ValueError):
                write_hdr(self.path, np.full((1, 8, 3), value))
            self.assertFalse(self.path.exists())
