"""Check that the ocean loop closes, matches its wave formula and exports cleanly."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts"
sys.path.insert(0, str(SCRIPTS))
import ocean

WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load(path):
    raw = Path(path).read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc, start = json.loads(raw[20 : 20 + size]), 28 + size

    def read(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        kind, width = "<u4" if a["componentType"] == 5125 else "<f4", WIDTH[a["type"]]
        out = np.frombuffer(raw, kind, a["count"] * width, start + view["byteOffset"])
        return out.reshape(-1, width) if width > 1 else out

    return doc, read


class TestOcean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = Path(cls.folder.name) / "ocean.glb"
        cls.info = ocean.build(cls.path, size=96)
        cls.doc, read = load(cls.path)
        cls.read = staticmethod(read)
        clip = cls.doc["animations"][0]
        cls.tracks = {
            c["target"]["path"]: cls.read(clip["samplers"][c["sampler"]]["output"])
            for c in clip["channels"]
        }
        cls.times = cls.read(clip["samplers"][0]["input"])
        cls.weights = cls.tracks["weights"].reshape(len(cls.times), -1)
        cls.surface = cls.doc["meshes"][0]["primitives"][0]

    def blend(self, frame, name):
        out = self.read(self.surface["attributes"][name]).astype(float)
        for w, target in zip(self.weights[frame], self.surface["targets"]):
            out = out + w * self.read(target[name])
        return out

    def test_keys_cover_the_loop_and_close(self):
        self.assertEqual(self.info["frames"], 45)
        np.testing.assert_allclose(self.times, np.arange(46) / 15, atol=1e-6)
        for name, values in self.tracks.items():
            with self.subTest(track=name):
                values = values.reshape(46, -1)
                np.testing.assert_array_equal(values[0], values[-1])
                step = np.abs(np.diff(values, axis=0)).max(1)
                # The step into the closing key is as smooth as the others.
                self.assertLess(step[-1], 1.05 * step[:-1].max())
                self.assertGreater(step.min(), 0)

    def test_blended_surface_matches_the_wave_formula(self):
        self.assertTrue(((self.weights >= 0) & (self.weights <= 1)).all())
        self.assertLessEqual(self.weights.shape[1], 8)
        side = np.linspace(-10, 10, 96)
        x, z = (a.ravel() for a in np.meshgrid(side, side))
        bands = ocean.wave_bands(3.0, 12, 25.0, 1.0)
        for frame in (0, 7, 31):
            expect = np.stack([x, 0 * x, z], 1)
            for cycles, k, waves in bands:
                omega = np.sqrt(ocean.GRAVITY * k)
                self.assertAlmostEqual(omega * 3, 2 * np.pi * cycles)
                for size, (dx, dz), offset in waves:
                    a = k * (dx * x + dz * z) - omega * frame / 15 + offset
                    s = -0.85 * size * np.sin(a)
                    expect += np.stack([dx * s, size * np.cos(a), dz * s], 1)
            np.testing.assert_allclose(self.blend(frame, "POSITION"), expect, atol=2e-5)

    def test_normals_follow_the_surface(self):
        faces = self.read(self.surface["indices"]).reshape(-1, 3)
        for frame in (0, 20):
            pos, normal = self.blend(frame, "POSITION"), self.blend(frame, "NORMAL")
            a, b, c = pos[faces.T]
            flat = np.cross(b - a, c - a)
            self.assertGreater(flat[:, 1].min(), 0)
            flat /= np.linalg.norm(flat, axis=1, keepdims=True)
            smooth = normal[faces].mean(1)
            smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
            self.assertGreater(np.mean((flat * smooth).sum(1)), 0.99)

    def test_ring_faces_point_outward(self):
        pos, normal, *groups = ocean.ring_mesh()
        for faces in groups:
            a, b, c = pos[faces.T]
            outward = (np.cross(b - a, c - a) * normal[faces[:, 0]]).sum(1)
            self.assertGreater(outward.min(), 0)
        np.testing.assert_allclose(
            np.linalg.norm(self.tracks["rotation"], axis=1), 1, atol=1e-6
        )

    def test_other_durations_and_no_ring(self):
        for duration, fps in ((2, 24), (5, 30), (12, 10)):
            with self.subTest(duration=duration):
                path = Path(self.folder.name) / f"loop{duration}.glb"
                info = ocean.build(path, duration, fps, size=64, ring=False)
                doc, _ = load(path)
                self.assertEqual(info["frames"], duration * fps)
                self.assertEqual(len(doc["nodes"]), 2)
                self.assertEqual(len(doc["animations"][0]["channels"]), 1)

    def test_coarse_mesh_leaves_out_short_waves(self):
        path = Path(self.folder.name) / "coarse.glb"
        info = ocean.build(path, size=32, patch=40)
        self.assertEqual(info["skipped_bands"], 3)
        self.assertEqual(info["morph_targets"], 2)

    def test_bad_input_leaves_no_file(self):
        def run(name, *options):
            path = Path(self.folder.name) / name
            command = [sys.executable, "-B", str(SCRIPTS / "ocean.py"), str(path)]
            return path, subprocess.run(
                [*command, *options], capture_output=True, text=True
            )

        for name, options, message in (
            ("folded.glb", ["--height", "4", "--size", "64"], "fold"),
            ("wide.glb", ["--patch", "900", "--size", "16"], "coarse"),
            ("partial.glb", ["--duration", "2.55", "--fps", "15"], "whole number"),
            ("nan.glb", ["--height", "nan"], "height"),
            ("ocean.obj", [], "fresh .glb"),
        ):
            with self.subTest(name=name):
                path, result = run(name, *options)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(path.exists())
        before = self.path.read_bytes()
        self.assertEqual(run("ocean.glb")[1].returncode, 2)
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
