"""Geometry, units and material checks on the actual exported product meshes."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts"))
import art_scene
import inspect_glb
import product


class TestProduct(unittest.TestCase):
    def build(self, **settings):
        doc, data = art_scene.empty_scene()
        product.apply(doc, data, {**product.DEFAULTS, **settings})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.glb"
            art_scene.save(doc, data, path)
            return inspect_glb.Scene(path)

    def test_products_are_closed_and_uvs_have_one_orientation(self):
        for kind in ("jar", "case", "bottle", "knob"):
            with self.subTest(kind=kind):
                scene = self.build(kind=kind)
                report = inspect_glb.report(scene)
                self.assertFalse(report["warnings"], report)
                self.assertFalse(report["notes"], report)
                self.assertTrue(all(p["closed"] and p["shells"] == 1 for p in report["parts"]))
                self.assertEqual(scene.parts, ["Knob"] if kind == "knob" else ["Body", "Lid"])
                np.testing.assert_allclose(np.linalg.norm(scene.normal, axis=1), 1)
                a, b, c = scene.pos[scene.faces].transpose(1, 0, 2)
                n = np.cross(b - a, c - a)
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                self.assertGreater((n[:, None] * scene.normal[scene.faces]).sum(2).min(), 0.98)
                uv = np.vstack([scene.read(p["attributes"]["TEXCOORD_0"]) for p in scene.prims])
                self.assertTrue(((uv > 0) & (uv < 1)).all())
                a, b, c = uv[scene.faces].transpose(1, 0, 2)
                u, v = b - a, c - a
                self.assertTrue(np.all(u[:, 0] * v[:, 1] < u[:, 1] * v[:, 0]))

    def test_jar_wall_floor_lip_and_lid_in_mm(self):
        scene = self.build(diameter_mm=72, height_mm=98, lid_mm=14, wall_mm=3, bevel_mm=1.25)
        body, lid = [scene.pos[np.unique(scene.faces[scene.part == i])] * 1000 for i in (0, 1)]
        np.testing.assert_allclose(body.min(0), [-36, 0, -36], atol=1e-5)
        np.testing.assert_allclose(body.max(0), [36, 84, 36], atol=1e-5)
        np.testing.assert_allclose([lid[:, 1].min(), lid[:, 1].max()], [84, 98], atol=1e-5)
        # Both cylindrical walls and the start of the bottom bevel.
        for point in ([0, 1.25, 36], [0, 4.25, 33], [0, 0, 34.75], [0, 3, 0]):
            self.assertLess(np.linalg.norm(body - point, axis=1).min(), 1e-5)

    def test_bottle_has_a_real_neck_and_parallel_shoulder(self):
        scene = self.build(kind="bottle", height_mm=140, lid_mm=20, neck_mm=32, wall_mm=2)
        body, lid = [scene.pos[np.unique(scene.faces[scene.part == i])] * 1000 for i in (0, 1)]
        np.testing.assert_allclose(np.ptp(lid, axis=0), [32, 20, 32], atol=1e-5)
        for r in (16, 14):
            self.assertTrue(np.any((body[:, 1] > 110) & np.isclose(body[:, 2], r)))
        # Endpoints along each sloped wall lie on parallel lines, exactly 2 mm apart.
        slope = np.array([16, 24]) / np.hypot(16, 24)
        meridian = body[np.isclose(body[:, 0], 0) & (body[:, 2] > 0)]
        d = (meridian[:, 1:] - [78, 32]) @ slope
        for offset in (0, -2):
            self.assertGreaterEqual(np.isclose(d, offset, atol=1e-5).sum(), 2)

    def test_case_and_knob(self):
        case = self.build(kind="case", width_mm=120, height_mm=35, depth_mm=70, corner_mm=6)
        np.testing.assert_allclose(np.ptp(case.pos, axis=0) * 1000, [120, 35, 70], atol=1e-5)
        back = case.pos[:, 2] * 1000
        self.assertAlmostEqual(back[np.isclose(case.pos[:, 0], 0)].min(), -35, places=4)
        knob = self.build(kind="knob", diameter_mm=30, height_mm=18, bore_mm=8, metallic=0.9)
        np.testing.assert_allclose(np.ptp(knob.pos, axis=0) * 1000, [30, 18, 30], atol=1e-5)
        self.assertLess(np.linalg.norm(knob.pos * 1000 - [0, 0.7, 4], axis=1).min(), 1e-5)
        mat = knob.material(knob.prims[0])["pbrMetallicRoughness"]
        self.assertEqual(mat["metallicFactor"], 0.9)

    def test_grip_only_changes_the_outside_of_the_knob(self):
        for flutes in (0, 16):
            knob = self.build(kind="knob", flutes=flutes, height_mm=20, diameter_mm=30)
            pos = knob.pos * 1000
            radius = np.linalg.norm(pos[:, (0, 2)], axis=1)
            ring = radius[np.isclose(pos[:, 1], 19.3)]
            self.assertAlmostEqual(ring.max(), 15, places=5)
            self.assertAlmostEqual(ring.min(), 14.4 if flutes else 15, places=5)
            inner = radius[np.isclose(pos[:, 1], 17.3) & (radius < 4)]
            self.assertGreater(len(inner), 16)
            np.testing.assert_allclose(inner, 3, atol=1e-5)

    def test_impossible_products_are_rejected(self):
        for options in [
            dict(kind="bottle", neck_mm=4),
            dict(segments=17),
            dict(wall_mm=-1),
            dict(height_mm=8),
            dict(kind="case", corner_mm=33),
            dict(kind="knob", bore_mm=64),
            dict(lid_color="unknown"),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.build(**options)


if __name__ == "__main__":
    unittest.main()
