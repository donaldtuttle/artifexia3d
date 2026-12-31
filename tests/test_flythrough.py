"""Exercise the FPV camera and independently check the swept flight path."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts"
sys.path.insert(0, str(SCRIPTS))
import art_scene
import flythrough
import mesh
import remake
import studio


def tracks(doc, data):
    clip = doc["animations"][-1]
    t = {}
    for channel in clip["channels"]:
        sampler = clip["samplers"][channel["sampler"]]
        t[channel["target"]["path"]] = art_scene.accessor(doc, data, sampler["output"])
    times = art_scene.accessor(doc, data, sampler["input"])
    return times, t["translation"], t["rotation"]


def table(z, y):
    """A rectangular strip, with customizable rises along the Z axis."""
    doc, data = art_scene.empty_scene()
    x, grid_z = np.meshgrid([-1, 1], z)
    grid_y = np.broadcast_to(np.array(y)[:, None], x.shape)
    p, f, uv = mesh.grid(x, grid_y, grid_z)
    art_scene.add_mesh(doc, data, "Ground", p, np.tile([0, 1, 0], (len(p), 1)), uv, f, [0.5] * 3)
    return doc, data


class TestFlythrough(unittest.TestCase):
    def test_cli_camera_follows_real_fractal_and_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "ground.glb", Path(tmp) / "fpv.glb"
            ground = studio.shape("fractal", 64, 7, 0, 0, None)
            mesh.export(src, ground, up=1)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(SCRIPTS / "flythrough.py"),
                    str(src),
                    str(dst),
                    "--clearance-mm",
                    "7",
                    "--fov",
                    "72",
                    "--duration",
                    "4",
                    "--fps",
                    "60",
                ],
                check=True,
                capture_output=True,
            )
            doc, data = art_scene.load(dst)
            base, original = art_scene.load(src)
        self.assertTrue(data.startswith(original))
        self.assertEqual(base["meshes"], doc["meshes"])
        camera = doc["cameras"][0]
        self.assertEqual(camera["type"], "perspective")
        self.assertAlmostEqual(np.rad2deg(camera["perspective"]["yfov"]), 72)
        clip = doc["animations"][-1]
        self.assertEqual(clip["name"], "FPV Flythrough")
        (index,) = {c["target"]["node"] for c in clip["channels"]}
        self.assertIn(index, doc["scenes"][0]["nodes"])
        self.assertEqual(doc["nodes"][index]["camera"], 0)
        t, p, q = tracks(doc, data)
        np.testing.assert_allclose(t, np.arange(241) / 60, atol=1e-6)
        np.testing.assert_array_equal(p[0], p[-1])
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
        self.assertAlmostEqual(abs(q[0] @ q[-1]), 1, places=5)
        self.assertGreater(np.min((q[1:] * q[:-1]).sum(axis=1)), 0.95)
        self.assertGreater(np.ptp(p[:, 1]), 0.005)

        # Independent height lookup on the two triangles of each grid cell.
        # Check all keys and 20 intermediate positions per linear span.
        f = np.linspace(0, 1, 22)[None, :, None]
        x, y, z = ((1 - f) * p[:-1, None] + f * p[1:, None]).reshape(-1, 3).T
        h = ground[0][:, 1].reshape(64, 64)
        u, v = (x + 0.1) * 315, (z + 0.1) * 315
        i, j = u.astype(int), v.astype(int)
        u, v = u - i, v - j
        a, b, c, d = h[j, i], h[j, i + 1], h[j + 1, i], h[j + 1, i + 1]
        surface = np.where(
            u + v <= 1, a + u * (b - a) + v * (c - a), d + (1 - u) * (c - d) + (1 - v) * (b - d)
        )
        self.assertGreaterEqual(np.min(y - surface), 0.007 - 1e-7)
        r = Rotation.from_quat(q).as_matrix()
        self.assertGreater(r[:, 1, 1].min(), 0)  # Camera +Y never inverts.
        roll = np.rad2deg(np.arctan2(-r[:, 1, 0], r[:, 1, 1]))
        self.assertAlmostEqual(np.max(abs(roll)), 24, places=4)
        self.assertLess(roll.min(), -15)
        self.assertGreater(roll.max(), 15)

    def test_narrow_ridge_between_keys_and_parent_transform(self):
        # A 2 mm wide ridge is deliberately missed by every key on this path.
        doc, data = table([-1, 0.049, 0.050, 0.051, 1], [0, 0, 0.4, 0, 0])
        doc["nodes"].append(dict(children=[0], scale=[2, 2, 1], translation=[5, 0.3, 0]))
        doc["scenes"][0]["nodes"] = [1]
        flythrough.apply(doc, data, dict(path="straight", duration=1, fps=16, clearance_mm=35))
        _, p, q = tracks(doc, data)
        self.assertGreater(abs(p[:, 2] - 0.05).min(), 0.04)
        np.testing.assert_allclose(p[:, 0], 5)
        self.assertGreaterEqual(np.interp(0.05, *p[::-1, [2, 1]].T), 1.135 - 1e-6)
        self.assertAlmostEqual(float(p[0, 1]), 0.335, places=6)
        # Local -Z faces the direction of travel.
        self.assertTrue((Rotation.from_quat(q).as_matrix()[:, 2, 2] > 0).all())

    def test_oval_and_weave_can_disable_bank(self):
        for kind in ("oval", "weave"):
            doc, data = table([-1, 1], [0, 0])
            flythrough.apply(doc, data, dict(path=kind, bank=0.0))
            _, p, q = tracks(doc, data)
            self.assertEqual(np.array_equal(p[0], p[-1]), kind == "oval")
            self.assertGreater(np.ptp(p[:, 0]), 0.5)
            np.testing.assert_allclose(Rotation.from_quat(q).as_matrix()[:, 1, 0], 0, atol=1e-6)

    def test_recipe_rebuild_preserves_existing_camera_and_changes_clearance(self):
        doc, data = table([-1, 1], [0, 0])
        doc["cameras"] = [
            dict(name="FPV Flythrough", type="perspective", perspective=dict(yfov=1, znear=0.1))
        ]
        doc["nodes"].append(dict(camera=0, translation=[1, 3, 2]))
        doc["scenes"][0]["nodes"].append(1)
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, new = [Path(tmp) / name for name in ("src.glb", "dst.glb", "new.glb")]
            art_scene.save(doc, data, src)
            options = "--duration 1 --fps 15 --clearance-mm 5".split()
            flythrough.main([str(src), str(dst), *options])
            remake.remake(dst, new, ["clearance_mm=15"])
            (doc, data), (edited, binary) = art_scene.load(dst), art_scene.load(new)
        self.assertEqual(edited["nodes"][1], doc["nodes"][1])
        self.assertEqual(len(edited["cameras"]), 2)
        self.assertEqual(edited["animations"][0]["name"], "FPV Flythrough 2")
        old_p, new_p = tracks(doc, data)[1], tracks(edited, binary)[1]
        np.testing.assert_array_equal(new_p[:, [0, 2]], old_p[:, [0, 2]])
        np.testing.assert_allclose(new_p[:, 1] - old_p[:, 1], 0.01, atol=1e-7)

    def test_loops_turn_smoothly(self):
        # A camera that whips around a corner is unpleasant to watch, whatever its bank.
        for kind, limit in dict(figure8=120, oval=50).items():
            doc, data = table([-1, 1], [0, 0])
            flythrough.apply(doc, data, dict(path=kind, bank=0.0))
            t, p, q = tracks(doc, data)
            heading = Rotation.from_quat(q).as_matrix()[:, (0, 2), 2]
            turn = np.unwrap(np.arctan2(*heading.T))
            rate = np.rad2deg(np.diff(np.r_[turn, turn[1] + round((turn[-1] - turn[0]) / 2 / np.pi) * 2 * np.pi]))
            self.assertLess(abs(rate).max() * 30, limit)
            self.assertLess(abs(np.diff(rate)).max() * 30, 10)
            # Both loops of the eight cross the middle and turn opposite ways.
            self.assertEqual(rate.min() < 0 < rate.max(), kind == "figure8")
            self.assertGreater(np.ptp(p[:, 0]), 1.3)
            self.assertGreater(np.ptp(p[:, 2]), 0.6)

    def test_invalid_settings_moving_mesh_and_holes(self):
        doc, data = table([-1, 1], [0, 0])
        for settings in (
            dict(path="bad"),
            dict(clearance_mm=0),
            dict(bank=90),
            dict(duration=-1),
            dict(fps=0),
            dict(fov=180),
        ):
            with self.assertRaises(ValueError):
                flythrough.apply(doc, data, settings)
        doc["animations"] = [dict(channels=[dict(target=dict(node=0))])]
        with self.assertRaisesRegex(ValueError, "static"):
            flythrough.apply(doc, data, {})
        del doc["animations"]
        prim = doc["meshes"][0]["primitives"][0]
        doc["accessors"][prim["indices"]]["count"] = 3
        with self.assertRaisesRegex(ValueError, "gap"):
            flythrough.apply(doc, data, {})


if __name__ == "__main__":
    unittest.main()
