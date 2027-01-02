"""Craft, flames, canyon, flight, sky and sound, checked on the files they write."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

from test_ocean import load  # noqa: F401  Adds the scripts folder to the path.
import art_scene
import canyon
import flight
import flight_audio
import hardsurface
import plume
import remake
import shapes
import space_sky
from radiance import read_hdr

QUICK = ["--grid=200", "--texture=512", "--boulders=300", "--extent-m=3000"]


def quiet(call, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            result = call(*args)
        except SystemExit:
            raise ValueError(err.getvalue()) from None
    return result if result is not None else json.loads(out.getvalue())


class FlightTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.dir = Path(cls.tmp.name)
        quiet(hardsurface.main, [str(d / "craft.glb")])
        quiet(canyon.main, [str(d / "land.glb"), *QUICK])
        quiet(flight.main, [str(d / "land.glb"), str(d / "fly.glb"), f"--craft={d / 'craft.glb'}",
                            "--climb=250", "--fps=30"])
        quiet(plume.main, [str(d / "fly.glb"), str(d / "hot.glb"), "--fps=30"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tracks(self, name):
        doc, data = art_scene.load(self.dir / name)
        return {
            (doc["nodes"][c["target"]["node"]]["name"], c["target"]["path"]):
            art_scene.accessor(doc, data, clip["samplers"][c["sampler"]]["output"])
            for clip in doc["animations"] for c in clip["channels"]
        }, doc, data

    def test_shapes_are_closed_and_face_outward(self):
        for mesh in (shapes.loft([[0, 0, 0, 1, 1, 2], [2, 0, 0, 1, 1, 3]]), shapes.box([0, 1, 0, 1, 0, 1], 0.1),
                     shapes.blade([[0, 0, 0, 2, 0.2], [3, 0, 1, 1, 0.1]]),
                     shapes.ring([0, 0], [[0, 1], [1, 1], [1, 0.8], [0, 0.8]])):
            for v, f in (mesh, shapes.mirror(mesh)):
                self.assertGreater(shapes.volume(v, f), 0)
                edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
                one, n = np.unique(edges, axis=0, return_counts=True)
                self.assertTrue((n == 1).all())
                self.assertEqual({tuple(e) for e in one}, {tuple(e[::-1]) for e in one})

    def test_crease_keeps_a_cube_sharp_and_a_tube_smooth(self):
        v, n, f = shapes.crease(*shapes.box([0, 1, 0, 1, 0, 1]))
        self.assertTrue(np.allclose(np.sort(np.abs(n), 1), [0, 0, 1]))
        v, n, _ = shapes.crease(*shapes.rings(
            [[(np.cos(a), np.sin(a), z) for a in np.linspace(0, 2 * np.pi, 40)[:-1]] for z in (0, 1)], cap=False))
        self.assertGreater((n[:, :2] * v[:, :2]).sum(1).min(), 0.999)

    def test_craft_parts_can_be_changed(self):
        out = self.dir / "racer.glb"
        quiet(hardsurface.main, [str(out), "--accent-color=#00AAFF", "--parts",
              json.dumps({"Spine": None, "Pod": {"shapes": [{"box": [-1, 1, -2, -1, 0, 3]}]}})])
        doc, _ = art_scene.load(out)
        names = [n["name"] for n in doc["nodes"]]
        self.assertIn("Pod", names)
        self.assertNotIn("Spine", names)
        for bad in ({"Wings": {"shapes": []}}, {"X": {"size": 1}}, {"X": {"shapes": [{"cone": 1}]}}, {"Nope": None}):
            with self.assertRaises(ValueError):
                quiet(hardsurface.main, [str(self.dir / "bad.glb"), "--parts", json.dumps(bad)])
        self.assertFalse((self.dir / "bad.glb").exists())

    def test_canyon_has_level_water_under_the_route(self):
        doc, data = art_scene.load(self.dir / "land.glb")
        node = next(n for n in doc["nodes"] if n["name"] == canyon.ROUTE)
        route = np.array(node["extras"]["route_xz_m"])
        v = art_scene.accessor(doc, data, doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
        near = np.linalg.norm(v[:, None, [0, 2]] - route[None, ::24], axis=2).min(1) < 8
        self.assertGreater(near.sum(), 20)
        self.assertEqual(float(np.abs(v[near, 1]).max()), 0)

    def test_every_banked_point_clears_the_ground(self):
        tracks, doc, data = self.tracks("fly.glb")
        craft, land = art_scene.load(self.dir / "craft.glb"), doc["meshes"][0]["primitives"][0]
        v = art_scene.accessor(doc, data, land["attributes"]["POSITION"]).astype(float)
        n = round(len(v) ** 0.5)
        x, z, h = v[:n, 0], v[::n, 2], v[:, 1].reshape(n, n)
        pts = np.vstack([p for _, p, _, _ in flight.meshes(*craft)])
        pts, lowest = pts[::7], np.inf
        for p, q in zip(tracks["Craft flight", "translation"], tracks["Craft flight", "rotation"]):
            w = Rotation.from_quat(q).apply(pts) + p
            i, j = np.searchsorted(z, w[:, 2]) - 1, np.searchsorted(x, w[:, 0]) - 1
            u, t = (w[:, 0] - x[j]) / (x[j + 1] - x[j]), (w[:, 2] - z[i]) / (z[i + 1] - z[i])
            a, b, c, d = h[i, j], h[i, j + 1], h[i + 1, j], h[i + 1, j + 1]
            ground = np.where(u + t < 1, a + u * (b - a) + t * (c - a), d + (1 - u) * (c - d) + (1 - t) * (b - d))
            lowest = min(lowest, (w[:, 1] - ground).min())
        # The tool triangulates again, so square cells can differ slightly from the stored split.
        self.assertGreater(lowest, 5.0)

    def test_flight_and_flames_loop(self):
        tracks, doc, _ = self.tracks("hot.glb")
        self.assertEqual(len(tracks), 6)
        for (_, path), v in tracks.items():
            same = min(np.abs(v[0] - v[-1]).max(), np.abs(v[0] + v[-1]).max())
            self.assertLess(same, 1e-5, path)
        names = [c["name"] for c in doc["cameras"]]
        self.assertEqual(names, ["Chase camera", "Cockpit camera"])

    def test_flames_fade_and_point_backward(self):
        _, doc, data = self.tracks("hot.glb")
        flame = next(m for m in doc["meshes"] if m["name"] == "Flame 1")["primitives"][0]["attributes"]
        z = art_scene.accessor(doc, data, flame["POSITION"])[:, 2]
        alpha = art_scene.accessor(doc, data, flame["COLOR_0"])[:, 3]
        self.assertGreaterEqual(z.min(), 0)
        self.assertLess(alpha[z > z.max() * 0.99].max(), 1e-6)
        self.assertGreater(alpha[z < 1e-6].min(), 0.02)

    def test_flames_fit_an_ordinary_part(self):
        out = self.dir / "pod.glb"
        quiet(hardsurface.main, [str(out), "--preset=none", "--parts",
              json.dumps({"Pod": {"shapes": [{"loft": [[0, 2, 1, 1, 1, 2], [4, 2, 1, 1, 1, 2]]}]}})])
        with self.assertRaises(ValueError):
            quiet(plume.main, [str(out), str(self.dir / "none.glb")])
        quiet(plume.main, [str(out), str(self.dir / "pod-hot.glb"), "--part=Pod"])
        doc, _ = art_scene.load(self.dir / "pod-hot.glb")
        self.assertTrue(np.allclose(next(n for n in doc["nodes"] if n["name"] == "Thrust Pod")["translation"], [2, 1, 4]))

    def test_obstacles_stop_the_flight(self):
        with self.assertRaisesRegex(ValueError, "closer than clearance"):
            quiet(flight.main, [str(self.dir / "land.glb"), str(self.dir / "no.glb"), "--fps=30",
                                f"--craft={self.dir / 'craft.glb'}", "--clearance=35", "--altitude=60"])

    def test_remake_changes_a_flame_and_rebuilds_the_rest(self):
        craft = self.dir / "craft.glb"
        with self.assertRaisesRegex(ValueError, "--input craft"):
            remake.remake(self.dir / "hot.glb", self.dir / "a.glb")
        same = remake.remake(self.dir / "hot.glb", self.dir / "b.glb", inputs=[f"craft={craft}"])
        self.assertTrue(same["identical"])
        result = remake.remake(self.dir / "hot.glb", self.dir / "c.glb", ["plume.length=20"], [f"craft={craft}"])
        self.assertEqual(result["changed"], {"plume.length": [12.0, 20.0]})
        quiet(hardsurface.main, [str(self.dir / "p.glb"), "--parts", '{"Spine":null,"Hull":{"roughness":0.3}}'])
        result = remake.remake(self.dir / "p.glb", self.dir / "p2.glb", ["parts.Hull.roughness=0.5"])
        self.assertEqual(result["changed"], {"hardsurface.parts.Hull.roughness": [0.3, 0.5]})

    def test_sky_sun_matches_its_reported_direction(self):
        info = quiet(space_sky.main, [str(self.dir / "s.hdr"), "--width=512", f"--flight={self.dir / 'hot.glb'}"])
        sky = read_hdr(self.dir / "s.hdr")
        i, j = np.unravel_index(sky.sum(2).argmax(), sky.shape[:2])
        lon, lat = ((j + 0.5) / 512 - 0.5) * 2 * np.pi, (0.5 - (i + 0.5) / 256) * np.pi
        ray = [np.cos(lat) * np.cos(lon), np.sin(lat), np.cos(lat) * np.sin(lon)]
        self.assertGreater(np.dot(ray, info["sun_direction"]), np.cos(np.radians(2)))

    def test_sky_aims_the_planet_for_the_chosen_viewer(self):
        flown = f"--flight={self.dir / 'hot.glb'}"
        default, export, gltf = (
            quiet(space_sky.main, [str(self.dir / f"{name}.hdr"), "--width=256", flown, *more])
            for name, more in (("default", []), ("export", ["--viewer=export"]), ("gltf", ["--viewer=gltf"])))
        self.assertEqual((self.dir / "default.hdr").read_bytes(), (self.dir / "export.hdr").read_bytes())
        # In the file's own axes, the planet stands 13 degrees beside the heading at the highest point.
        spots = flight_audio.track(self.dir / "hot.glb")[1]
        i = int(spots[:, 1].argmax())
        way = spots[(i + 1) % len(spots)] - spots[i - 1]
        heading = np.degrees(np.arctan2(way[2], way[0]))
        self.assertAlmostEqual((gltf["planet_azimuth"] - heading) % 360, 13, delta=0.1)
        # Export Viewer's quarter turn takes file (x, z) to world (z, -x). The sun turns with the planet.
        x, y, z = gltf["sun_direction"]
        np.testing.assert_allclose(default["sun_direction"], [z, y, -x], atol=1e-4)

    def test_sound_loops_and_marks_the_arches(self):
        info = quiet(flight_audio.main, [str(self.dir / "hot.glb"), str(self.dir / "f.wav")])
        rate, x = wavfile.read(self.dir / "f.wav")
        self.assertEqual((rate, x.shape), (48000, (768000, 2)))
        self.assertEqual(len(info["arch_passes_s"]), 3)
        self.assertLess(info["loop_step"], 5 * info["usual_step"])


if __name__ == "__main__":
    unittest.main()
