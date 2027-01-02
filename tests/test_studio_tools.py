"""Custom routes, masks, scattering, follow cameras, finishes and production variants."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from test_flight_tools import QUICK, quiet
import art_scene
import canyon
import finish
import flight
import flight_audio
import follow_camera
import hardsurface
import motion
import product
import remake
import scatter
import turntable
import variants

LOOP = [[520, -60], [430, 250], [180, 330], [60, 560], [-260, 520], [-330, 260], [-600, 120], [-520, -220],
        [-240, -260], [-120, -520], [200, -540], [300, -300]]


class StudioTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.dir = Path(cls.tmp.name)
        (d / "route.json").write_text(json.dumps(dict(points=LOOP)))
        quiet(canyon.main, [str(d / "land.glb"), *QUICK, f"--route={d / 'route.json'}", "--arches=0.3", f"--masks={d / 'masks'}"])
        quiet(hardsurface.main, [str(d / "craft.glb")])
        quiet(flight.main, [str(d / "land.glb"), str(d / "fly.glb"), f"--craft={d / 'craft.glb'}", "--fps=24", "--altitude=30"])
        quiet(product.main, [str(d / "jar.glb"), "--kind=jar"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, name):
        return art_scene.load(self.dir / name)

    def node(self, doc, name):
        return next(n for n in doc["nodes"] if n.get("name") == name)

    def track(self, name, part):
        doc, data = self.load(name)
        i = art_scene.resolve(doc, part)
        return {c["target"]["path"]: art_scene.accessor(doc, data, clip["samplers"][c["sampler"]]["output"]).astype(float)
                for clip in doc["animations"] for c in clip["channels"] if c["target"]["node"] == i}

    # Routes and masks

    def test_river_follows_the_drawn_route(self):
        doc, data = self.load("land.glb")
        line = np.array(self.node(doc, canyon.ROUTE)["extras"]["route_xz_m"])
        self.assertLess(cKDTree(line).query(LOOP)[0].max(), 5)
        v = next(v for name, v, _, _ in flight.meshes(doc, data) if name == "Canyon")
        wet = cKDTree(line).query(v[:, [0, 2]])[0] < 10
        self.assertGreater(wet.sum(), 50)
        self.assertLess(v[wet, 1].max(), 0.02)

    def test_masks_add_up_and_match_the_land(self):
        d = self.dir / "masks"
        m = {k: np.asarray(Image.open(d / f"{k}.png")).astype(int) for k in ("rock", "dust", "snow", "water")}
        total = sum(m.values())
        self.assertTrue((abs(total - 255) <= 2).all())
        height = np.asarray(Image.open(d / "height.png"))
        self.assertEqual(height.dtype, np.uint16)
        self.assertLess(height[m["water"] == 255].max(), 5)  # of 65535
        self.assertGreater(height[m["snow"] > 200].mean(), height[m["dust"] > 200].mean())
        with self.assertRaisesRegex(ValueError, "new folder for --masks"):
            quiet(canyon.main, [str(self.dir / "x.glb"), *QUICK, f"--masks={d}"])

    def test_bad_routes_are_explained(self):
        for route, message in (({"points": LOOP[:3]}, "at least 4"), ({"points": [[1, 2], [1, 2], [3, 4], [5, 6]]}, "differ"),
                               ({"points": [[0, 0], [0, 9], [9, "a"], [9, 0]]}, "route points"), ({"line": LOOP}, "points")):
            with self.assertRaisesRegex(ValueError, message):
                quiet(canyon.main, [str(self.dir / "x.glb"), *QUICK, "--route=" + json.dumps(route)])

    def test_flight_takes_a_route_with_heights_and_keeps_its_clearance(self):
        points = [[x * 0.8, 60 + 40 * (i % 2), z * 0.8] for i, (x, z) in enumerate(LOOP)]
        quiet(flight.main, [str(self.dir / "land.glb"), str(self.dir / "high.glb"), f"--craft={self.dir / 'craft.glb'}",
                            "--fps=24", "--clearance=5", "--route=" + json.dumps(dict(points=points))])
        p = self.track("high.glb", flight.CRAFT)["translation"]
        self.assertLess(cKDTree(p[:, [0, 2]]).query(np.array(points)[:, [0, 2]])[0].max(), 25)
        self.assertGreater(np.ptp(p[:, 1]), 20)
        doc, _ = self.load("high.glb")
        self.assertGreaterEqual(self.node(doc, flight.CRAFT)["extras"]["flight"]["lowest_part_above_ground_m"], 4.9)

    def test_sound_uses_the_events_of_the_flight(self):
        doc, _ = self.load("fly.glb")
        events = doc["animations"][0]["extras"]["events"]
        self.assertEqual([e["name"] for e in events if e["kind"] == "pass"], ["Arch 1"])
        self.assertEqual(events, sorted(events, key=lambda e: e["at_s"]))
        found = quiet(flight_audio.main, [str(self.dir / "fly.glb"), str(self.dir / "fly.wav"), "--music=0"])
        self.assertAlmostEqual(found["arch_passes_s"][0], next(e["at_s"] for e in events if e["kind"] == "pass"), 2)

    # Scatter

    def test_scatter_obeys_every_rule(self):
        zones = {"keep_out": [[430, 250, 150]]}
        quiet(scatter.main, [str(self.dir / "land.glb"), str(self.dir / "rocks.glb"), "--ground=Canyon", "--count=150", "--spacing-m=9",
                             "--route-gap-m=40", "--route-reach-m=160", "--slope-max=25", "--height-max=90", "--sink=0", "--upright=1",
                             "--zones=" + json.dumps(zones), "--name=Rocks"])
        doc, data = self.load("rocks.glb")
        kids = [doc["nodes"][i] for i in self.node(doc, "Rocks")["children"]]
        p = np.array([n["translation"] for n in kids])
        self.assertGreater(len(p), 60)
        self.assertEqual(self.node(doc, "Rocks")["extras"]["scatter"]["placed"], len(p))
        flat, line = p[:, [0, 2]], np.array(self.node(doc, canyon.ROUTE)["extras"]["route_xz_m"])
        far = cKDTree(line).query(flat)[0]
        self.assertTrue(((far >= 39) & (far <= 161)).all())
        self.assertGreater(np.hypot(*(flat - zones["keep_out"][0][:2]).T).min(), 150)
        self.assertGreater(cKDTree(flat).query(flat, k=2)[0][:, 1].min(), 9)
        self.assertLess(p[:, 1].max(), 90)
        self.assertLessEqual(len({n["mesh"] for n in kids}), 6)  # Copies share their meshes.

    def test_scatter_copies_an_item_and_sinks_it(self):
        quiet(scatter.main, [str(self.dir / "land.glb"), str(self.dir / "jars.glb"), "--ground=Canyon", "--count=12", "--size-m=5",
                             "--variety=0", "--slope-max=12", "--upright=1", f"--item={self.dir / 'jar.glb'}", "--name=Jars"])
        doc, data = self.load("jars.glb")
        for i in self.node(doc, "Jars")["children"]:
            lo, hi = art_scene.bounds(doc, data, i)
            self.assertAlmostEqual((hi - lo).max(), 5, 1)
        meshes = [n["mesh"] for n in doc["nodes"] if n.get("name") == "Body"]
        self.assertEqual((len(meshes), len(set(meshes))), (12, 1))
        with self.assertRaisesRegex(ValueError, "flat enough|free ground"):
            quiet(scatter.main, [str(self.dir / "land.glb"), str(self.dir / "x.glb"), "--height-min=5000"])

    # Cameras

    def test_camera_follows_a_moving_part_and_loops(self):
        quiet(follow_camera.main, [str(self.dir / "fly.glb"), str(self.dir / "cam.glb"), f"--target={flight.CRAFT}", "--fps=24",
                                   "--distance=2", "--lag=0.2", "--bank=0.5", "--shake=0.003", "--clearance=1", "--name=Side"])
        cam, craft = self.track("cam.glb", "Side"), self.track("cam.glb", flight.CRAFT)
        self.assertTrue(np.allclose(cam["translation"][0], cam["translation"][-1], atol=1e-3))
        n = min(len(cam["translation"]), len(craft["translation"]))
        gap = np.linalg.norm(cam["translation"][:n] - craft["translation"][:n], axis=1)
        self.assertLess(gap.max() / gap.min(), 2.5)
        look = Rotation.from_quat(cam["rotation"][:n]).apply([0, 0, -1])
        aim = craft["translation"][:n] - cam["translation"][:n]
        angle = np.degrees(np.arccos((look * aim).sum(1) / np.linalg.norm(aim, axis=1)))
        self.assertLess(angle.max(), 12)
        doc, _ = self.load("cam.glb")
        self.assertEqual(len(doc["animations"]), 1)  # One clip, so players keep both in step.

    def test_camera_follows_parents_and_still_parts(self):
        d = self.dir
        quiet(turntable.main, [str(d / "jar.glb"), str(d / "spin.glb"), "--duration=2"])
        quiet(follow_camera.main, [str(d / "spin.glb"), str(d / "spincam.glb"), "--target=Lid", "--view=part", "--lag=0", "--fps=24"])
        cam = self.track("spincam.glb", "Follow camera")["translation"]
        angle = np.unwrap(np.arctan2(cam[:, 2], cam[:, 0]))
        self.assertAlmostEqual(abs(angle[-1] - angle[0]), 2 * np.pi, 1)  # The lid turns with its parent, so the camera circles.
        quiet(follow_camera.main, [str(d / "jar.glb"), str(d / "still.glb"), "--target=Lid", "--view=world"])
        doc, _ = self.load("still.glb")
        self.assertNotIn("animations", doc)
        with self.assertRaisesRegex(ValueError, "passes"):
            quiet(follow_camera.main, [str(d / "jar.glb"), str(d / "x.glb"), "--target=Lid", "--view=world", "--height=-0.2",
                                       "--distance=0.5", "--clearance=0.05"])

    # Finishes and variants

    def test_finish_changes_only_what_it_names(self):
        quiet(finish.main, [str(self.dir / "jar.glb"), str(self.dir / "glass.glb"),
                            '--materials={"body": {"color": "#FF0000", "roughness": 0.1, "transmission": 0.9, "ior": 1.5, "opacity": 0.5},'
                            ' "Brass": {"color": "#C9A35B", "metallic": 1}}', '--parts={"Lid": "Brass"}'])
        old, old_data = self.load("jar.glb")
        doc, data = self.load("glass.glb")
        look = {m["name"]: m for m in doc["materials"]}
        self.assertEqual(look["Body"]["pbrMetallicRoughness"]["baseColorFactor"], [1, 0, 0, 0.5])
        self.assertEqual(look["Body"]["alphaMode"], "BLEND")
        self.assertEqual(look["Body"]["extensions"]["KHR_materials_transmission"], {"transmissionFactor": 0.9})
        self.assertEqual(look["Lid"], {m["name"]: m for m in old["materials"]}["Lid"])
        lid = doc["meshes"][self.node(doc, "Lid")["mesh"]]["primitives"][0]
        self.assertEqual(doc["materials"][lid["material"]]["name"], "Brass")
        self.assertEqual(bytes(data[: len(old_data)]), bytes(old_data))  # Geometry is untouched.
        self.assertEqual(sorted(doc["extensionsUsed"]), ["KHR_materials_ior", "KHR_materials_transmission"])

    def test_finish_splits_a_shared_mesh(self):
        doc, data = self.load("jar.glb")
        art_scene.root(doc, dict(name="Twin", mesh=self.node(doc, "Body")["mesh"], translation=[1, 0, 0]))
        finish.apply(doc, data, dict(materials={"Ink": {"color": "#101020"}}, parts={"Twin": "Ink"}))
        used = {n: doc["materials"][doc["meshes"][self.node(doc, n)["mesh"]]["primitives"][0]["material"]]["name"] for n in ("Body", "Twin")}
        self.assertEqual(used, {"Body": "Body", "Twin": "Ink"})

    def test_finish_mistakes(self):
        for args, message in ((['--materials={"Gold": {"metallic": 1}}'], "no material named Gold"),
                              (['--materials={"Gold": {"color": "#C9A35B"}}'], "No visible part uses Gold"),
                              (['--materials={"Body": {"shine": 1}}'], "can set"), (['--materials={"Body": {"roughness": 7}}'], "between"),
                              (['--materials={"Body": {"color": "red"}}'], "color such as"), (['--parts={"Lid": "Nope"}'], "expected one material"),
                              (['--parts={"Nope": "Body"}'], "Expected one active node"), ([], "at least one")):
            with self.assertRaisesRegex(ValueError, message):
                quiet(finish.main, [str(self.dir / "jar.glb"), str(self.dir / "x.glb"), *args])

    def test_variants_build_once_and_record_checksums(self):
        plan = dict(schema=variants.SCHEMA, cameras={}, products=dict(jar=dict(file="jar.glb", variants={
            "red": dict(materials=dict(Body=dict(color="#AA2211"))), "plain": {}})))
        (self.dir / "plan.json").write_text(json.dumps(plan))
        made = quiet(variants.main, [str(self.dir / "plan.json"), str(self.dir / "ready.json")])["made"]
        self.assertEqual(made, ["jar-red.glb"])
        ready = json.loads((self.dir / "ready.json").read_text())
        red, plain = (ready["products"]["jar"]["variants"][k] for k in ("red", "plain"))
        self.assertEqual(red["sha256"], variants.digest(self.dir / "jar-red.glb"))
        self.assertEqual(plain["sha256"], ready["products"]["jar"]["sha256"])
        self.assertEqual(ready["cameras"], {})
        # A second run keeps finished files, and never replaces an unknown one.
        self.assertEqual(quiet(variants.main, [str(self.dir / "ready.json"), str(self.dir / "again.json")])["made"], [])
        with self.assertRaises(SystemExit) as stop:
            variants.main([str(self.dir / "plan.json"), str(self.dir / "other.json")])
        self.assertIn("may differ", str(stop.exception))
        ready["products"]["jar"]["sha256"] = "0" * 64
        (self.dir / "bad.json").write_text(json.dumps(ready))
        with self.assertRaises(SystemExit) as stop:
            variants.main([str(self.dir / "bad.json"), str(self.dir / "other.json")])
        self.assertIn("not the file", str(stop.exception))

    def test_a_changed_finish_or_base_is_never_kept(self):
        d = self.dir / "launch"
        d.mkdir()
        (d / "jar.glb").write_bytes((self.dir / "jar.glb").read_bytes())
        plan = dict(schema=variants.SCHEMA, products=dict(jar=dict(file="jar.glb", variants=dict(
            launch=dict(materials=dict(Body=dict(color="#FF0000")))))))
        (d / "plan.json").write_text(json.dumps(plan))
        quiet(variants.main, [str(d / "plan.json"), str(d / "ready.json")])
        ready = json.loads((d / "ready.json").read_text())
        launch = ready["products"]["jar"]["variants"]["launch"]
        self.assertEqual(launch["baked"]["base"], variants.digest(d / "jar.glb"))

        def refused(text, name):
            (d / "edited.json").write_text(text)
            with self.assertRaises(SystemExit) as stop:
                variants.main([str(d / "edited.json"), str(d / name)])
            self.assertFalse((d / name).exists())
            return str(stop.exception)

        launch["materials"]["Body"]["color"] = "#0000FF"
        before = variants.digest(d / "jar-launch.glb")
        self.assertIn("built for another finish", refused(json.dumps(ready), "a.json"))
        self.assertEqual(variants.digest(d / "jar-launch.glb"), before)
        self.assertIn("same name twice", refused(json.dumps(ready).replace('"color"', '"color": "#00FF00", "color"'), "b.json"))
        # Moved away, the finish is built again and its record follows.
        (d / "jar-launch.glb").rename(d / "old.glb")
        (d / "edited.json").write_text(json.dumps(ready))
        self.assertEqual(quiet(variants.main, [str(d / "edited.json"), str(d / "new.json")])["made"], ["jar-launch.glb"])
        new = json.loads((d / "new.json").read_text())["products"]["jar"]["variants"]["launch"]
        self.assertNotEqual(new["baked"]["look"], json.loads((d / "ready.json").read_text())["products"]["jar"]["variants"]["launch"]["baked"]["look"])
        doc, _ = self.load("launch/jar-launch.glb")
        body = next(m for m in doc["materials"] if m["name"] == "Body")["pbrMetallicRoughness"]["baseColorFactor"]
        self.assertEqual(body[:3], [0, 0, 1])

    # Rebuilding

    def test_remake_repeats_and_changes_the_new_steps(self):
        d = self.dir
        quiet(scatter.main, [str(d / "jar.glb"), str(d / "a.glb"), "--ground=Body", "--count=5", "--size-m=0.01", "--slope-max=90", "--name=Grit"])
        quiet(finish.main, [str(d / "a.glb"), str(d / "b.glb"), '--materials={"Body": {"color": "#224466", "roughness": 0.3}}'])
        quiet(follow_camera.main, [str(d / "b.glb"), str(d / "c.glb"), "--target=Lid", "--view=world"])
        self.assertTrue(remake.remake(d / "c.glb", d / "same.glb")["identical"])
        found = remake.remake(d / "c.glb", d / "new.glb", ["finish.materials.Body.roughness=0.9", "follow_camera.fov=25",
                                                           "scatter.count=3"])
        self.assertEqual(len(found["changed"]), 3)
        doc, _ = self.load("new.glb")
        self.assertEqual(next(m for m in doc["materials"] if m["name"] == "Body")["pbrMetallicRoughness"]["roughnessFactor"], 0.9)
        self.assertEqual(len(self.node(doc, "Grit")["children"]), 3)

    def test_a_recipe_cannot_name_a_file(self):
        doc, data = self.load("land.glb")
        secret = self.dir / "private.json"
        secret.write_text(json.dumps(dict(points=LOOP)))
        steps = art_scene.recipe.read(doc)["steps"]
        self.assertEqual(steps[0]["settings"]["route"], dict(points=LOOP))  # The route travels inside the GLB.
        steps[0]["settings"]["route"] = str(secret)
        art_scene.save(doc, data, self.dir / "trap.glb", steps)
        with self.assertRaisesRegex(ValueError, "damaged setting"):
            remake.remake(self.dir / "trap.glb", self.dir / "y.glb")


if __name__ == "__main__":
    unittest.main()
