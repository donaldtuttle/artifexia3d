"""Chain the product tools as commands, then change earlier steps through the stored recipe."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts"))
import art_scene as scene
import assemble, audio_motion, flythrough, motion, ocean, product, product_lighting
import recipe, remake, studio, turntable

HANDLE = '{"Handle":{"kind":"knob","height_mm":15,"diameter_mm":18,"rotate_deg":[0,0,-90]}}'
CASE = "--kind case --height-mm 50 --width-mm 112 --lid-mm 9".split()


class Workflow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.count = 0

    def fresh(self):
        self.count += 1
        return self.dir / f"{self.count}.glb"

    def run_tool(self, module, *args):
        out, text, errors = self.fresh(), io.StringIO(), io.StringIO()
        before = [args[0]] if args and isinstance(args[0], Path) else []
        rest = args[len(before) :]
        if module is studio:
            before, rest = [rest[0]], rest[1:]
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(errors):
            try:
                module.main([*map(str, [*before, out, *rest])])
            except SystemExit:
                raise ValueError(errors.getvalue().split("error: ")[-1]) from None
        self.result = json.loads(text.getvalue() or "{}")
        self.assertEqual(self.result.get("output", str(out)), str(out))
        return out

    def case(self):
        return self.run_tool(product, *CASE)

    def fitted(self, relations="lid sits on body, handle centered on the right"):
        return self.run_tool(assemble, self.case(), "--relations", relations, "--parts", HANDLE)

    def box(self, path, name):
        doc, data = scene.load(path)
        return np.array(scene.bounds(doc, data, scene.resolve(doc, name))) * 1000

    def rebuild(self, path, *changes, **more):
        out = self.fresh()
        return out, remake.remake(path, out, changes, **more)

    def scripts(self, path):
        return [s["script"] for s in recipe.read(scene.load(path)[0])["steps"]]

    def test_early_change_moves_everything_after_it(self):
        path = self.run_tool(motion, self.fitted(), *"--kind hinge --part Lid --angle 75".split())
        path = self.run_tool(product_lighting, path)
        path = self.run_tool(turntable, path, "--duration", 5)
        same, result = self.rebuild(path)
        self.assertTrue(result["identical"])
        self.assertEqual(path.read_bytes(), same.read_bytes())
        out, result = self.rebuild(
            path, "product.width_mm=164", "angle=98", "product_lighting.preset=outdoor"
        )
        self.assertEqual(
            result["changed"],
            {
                "product.width_mm": [112, 164],
                "motion.angle": [75, 98],
                "product_lighting.preset": ["three-point", "outdoor"],
            },
        )
        body, lid, handle = [self.box(out, name) for name in ("Body", "Lid", "Handle")]
        self.assertAlmostEqual(body[1, 0], 82, places=4)
        self.assertAlmostEqual(body[1, 1], lid[0, 1], places=4)
        self.assertAlmostEqual(handle[0, 0], 82, places=4)
        np.testing.assert_allclose(handle.mean(0)[1:], body.mean(0)[1:], atol=1e-5)
        doc = scene.load(out)[0]
        # The turntable added last is still there.
        self.assertEqual([a["name"] for a in doc["animations"]], ["Hinge", "Turntable"])
        self.assertEqual(doc["extensions"][product_lighting.EXT]["lights"][0]["type"], "directional")

    def test_one_part_can_change(self):
        path = self.fitted()
        out, result = self.rebuild(path, "assemble.parts.Handle.height_mm=24")
        self.assertEqual(result["changed"], {"assemble.parts.Handle.height_mm": [15, 24]})
        self.assertAlmostEqual(np.ptp(self.box(out, "Handle"), axis=0)[0], 24, places=5)
        out, result = self.rebuild(path, "parts.Handle.rotate-deg=0,0,90", "parts.Handle.flutes=0")
        self.assertEqual(
            result["changed"],
            {
                "assemble.parts.Handle.rotate_deg": [[0, 0, -90], [0, 0, 90]],
                "assemble.parts.Handle.flutes": [None, 0],
            },
        )
        for change, message in {
            "parts.Handle.neck_mm=20": "neck_mm has no effect on a knob",
            "parts.Handle.wobble=1": "no setting named wobble",
            "parts.Handle.height_mm=tall": "cannot be 'tall'",
            "parts.Grip.height_mm=9": "no part named Grip",
            "parts.Handle=9": "no part",
            "relations.Handle.height_mm=9": "no setting",
        }.items():
            with self.subTest(change), self.assertRaisesRegex(ValueError, message):
                self.rebuild(path, change)

    def test_listing_names_every_step_and_only_what_matters(self):
        path = self.run_tool(motion, self.fitted(), *"--kind press --part Handle --axis=-x".split())
        steps = remake.remake(path)["steps"]
        self.assertEqual([s["script"] for s in steps], ["product", "assemble", "motion"])
        self.assertEqual(steps[1]["settings"]["parts"]["value"], json.loads(HANDLE))
        case, move = steps[0]["settings"], steps[2]["settings"]
        self.assertNotIn("neck_mm", case)
        self.assertNotIn("diameter_mm", case)
        self.assertIn("case", case["kind"]["choices"])
        self.assertEqual(move["axis"]["value"], "-x")
        self.assertNotIn("angle", move)
        for step in steps:
            for name, info in step["settings"].items():
                self.assertTrue(info.get("help"), name)
        for change in ("product.neck_mm=30", "motion.angle=20"):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "no effect"):
                self.rebuild(path, change)

    def test_tools_continue_the_older_scripts(self):
        ridge = self.run_tool(studio, "fractal", "--size", 32, "--seed", 7)
        flight = self.run_tool(flythrough, ridge, "--duration", 2)
        out, result = self.rebuild(flight, "studio.seed=8")
        self.assertEqual(result["changed"], {"studio.seed": [7, 8]})
        direct = self.run_tool(flythrough, self.run_tool(studio, "fractal", "--size", 32, "--seed", 8), "--duration", 2)
        self.assertEqual(out.read_bytes(), direct.read_bytes())
        sea = self.run_tool(ocean, "--size", 32)
        sea = self.run_tool(motion, sea, "--kind", "knob", "--part", "Float_Ring")
        self.assertEqual(self.scripts(sea), ["ocean", "motion"])
        self.assertTrue(self.rebuild(sea)[1]["identical"])

    def foreign(self):
        """A model from another app, with its own notes, a clip-free scene and an odd-sized buffer."""
        doc, data = scene.load(self.case())
        doc["asset"] = dict(version="2.0", generator="Another app", extras=dict(author="me"))
        doc["buffers"][0]["byteLength"] -= 2  # Padding does not have to be counted.
        path = self.dir / "product.glb"
        turntable.write_glb(path, doc, data)
        return path

    def test_imported_model_is_not_needed_again(self):
        for module, options, change, before, after in [
            (assemble, [], "gap_mm=2", 0, 2),
            (turntable, [], "duration=6", 4, 6),
        ]:
            with self.subTest(module.__name__):
                source = self.foreign()
                path = self.run_tool(module, source, *options)
                source.unlink()
                step = remake.remake(path)["steps"][0]
                self.assertEqual(step["inputs"], {"input": {"name": "product.glb", "stored_in_glb": True}})
                self.assertTrue(self.rebuild(path)[1]["identical"])
                out, result = self.rebuild(path, change)
                name = f"{module.__name__}.{change.split('=')[0]}"
                self.assertEqual(result["changed"], {name: [before, after]})
                self.assertEqual(scene.load(out)[0]["asset"]["extras"]["author"], "me")
                # The new file is as complete as the old one.
                self.assertTrue(self.rebuild(out)[1]["identical"])

    def test_imported_model_can_be_replaced(self):
        path = self.run_tool(assemble, self.foreign(), "--gap-mm", 3)
        other = self.run_tool(product, "--kind", "jar")
        out, result = self.rebuild(path, inputs=[f"input={other}"])
        self.assertEqual(result["changed"], {"assemble.input": ["product.glb", other.name]})
        # A model with its own recipe brings that along.
        self.assertEqual(self.scripts(out), ["product", "assemble"])

    def test_original_of_a_version_1_3_turntable_is_not_a_change(self):
        # Version 1.3.0 identified an imported model by its whole file and kept no copy.
        path = self.foreign()
        doc, data = scene.load(self.run_tool(turntable, path))
        steps = recipe.read(doc)["steps"]
        steps[0]["inputs"]["input"] = recipe.note(path)
        recipe.stamp(doc, data, steps)
        old = self.fresh()
        turntable.write_glb(old, doc, data)
        with self.assertRaisesRegex(ValueError, f"made from {path.name}"):
            self.rebuild(old)
        out, result = self.rebuild(old, inputs=[str(path)])
        self.assertEqual((result["changed"], result["identical"]), ({}, True))
        self.assertTrue(self.rebuild(out)[1]["identical"])  # The new file needs no original.
        doc, data = scene.load(path)
        doc["asset"]["generator"] = "A third app"
        other = self.fresh()
        turntable.write_glb(other, doc, data)
        _, result = self.rebuild(old, inputs=[str(other)])
        self.assertEqual(result["changed"], {"turntable.input": [path.name, other.name]})

    def test_missing_recipe_is_reported(self):
        # glTF allows any value in extras, so some files have no place for a recipe.
        plain = self.foreign()
        for note in ("made by hand", ["a"], None):
            doc, data = scene.load(plain)
            doc["asset"]["extras"] = note
            path = self.fresh()
            turntable.write_glb(path, doc, data)
            for module, args in ((turntable, []), (motion, ["--part", "Lid"])):
                with self.subTest(note=note, module=module.__name__):
                    out = self.run_tool(module, path, *args)
                    self.assertRegex(self.result["warnings"][0], "keep the original")
                    self.assertEqual(scene.load(out)[0]["asset"]["extras"], note)
                    self.run_tool(module, plain, *args)
                    self.assertNotIn("warnings", self.result)
        spun, out = self.run_tool(turntable, plain), self.fresh()
        with self.assertRaisesRegex(ValueError, "asset.extras"):
            remake.remake(spun, out, inputs=[str(path)])
        self.assertFalse(out.exists())

    def test_later_edits_are_not_lost(self):
        doc, data = scene.load(self.fitted())
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = [1, 0, 0, 1]
        edited = self.dir / "edited.glb"
        turntable.write_glb(edited, doc, data)
        with self.assertRaisesRegex(ValueError, "edited"):
            self.rebuild(edited, "width_mm=130")
        # Work added to the edited file keeps the edit, because the model itself is stored.
        path = self.run_tool(motion, edited, "--part", "Lid")
        self.assertEqual(self.scripts(path), ["motion"])
        out, _ = self.rebuild(path, "angle=40")
        color = scene.load(out)[0]["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
        self.assertEqual(color, [1, 0, 0, 1])

    def recording(self, name, pitch):
        t = np.arange(8000) / 8000
        wavfile.write(self.dir / name, 8000, (np.sin(t * 2 * np.pi * pitch) * np.sin(t * 9) ** 2 * 30000).astype("<i2"))
        return self.dir / name

    def test_recording_in_a_later_step(self):
        take, other = self.recording("take1.wav", 60), self.recording("take2.wav", 180)
        path = self.run_tool(audio_motion, self.fitted(), "--wav", take, "--kick", "Lid", "--bass", "Handle")
        take.unlink()
        inputs = remake.remake(path)["steps"][2]["inputs"]
        self.assertEqual(inputs, {"wav": {"name": "take1.wav", "stored_in_glb": True}})
        self.assertNotIn(str(self.dir).encode(), path.read_bytes())
        self.assertTrue(self.rebuild(path)[1]["identical"])
        _, result = self.rebuild(path, "bass_mm=6", "product.width_mm=130")
        self.assertEqual(len(result["changed"]), 2)
        for text in (f"wav={other}", f"audio_motion.wav={other}", f"3.wav={other}", str(other)):
            with self.subTest(text):
                _, result = self.rebuild(path, inputs=[text])
                self.assertEqual(result["changed"], {"audio_motion.wav": ["take1.wav", "take2.wav"]})
        with self.assertRaisesRegex(ValueError, "no effect"):
            self.rebuild(path, "hats_mm=6")

    def test_lighting_units_orientation(self):
        for rig in ("three-point", "outdoor", "rim"):
            path = self.run_tool(
                product_lighting, self.case(), "--preset", rig, "--target-mm", "0,30,-3", "--azimuth", -46, "--lux", 800
            )
            doc, _ = scene.load(path)
            target = np.array([0, 0.03, -0.003])
            lights = doc["extensions"][product_lighting.EXT]["lights"]
            self.assertEqual(len(lights), 3)
            for i, n in enumerate(doc["nodes"]):
                if "camera" not in n and "extensions" not in n:
                    continue
                m = scene.world_matrix(doc, i)
                v = m[:3, 3] - target
                np.testing.assert_allclose(m[:3, 2], v / np.linalg.norm(v), atol=1e-7)
                if "extensions" in n and n["extensions"][product_lighting.EXT]["light"] == 0:
                    key = lights[0]
                    lux = key["intensity"] / (1 if rig == "outdoor" else v @ v)
                    self.assertAlmostEqual(lux, 800.0)

    def test_fitted_camera_keeps_moving_parts_in_frame(self):
        opened = self.run_tool(motion, self.fitted(), *"--kind hinge --part Lid --angle 100".split())
        for elevation in (-30, 24, 70):
            doc, data = scene.load(self.run_tool(product_lighting, opened, "--elevation", elevation))
            view = np.linalg.inv(scene.world_matrix(doc, scene.resolve(doc, "Product camera 1")))
            slope = np.tan(doc["cameras"][0]["perspective"]["yfov"] / 2)
            track = doc["animations"][0]
            lid = track["channels"][0]["target"]["node"]
            turns = scene.accessor(doc, data, track["samplers"][0]["output"])
            for turn in turns[::10]:
                doc["nodes"][lid]["rotation"] = turn.tolist()
                lo, hi = scene.bounds(doc, data)
                corners = np.array(np.meshgrid(*zip(lo, hi))).reshape(3, -1).T
                x, y, z = (corners @ view[:3, :3].T + view[:3, 3]).T
                self.assertTrue((np.maximum(abs(x), abs(y)) < -z * slope).all())

    def test_motion_bounds_follow_gltf_interpolation(self):
        h = np.sqrt(0.5)
        # Each case gives keys, values, interpolation, path and the farthest X in the clip.
        # The part is a cube from -1 to 1. Resting, it reaches 1.
        cases = dict(
            opposite_signs=([0, 1], [[0, 0, 0, 1], [0, 0, 0, -1]], "LINEAR", "rotation", 1),
            quarter_turn=([0, 1], [[0, 0, 0, 1], [0, 0, h, -h]], "LINEAR", "rotation", 2**0.5),
            step_turn=([0, 1], [[0, 0, 0, 1], [0, 0, h, h]], "STEP", "rotation", 1),
            step_move=([0, 1, 2], [[0, 0, 0], [3, 0, 0], [0, 0, 0]], "STEP", "translation", 4),
            short_spike=(
                [0, 5.01, 5.02, 5.03, 10], [[x, 0, 0] for x in (0, 0, 7, 0, 0)], "LINEAR", "translation", 8
            ),
            # Equal values, but the tangents swing out by 4 · (1/8 + 1/8) = 1 halfway.
            curve=([0, 1], [[x, 0, 0] for x in (0, 0, 4, -4, 0, 0)], "CUBICSPLINE", "translation", 2),
        )
        corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
        for name, (keys, values, mode, path, farthest) in cases.items():
            with self.subTest(name):
                doc, data = scene.empty_scene()
                faces = [[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]]
                uv = np.zeros((8, 2))
                node = scene.add_mesh(doc, data, "Cube", corners, corners, uv, faces, [1, 1, 1])
                sampler = dict(
                    input=scene.store(doc, data, keys, "SCALAR"),
                    output=scene.store(doc, data, values, f"VEC{len(values[0])}"),
                    interpolation=mode,
                )
                channel = dict(sampler=0, target=dict(node=node, path=path))
                doc["animations"] = [dict(samplers=[sampler], channels=[channel])]
                low, high = scene.motion_bounds(doc, data)
                self.assertAlmostEqual(high[0], farthest, 5)
                product_lighting.apply(doc, data, {})

    def test_author_camera_and_world_frame(self):
        doc, data = scene.load(self.case())
        doc["cameras"] = [dict(type="perspective", perspective=dict(znear=0.001, yfov=0.8))]
        turned = [0, 2**-0.5, 0, 2**-0.5]
        scene.root(doc, dict(camera=0, name="Profile", translation=[0.3, 0.025, 0], rotation=turned))
        product_lighting.apply(doc, data, dict(camera="Profile"))
        self.assertEqual(len(doc["cameras"]), 1)
        m = scene.world_matrix(doc, scene.resolve(doc, "Key"))
        v = m[:3, 3] - [0, 0.025, 0]
        np.testing.assert_allclose(m[:3, 2], v / np.linalg.norm(v), atol=1e-7)
        self.assertGreater(m[0, 3], 0)

    def test_dependency_order_and_gap(self):
        relations = "Handle sits on Lid; Lid sits on Body"
        path = self.run_tool(assemble, self.case(), "--parts", HANDLE, "--relations", relations, "--gap-mm", 3)
        for a, b in [("Body", "Lid"), ("Lid", "Handle")]:
            self.assertAlmostEqual(self.box(path, b)[0, 1] - self.box(path, a)[1, 1], 3.0, places=4)
        with self.assertRaisesRegex(ValueError, "Circular"):
            self.run_tool(assemble, self.case(), "--relations", "Body on top of Lid, Lid sits on Body")

    def test_recipe_from_a_stranger_is_only_data(self):
        doc, data = scene.load(self.run_tool(motion, self.fitted(), "--part", "Lid"))
        bait = self.recording("bait.wav", 60)
        stored = json.dumps(doc["asset"]["extras"][recipe.KEY])

        def spoil(step, where, name, value):
            r = json.loads(stored)
            r["steps"][step].setdefault(where, {})[name] = value
            return r

        cases = dict(
            path_as_setting=spoil(2, "settings", "wav", str(bait)),
            input_as_setting=spoil(2, "settings", "input", str(bait)),
            input_in_a_later_step=spoil(2, "inputs", "input", dict(name="x.glb", sha256="0")),
            option_in_choice=spoil(0, "settings", "kind", "--output=" + str(bait)),
            option_in_flag=spoil(2, "settings", "axis", "x --wav " + str(bait)),
            parts_as_text=spoil(1, "settings", "parts", "@" + str(bait)),
            parts_with_a_path=spoil(1, "settings", "parts", {"A": {"kind": str(bait)}}),
            unknown_part_setting=spoil(1, "settings", "parts", {"A": {"kind": "knob", "wav": str(bait)}}),
        )
        for name, planted in cases.items():
            with self.subTest(name):
                doc["asset"]["extras"][recipe.KEY] = planted
                source = self.fresh()
                turntable.write_glb(source, doc, data)
                with self.assertRaises(ValueError):
                    self.rebuild(source)
        # A damaged copy of an input is never used in place of the original.
        path = self.run_tool(motion, self.foreign(), "--part", "Lid")
        doc, data = scene.load(path)
        kept = doc["asset"]["extras"][recipe.KEY]["steps"][0]["inputs"]["input"]
        for name, value in dict(length=-1, scene=[], sha256="0").items():
            with self.subTest(name):
                changed = json.loads(json.dumps(doc))
                changed["asset"]["extras"][recipe.KEY]["steps"][0]["inputs"]["input"] = {**kept, name: value}
                source = self.fresh()
                turntable.write_glb(source, changed, data)
                with self.assertRaisesRegex(ValueError, "made from product.glb"):
                    self.rebuild(source)


if __name__ == "__main__":
    unittest.main()
