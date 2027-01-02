"""A baked finish stays tied to its model and its recipe. From the independent review of RC3, blocker 6.

Names with "control" pass on RC3 as well.
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from test_flight_tools import quiet
import product
import variants


class FinishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name, width in (("old", "82"), ("new", "158")):
            quiet(product.main, [str(self.dir / f"{name}.glb"), "--kind", "case", "--height-mm", "70", "--width-mm", width, "--corner-mm", "9"])
        shutil.copyfile(self.dir / "old.glb", self.dir / "case.glb")
        coral = dict(materials=dict(Body=dict(color="#E45938", roughness=.28)))
        self.write("plan", dict(schema=variants.SCHEMA, products=dict(case=dict(file="case.glb", variants=dict(coral=coral, plain={})))))
        self.assertEqual(self.build("plan", "ready"), ["case-coral.glb"])

    def write(self, name, data):
        (self.dir / f"{name}.json").write_text(json.dumps(data))

    def read(self, name="ready"):
        data = json.loads((self.dir / f"{name}.json").read_text())
        return data, data["products"]["case"]["variants"]["coral"]

    def build(self, source, target):
        return quiet(variants.main, [str(self.dir / f"{source}.json"), str(self.dir / f"{target}.json")])["made"]

    def refused(self, source, reason):
        before = variants.digest(self.dir / "case-coral.glb")
        with self.assertRaises(SystemExit, msg="it went on with a file that was built for something else") as stop:
            variants.main([str(self.dir / f"{source}.json"), str(self.dir / "other.json")])
        self.assertIn(reason, str(stop.exception))
        self.assertFalse((self.dir / "other.json").exists())
        self.assertEqual(variants.digest(self.dir / "case-coral.glb"), before)

    def width(self, name):
        raw = (self.dir / name).read_bytes()
        doc = json.loads(raw[20:20 + int.from_bytes(raw[12:16], "little")])
        parts = [p for m in doc["meshes"] for p in m["primitives"]]
        return round(max(doc["accessors"][p["attributes"]["POSITION"]]["max"][0] for p in parts) * 2000)

    def test_b6_a_cleared_finish_is_still_a_built_file(self):
        for empty in ({"materials": {}}, {"materials": None}):
            data, coral = self.read()
            coral.update(empty)
            self.write("edited", data)
            self.refused("edited", "built with one")

    def test_b6_control_a_replaced_master_is_refused_and_rebuilt(self):
        shutil.copyfile(self.dir / "new.glb", self.dir / "case.glb")
        self.assertEqual((self.width("case.glb"), self.width("case-coral.glb")), (158, 82))
        self.refused("ready", "is not the file this production was made with")
        self.refused("plan", "may differ")
        (self.dir / "case-coral.glb").rename(self.dir / "old-coral.glb")
        self.assertEqual(self.build("plan", "updated"), ["case-coral.glb"])
        self.assertEqual(self.width("case-coral.glb"), 158)
        data, coral = self.read("updated")
        self.assertEqual(coral["baked"]["base"], variants.digest(self.dir / "case.glb"))

    def test_b6_control_changed_roughness_is_refused_and_unchanged_files_stay(self):
        self.assertEqual(self.build("ready", "again"), [])
        data, coral = self.read()
        coral["materials"]["Body"]["roughness"] = .89
        self.write("edited", data)
        self.refused("edited", "built for another finish")

    def test_b6_control_a_file_of_its_own_stays(self):
        data, coral = self.read()
        del coral["materials"], coral["baked"]   # kept on purpose, as a model of its own
        self.write("own", data)
        self.assertEqual(self.build("own", "again"), [])


if __name__ == "__main__":
    unittest.main()
