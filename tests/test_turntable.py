"""Check that a turntable spins once, closes its loop and leaves the source data alone."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_ocean import SCRIPTS, load


class TestTurntable(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.still = self.dir / "still.glb"
        self.run_tool("studio.py", "torus", self.still, "--size", 32)

    def run_tool(self, script, *args, code=0):
        command = [sys.executable, "-B", SCRIPTS / script, *map(str, args)]
        r = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(r.returncode, code, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        return r

    def spin(self, *args):
        out = self.dir / "spin.glb"
        info = json.loads(self.run_tool("turntable.py", self.still, out, *args).stdout)
        return info, *load(out)

    def test_one_closed_turn_at_each_frame_rate(self):
        before, read_before = load(self.still)
        for fps in (15, 30, 60):
            info, doc, read = self.spin("--duration", 2, "--fps", fps)
            (self.dir / "spin.glb").unlink()
            self.assertEqual(info["frames"], 2 * fps)
            for i in range(len(before["accessors"])):
                np.testing.assert_array_equal(read(i), read_before(i))
            (clip,) = doc["animations"]
            (sampler,), (channel,) = clip["samplers"], clip["channels"]
            (root,) = doc["scenes"][doc["scene"]]["nodes"]
            self.assertEqual(channel["target"], {"node": root, "path": "rotation"})
            times, turn = read(sampler["input"]), read(sampler["output"])
            np.testing.assert_allclose(times, np.arange(2 * fps + 1) / fps, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(turn, axis=1), 1, atol=1e-6)
            # Opposite quaternions are the same pose, so a full turn ends where it began.
            np.testing.assert_allclose(turn[-1], -turn[0], atol=1e-6)
            step = 2 * np.degrees(np.arccos((turn[1:] * turn[:-1]).sum(1).clip(-1, 1)))
            np.testing.assert_allclose(step, 180 / fps, atol=0.1)

    def test_pivot_stays_still(self):
        _, doc, _ = self.spin("--pivot", 2, -3)
        (root,) = doc["scenes"][doc["scene"]]["nodes"]
        (child,) = doc["nodes"][root]["children"]
        self.assertEqual(doc["nodes"][root]["translation"], [2, 0, -3])
        self.assertEqual(doc["nodes"][child]["translation"], [-2, 0, 3])
        self.assertEqual(doc["nodes"][child]["children"], load(self.still)[0]["scenes"][0]["nodes"])

    def test_existing_clips_are_kept(self):
        self.run_tool("ocean.py", self.dir / "sea.glb", "--size", 96)
        self.still = self.dir / "sea.glb"
        _, doc, _ = self.spin()
        self.assertEqual(doc["animations"][:-1], load(self.still)[0]["animations"])
        self.assertEqual(doc["animations"][-1]["name"], "Turntable")

    def write_scene_variant(self, doc):
        raw = self.still.read_bytes()
        start = 20 + struct.unpack_from("<I", raw, 12)[0]
        text = json.dumps(doc).encode()
        text += b" " * (-len(text) % 4)
        body = struct.pack("<I4s", len(text), b"JSON") + text + raw[start:]
        source = self.dir / "scenes.glb"
        source.write_bytes(raw[:8] + struct.pack("<I", 12 + len(body)) + body)
        return source

    def test_shared_or_missing_roots_fail_cleanly(self):
        doc, _ = load(self.still)
        del doc["scene"]
        out = self.dir / "bad.glb"
        for scenes, message in (
            ([{"nodes": [0]}, {"nodes": [0]}], "share root nodes"),
            ([{}, {"nodes": [0]}], "no root nodes"),
            (None, "no scene"),
        ):
            with self.subTest(scenes=scenes):
                if scenes is None:
                    del doc["scenes"]
                else:
                    doc["scenes"] = scenes
                source = self.write_scene_variant(doc)
                r = self.run_tool("turntable.py", source, out, code=2)
                self.assertIn(message, r.stderr)
                self.assertFalse(out.exists())

    def test_only_active_scene_turns(self):
        doc, _ = load(self.still)
        doc["scene"] = 1
        doc["scenes"].append({"nodes": [len(doc["nodes"])]})
        doc["nodes"].append({"mesh": 0})
        self.still = self.write_scene_variant(doc)
        _, result, _ = self.spin()
        self.assertEqual(result["scene"], 1)
        self.assertEqual(result["scenes"][0], doc["scenes"][0])
        self.assertEqual(result["scenes"][1]["nodes"], [len(doc["nodes"])])
        self.assertEqual(result["nodes"][-1]["children"], doc["scenes"][1]["nodes"])

    def test_bad_input_fails_cleanly(self):
        raw = self.still.read_bytes()
        size = struct.unpack_from("<I", raw, 12)[0]
        (self.dir / "text.glb").write_text("not a model")
        (self.dir / "cut.glb").write_bytes(raw[:-8])
        (self.dir / "nobin.glb").write_bytes(
            struct.pack("<4sII", b"glTF", 2, 20 + size) + raw[12 : 20 + size]
        )
        out = self.dir / "bad.glb"
        for name in ("text.glb", "cut.glb", "nobin.glb", "missing.glb"):
            r = self.run_tool("turntable.py", self.dir / name, out, code=2)
            self.assertIn(": error: ", r.stderr)
        for args in (["--fps", 0], ["--duration", 0.01], ["--duration", "nan"], ["--pivot", "inf", 0]):
            self.run_tool("turntable.py", self.still, out, *args, code=2)
        self.run_tool("turntable.py", self.still, self.still, code=2)
        self.assertFalse(out.exists())
        self.assertEqual(self.still.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
