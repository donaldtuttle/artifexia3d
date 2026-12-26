"""Check WAV sampling, size limits, U3M inventory and command-line errors."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1] / "skills/artifexia3d"
sys.path.insert(0, str(ROOT / "scripts"))
from studio import waveform


class TestTools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        noise = np.random.default_rng(0).integers(0, 255, (64, 96, 3), "uint8")
        Image.fromarray(noise).save(self.dir / "swatch.png")

    def run_tool(self, name, *args):
        return subprocess.run(
            [sys.executable, "-B", ROOT / "scripts" / name, *map(str, args)],
            cwd=self.dir,
            capture_output=True,
            text=True,
        )

    def wave(self, samples, n=256):
        path = self.dir / "sound.wav"
        wavfile.write(path, 44100, samples)
        return waveform(path, n)

    def test_waveform_finds_a_short_click_in_a_long_recording(self):
        n, count = 256, 44100 * 60
        for segment in (20, 101, 200):
            v = np.zeros(count, "int16")
            v[segment * count // n + 3000] = -30000
            self.assertEqual(int(self.wave(v, n).argmax()), segment)

    def test_waveform_respects_exact_segment_boundaries(self):
        # Segment 11 of 33 starts exactly one third of the way through.
        for frame, expected in [(14699, 10), (14700, 11)]:
            v = np.zeros(44100, "int16")
            v[frame] = -32768
            self.assertEqual(int(self.wave(v, 33).argmax()), expected)

    def test_damaged_wav_does_not_export_a_torus(self):
        source = self.dir / "bad.wav"
        wavfile.write(source, 8000, np.arange(120, dtype="int16"))
        pcm = source.read_bytes()
        for reason, data in [
            ("short data", pcm[:-32]),
            ("no channels", pcm[:22] + bytes(2) + pcm[24:]),
            ("no chunks", b"RIFF" + (4).to_bytes(4, "little") + b"WAVE"),
        ]:
            with self.subTest(reason=reason):
                source.write_bytes(data)
                dest = self.dir / f"{reason}.glb"
                result = self.run_tool("studio.py", "torus", dest, "--wav", source)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(dest.exists())

    def test_waveform_keeps_opposite_phase_stereo(self):
        v = (20000 * np.sin(np.arange(44100) / 9)).astype("int16")
        np.testing.assert_allclose(
            self.wave(np.stack([v, -v], 1)), self.wave(v), atol=1e-3
        )

    def test_waveform_accepts_short_silent_and_unsigned_audio(self):
        self.assertTrue(np.isfinite(self.wave(np.array([5, 900, -300], "int16"))).all())
        for silence in (np.zeros(999, "int16"), np.full(999, 128, "uint8")):
            np.testing.assert_array_equal(self.wave(silence), 0)

    def test_smallest_swatch_exports_at_full_sampling(self):
        r = self.run_tool(
            "maps.py", "swatch.png", "out", "--glb", "pbr",
            "--width-mm", 0.01, "--steps", 512,
        )  # fmt: skip
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.dir / "out/swatch.glb").is_file())

    def test_thin_swatches_keep_nonzero_preview_dimensions(self):
        for i, size in enumerate([(1024, 1), (1, 1024)]):
            with self.subTest(size=size):
                Image.new("RGB", size).save(self.dir / "strip.png")
                dest = self.dir / f"strip{i}"
                result = self.run_tool("maps.py", "strip.png", dest, "--wrap")
                self.assertEqual(result.returncode, 0, result.stderr)
                with Image.open(dest / "repeat.png") as repeat:
                    self.assertEqual(repeat.size, tuple(max(2, d) for d in size))

    def test_failed_map_export_leaves_nothing_behind(self):
        code = (
            "import sys, maps\n"
            "def fail(*a): raise ValueError('simulated failure')\n"
            "maps.export = fail\n"
            "sys.argv = ['maps.py', 'swatch.png', 'out', '--glb', 'pbr']\n"
            "maps.main()\n"
        )
        r = subprocess.run(
            [sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r})\n{code}"],
            cwd=self.dir, capture_output=True, text=True,
        )  # fmt: skip
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("simulated failure", r.stderr)
        self.assertEqual([p.name for p in self.dir.iterdir()], ["swatch.png"])

    def test_u3m_reports_every_texture_path(self):
        paths = ["a.png", "b.tga", "c.webp", "d.ktx2", "no_extension"]
        Image.new("L", (4, 4)).save(self.dir / "a.png")
        front = {str(i): {"image": {"path": p}} for i, p in enumerate(paths)}
        (self.dir / "x.u3m").write_text(json.dumps({"material": {"front": front}}))
        r = self.run_tool("material.py", "x.u3m")
        self.assertEqual(r.returncode, 0, r.stderr)
        expected = {p: "missing" for p in paths} | {"a.png": "present"}
        self.assertEqual(json.loads(r.stdout)["textures"], expected)

    def test_u3m_unsafe_references_do_not_hide_other_textures(self):
        unsafe = ["../outside.png", "https://example.org/a", "bad\x00path"]
        refs = [{"path": name} for name in unsafe + ["local.ktx2"]]
        (self.dir / "tex.u3m").write_text(json.dumps({"back": {"images": refs}}))
        r = self.run_tool("material.py", "tex.u3m")
        self.assertEqual(r.returncode, 0, r.stderr)
        expected = dict.fromkeys(unsafe, "external or unsafe")
        expected["local.ktx2"] = "missing"
        self.assertEqual(json.loads(r.stdout)["textures"], expected)

    def test_bad_input_gives_a_short_error(self):
        (self.dir / "bad.png").write_bytes(b"nope")
        (self.dir / "bad.wav").write_bytes(b"nope")
        wavfile.write(self.dir / "cut.wav", 8000, np.zeros(99, "int16"))
        cut = (self.dir / "cut.wav").read_bytes()
        (self.dir / "cut.wav").write_bytes(cut[:30])
        (self.dir / "bad.u3m").write_text("{oops")
        for i, doc in enumerate(
            ("[]", '{"material": 3}', '{"material": {"front": "x"}}')
        ):
            (self.dir / f"odd{i}.u3m").write_text(doc)
        (self.dir / "used").mkdir()
        for args in (
            ("maps.py", "bad.png", "o"),
            ("maps.py", "none.png", "o"),
            ("maps.py", "swatch.png", "used"),
            ("material.py", "bad.u3m"),
            ("material.py", "odd0.u3m"),
            ("material.py", "odd1.u3m"),
            ("material.py", "odd2.u3m"),
            ("material.py", "bad.png", "--tile", "--output", "t.png"),
            ("material.py", "swatch.png", "--tile", "--output", "swatch.png"),
            ("studio.py", "torus", "t.glb", "--wav", "bad.wav"),
            ("studio.py", "torus", "t.glb", "--wav", "cut.wav"),
            ("studio.py", "torus", "t.stl"),
            ("studio.py", "noise", "n.png", "--seed", -1),
            ("studio.py", "fractal", "f.glb", "--phase", "nan"),
        ):
            with self.subTest(args=args):
                r = self.run_tool(*args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertIn(": error: ", r.stderr)

    def test_documented_relief_examples_do_not_apply_height_twice(self):
        for doc in [*ROOT.rglob("*.md"), ROOT.parents[1] / "README.md"]:
            for line in re.findall(
                r"^python3 .*--relief-mm.*$", doc.read_text("utf-8"), re.M
            ):
                self.assertIn("--strength 0", line, doc.name)


if __name__ == "__main__":
    unittest.main()
