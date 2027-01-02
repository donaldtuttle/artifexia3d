"""Check WAV sampling, size limits, U3M inventory and command-line errors."""

import base64
import io
import json
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zlib
from pathlib import Path
from unittest import mock

try:
    import resource
except ImportError:  # Windows
    resource = None

import numpy as np
from PIL import Image, features
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1] / "skills/artifexia3d"
sys.path.insert(0, str(ROOT / "scripts"))
import studio
from files import avif_depth
from studio import check_wav, waveform


# 4 x 4 RGB images from a real encoder. Pillow cannot write these depths.
JP2_16_BIT = (
    "AAAADGpQICANCocKAAAAFGZ0eXBqcDIgAAAAAGpwMiAAAAAtanAyaAAAABZpaGRyAAAABAAAAAQA"
    "Aw8HAAAAAAAPY29scgEAAAAAABAAAADZanAyY/9P/1EALwAAAAAABAAAAAQAAAAAAAAAAAAAAAQA"
    "AAAEAAAAAAAAAAAAAw8BAQ8BAQ8BAf9SAAwAAAABAQAEBAAB/1wABECA/2QAJQABQ3JlYXRlZCBi"
    "eSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS40/5AACgAAAAAAYQAB/5PP/DCEEYPLBOHYUiniso1y6bcT"
    "tqmNQUM/vloBIel9Mw5zaehuwP5EwBQAUmZ3IMC0fYjmw/NiEH3PwwfA/kTAEVBKZncgwLR9iObD"
    "82IQfc/DB//Z"
)
J2K_16_BIT = (
    "/0//UQAvAAAAAAAEAAAABAAAAAAAAAAAAAAABAAAAAQAAAAAAAAAAAADDwEBDwEBDwEB/1IADAAA"
    "AAEBAAQEAAH/XAAEQID/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjT/kAAK"
    "AAAAAABhAAH/k8/8MIQRg8sE4dhSKeKyjXLptxO2qY1BQz++WgEh6X0zDnNp6G7A/kTAFABSZncg"
    "wLR9iObD82IQfc/DB8D+RMARUEpmdyDAtH2I5sPzYhB9z8MH/9k="
)
AVIF_10_BIT = (
    "AAAAIGZ0eXBhdmlmAAAAAGF2aWZtaWYxbWlhZk1BMUEAAADrbWV0YQAAAAAAAAAhaGRscgAAAAAA"
    "AAAAcGljdAAAAAAAAAAAAAAAAAAAAAAOcGl0bQAAAAAAAQAAAB5pbG9jAAAAAEQAAAEAAQAAAAEA"
    "AAETAAAAKgAAAChpaW5mAAAAAAABAAAAGmluZmUCAAAAAAEAAGF2MDFDb2xvcgAAAABqaXBycAAA"
    "AEtpcGNvAAAAFGlzcGUAAAAAAAAABAAAAAQAAAAQcGl4aQAAAAADCgoKAAAADGF2MUOBIEAAAAAA"
    "E2NvbHJuY2x4AAIAAgAGgAAAABdpcG1hAAAAAAAAAAEAAQQBAoMEAAAAMm1kYXQSAAoIOAR9rAgI"
    "GkAyHBeCYwTDDDDDKAAAAPZufwriZ793ejP7sQ8o9t0="
)


# Two 128 x 64 libavif fixtures. Both the primary and gain map use two
# 64 x 64 tiles. The tone map's dimensions refer to the full grid.
AVIF_GRID_8_BIT_GAIN_10_BIT = (
    "AAAAJGZ0eXBhdmlmAAAAAGF2aWZtaWYxbWlhZk1BMUJ0bWFwAAACnG1ldGEAAAAAAAAAIWhkbHIA"
    "AAAAAAAAAHBpY3QAAAAAAAAAAAAAAAAAAAAADnBpdG0AAAAAAAEAAAByaWxvYwAAAABEAAAHAAEA"
    "AAABAAADBgAAAAgAAgAAAAEAAAM+AAAAGwADAAAAAQAAA1kAAAAbAAQAAAABAAACyAAAAD4ABQAA"
    "AAEAAAMGAAAACAAGAAAAAQAAAw4AAAAYAAcAAAABAAADJgAAABgAAADAaWluZgAAAAAABwAAABpp"
    "bmZlAgAAAAABAABncmlkQ29sb3IAAAAAGmluZmUCAAABAAIAAGF2MDFDb2xvcgAAAAAaaW5mZQIA"
    "AAEAAwAAYXYwMUNvbG9yAAAAABlpbmZlAgAAAAAEAAB0bWFwR01hcAAAAAAZaW5mZQIAAAEABQAA"
    "Z3JpZEdNYXAAAAAAGWluZmUCAAABAAYAAGF2MDFHTWFwAAAAABlpbmZlAgAAAQAHAABhdjAxR01h"
    "cAAAAAA8aXJlZgAAAAAAAAAQZGltZwABAAIAAgADAAAAEGRpbWcABAACAAEABQAAABBkaW1nAAUA"
    "AgAGAAcAAADPaXBycAAAAIlpcGNvAAAAFGlzcGUAAAAAAAAAgAAAAEAAAAAQcGl4aQAAAAADCAgI"
    "AAAAE2NvbHJuY2x4AAIAAgACgAAAABRpc3BlAAAAAAAAAEAAAABAAAAADGF2MUOBAAwAAAAAEHBp"
    "eGkAAAAAAwwMDAAAAA5waXhpAAAAAAEKAAAADGF2MUOBAFwAAAAAPmlwbWEAAAAAAAAABwABAwEC"
    "AwACBAQChQMAAwQEAoUDAAQDAQYDAAUDAQcDAAYEBAeIAwAHBAQHiAMAAAAkZ3JwbAAAABxhbHRy"
    "AAAAAAAAAAgAAAACAAAABAAAAAEAAAC0bWRhdAAAAAAAQAAAAAAAAAABAAAAAAAAAAEAAAAAAAAA"
    "AQAAAAAAAAABAAAAAQAAAAEAAAAAAAAAAQAAAAAAAAABAAAAAQCAAEASAAoGGBV//Y1AMgwXwDTR"
    "ALYZCPlEl+ASAAoGGBV//Y1AMgwXwDTRALYZCOeb9+ASAAoGGBV//YEIMg8XwAkkkkQAtNt6lobP"
    "EsASAAoGGBV//YEIMg8XwAkkkkQAtNt6hhjnEsA="
)
AVIF_GRID_10_BIT_GAIN_8_BIT = (
    "AAAAJGZ0eXBhdmlmAAAAAGF2aWZtaWYxbWlhZk1BMUJ0bWFwAAACnG1ldGEAAAAAAAAAIWhkbHIA"
    "AAAAAAAAAHBpY3QAAAAAAAAAAAAAAAAAAAAADnBpdG0AAAAAAAEAAAByaWxvYwAAAABEAAAHAAEA"
    "AAABAAADBgAAAAgAAgAAAAEAAAM+AAAAGwADAAAAAQAAA1kAAAAbAAQAAAABAAACyAAAAD4ABQAA"
    "AAEAAAMGAAAACAAGAAAAAQAAAw4AAAAYAAcAAAABAAADJgAAABgAAADAaWluZgAAAAAABwAAABpp"
    "bmZlAgAAAAABAABncmlkQ29sb3IAAAAAGmluZmUCAAABAAIAAGF2MDFDb2xvcgAAAAAaaW5mZQIA"
    "AAEAAwAAYXYwMUNvbG9yAAAAABlpbmZlAgAAAAAEAAB0bWFwR01hcAAAAAAZaW5mZQIAAAEABQAA"
    "Z3JpZEdNYXAAAAAAGWluZmUCAAABAAYAAGF2MDFHTWFwAAAAABlpbmZlAgAAAQAHAABhdjAxR01h"
    "cAAAAAA8aXJlZgAAAAAAAAAQZGltZwABAAIAAgADAAAAEGRpbWcABAACAAEABQAAABBkaW1nAAUA"
    "AgAGAAcAAADPaXBycAAAAIlpcGNvAAAAFGlzcGUAAAAAAAAAgAAAAEAAAAAQcGl4aQAAAAADCgoK"
    "AAAAE2NvbHJuY2x4AAIAAgACgAAAABRpc3BlAAAAAAAAAEAAAABAAAAADGF2MUOBAEwAAAAAEHBp"
    "eGkAAAAAAwwMDAAAAA5waXhpAAAAAAEIAAAADGF2MUOBABwAAAAAPmlwbWEAAAAAAAAABwABAwEC"
    "AwACBAQChQMAAwQEAoUDAAQDAQYDAAUDAQcDAAYEBAeIAwAHBAQHiAMAAAAkZ3JwbAAAABxhbHRy"
    "AAAAAAAAAAgAAAACAAAABAAAAAEAAAC0bWRhdAAAAAAAQAAAAAAAAAABAAAAAAAAAAEAAAAAAAAA"
    "AQAAAAAAAAABAAAAAQAAAAEAAAAAAAAAAQAAAAAAAAABAAAAAQCAAEASAAoGGBV//YVAMgwXwCSR"
    "ALYZCPtYi6ASAAoGGBV//YVAMgwXwCSRALYZCLZ6G6ASAAoGGBV//YkIMg8XwA0000QAtNt6le7r"
    "8EASAAoGGBV//YkIMg8XwA0000QAtNt6kfez2IA="
)


def riff(audio, claimed=None, channels=1, align=2, bits=16):
    """Build a WAV whose RIFF size always matches the file, whatever the chunks claim."""
    fmt = struct.pack("<IHHIIHH", 16, 1, channels, 8000, 8000 * align, align, bits)
    size = struct.pack("<I", len(audio) if claimed is None else claimed)
    body = b"WAVEfmt " + fmt + b"data" + size + audio
    return b"RIFF" + struct.pack("<I", len(body)) + body


def chunk(name, data, order="<"):
    return name + struct.pack(order + "I", len(data)) + data + bytes(len(data) % 2)


def container(form, *chunks):
    body = b"WAVE" + b"".join(chunks)
    order = ">" if form == b"RIFX" else "<"
    return form + struct.pack(order + "I", len(body)) + body


def fmt_chunk(order="<", kind=1, channels=1, align=2, bits=16, extra=b""):
    head = (kind, channels, 8000, 8000 * align, align, bits)
    return chunk(b"fmt ", struct.pack(order + "HHIIHH", *head) + extra, order)


def netpbm(magic, maxval, samples, header=b"%s\n4 4\n%d\n"):
    """Build a 4 x 4 image. P2 and P3 store text, P5 and P6 store bytes."""
    if magic in (b"P2", b"P3"):
        body = b" ".join(b"%d" % v for v in samples)
    else:
        body = np.asarray(samples, ">u2" if maxval > 255 else "u1").tobytes()
    return header % (magic, maxval) + body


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

    def assert_clean_error(self, result, *absent):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn(": error: ", result.stderr)
        for path in absent:
            self.assertFalse(path.exists() or path.is_symlink(), path.name)

    def test_wav_data_chunk_must_match_its_header(self):
        pcm = np.arange(4000, dtype="<i2").tobytes()
        ds64 = b"ds64" + struct.pack("<IQQQI", 28, 2**62, 2**62, 2**61, 0)
        huge = riff(pcm, claimed=0xFFFFFFFF)
        rf64 = b"RF64" + b"\xff" * 4 + b"WAVE" + ds64
        # SciPy would keep only the last audio chunk.
        body = riff(pcm)[8:] + b"data" + struct.pack("<I", 200) + bytes(200)
        two_chunks = b"RIFF" + struct.pack("<I", len(body)) + body
        for reason, data in [
            ("missing audio", riff(pcm[:1600], claimed=len(pcm))),
            ("stereo in a mono block", riff(pcm, channels=2, align=2)),
            ("sample wider than block", riff(pcm, align=1)),
            ("no bit depth", riff(pcm, bits=0)),
            ("oversized RF64", rf64 + huge[12:]),
            ("RF64 sizes disagree", rf64 + riff(pcm)[12:]),
            ("two audio chunks", two_chunks),
            ("half a sample", riff(pcm[:-1])),
            ("half a stereo frame", riff(pcm[:-2], channels=2, align=4)),
        ]:
            with self.subTest(reason=reason):
                (self.dir / "bad.wav").write_bytes(data)
                r = self.run_tool("studio.py", "torus", "t.glb", "--wav", "bad.wav")
                self.assert_clean_error(r, self.dir / "t.glb")

    def test_unusual_but_valid_wavs_are_still_read(self):
        pcm = np.arange(1, 4001, dtype="<i2").tobytes()
        plain = riff(pcm)
        cut_note = b"LIST" + struct.pack("<I", 99) + b"INFO"
        in_32_bits = (np.arange(1, 4001, dtype="<i4") << 16).tobytes()
        (self.dir / "a.wav").write_bytes(plain)
        expected = waveform(self.dir / "a.wav", 32)
        for reason, data in [
            ("metadata before audio", plain[:36] + b"note\x03\0\0\0abc\0" + plain[36:]),
            ("trailing bytes", plain + b"abc"),
            ("cut trailing metadata", plain + cut_note),
            ("24-bit audio in 32-bit blocks", riff(in_32_bits, align=4, bits=24)),
        ]:
            with self.subTest(reason=reason):
                (self.dir / "a.wav").write_bytes(data)
                np.testing.assert_allclose(waveform(self.dir / "a.wav", 32), expected)

    def test_valid_rf64_passes_the_header_check(self):
        # Older SciPy releases cannot read RF64, so test the check on its own.
        pcm = np.arange(4000, dtype="<i2").tobytes()
        ds64 = b"ds64" + struct.pack("<IQQQI", 28, 8080, len(pcm), 4000, 0)
        data = b"RF64" + b"\xff" * 4 + b"WAVE" + ds64
        path = self.dir / "long.wav"
        path.write_bytes(data + riff(pcm, claimed=0xFFFFFFFF)[12:])
        check_wav(path)
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            check_wav(path)

    def test_deeply_nested_u3m_gives_a_short_error(self):
        depth = 50000
        for text in ("[" * depth + "]" * depth, '{"a":' * depth + "1" + "}" * depth):
            (self.dir / "deep.u3m").write_text(text)
            self.assert_clean_error(self.run_tool("material.py", "deep.u3m"))

    def test_out_of_memory_gives_a_short_error(self):
        for module in ("maps", "material", "studio", "backplate"):
            with self.subTest(module=module):
                entry = "render" if module == "backplate" else "run"
                code = (
                    f"import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
                    f"import {module} as m\n"
                    "def fail(*a): raise MemoryError\n"
                    f"m.{entry} = fail; sys.argv = ['tool', 'a', 'b']; m.main()"
                )
                r = subprocess.run(
                    [sys.executable, "-B", "-c", code], capture_output=True, text=True
                )
                self.assert_clean_error(r)
                self.assertIn("memory", r.stderr)

    @unittest.skipUnless(resource, "needs a POSIX file size limit")
    def test_failed_writes_leave_no_partial_file(self):
        code = (
            "import resource, runpy, signal, sys\n"
            "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
            "resource.setrlimit(resource.RLIMIT_FSIZE, (20000, 20000))\n"
            f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        )
        for name, *args in [
            ("studio.py", "fractal", "x.glb"),
            ("studio.py", "torus", "x.obj"),
            ("studio.py", "studio", "x.hdr", "--size", "512"),
            ("studio.py", "noise", "x.png"),
            ("material.py", "swatch.png", "--width", "400", "--output", "x.png"),
        ]:
            with self.subTest(args=args):
                r = subprocess.run(
                    [sys.executable, "-B", "-c", code, ROOT / "scripts" / name, *args],
                    cwd=self.dir, capture_output=True, text=True,
                )  # fmt: skip
                self.assert_clean_error(r)
                self.assertEqual([p.name for p in self.dir.iterdir()], ["swatch.png"])

    def test_outputs_do_not_follow_dangling_symlinks(self):
        target = self.dir / "elsewhere"
        for link, args in [
            ("n.png", ("noise", "n.png", "--size", 64)),
            ("s.png", ("studio", "s.hdr", "--size", 64)),
        ]:
            with self.subTest(link=link):
                try:
                    (self.dir / link).symlink_to(target)
                except OSError:
                    self.skipTest("symlinks are unavailable")
                self.assert_clean_error(self.run_tool("studio.py", *args), target)
                self.assertTrue((self.dir / link).is_symlink())
        self.assertFalse((self.dir / "s.hdr").exists())

    def test_late_close_failure_leaves_neither_studio_file(self):
        # Network drives and full disks can report a write error only on close.
        real_open = Path.open
        for suffix in (".png", ".hdr"):

            class LateFailure(io.FileIO):
                def close(self):
                    if not self.closed:
                        super().close()
                        raise OSError("late write failure")

            def fake_open(path, mode="r", *args, **kwargs):
                if mode == "xb" and path.suffix == suffix:
                    return LateFailure(path, mode)
                return real_open(path, mode, *args, **kwargs)

            argv = ["studio.py", "studio", str(self.dir / "s.hdr"), "--size", "64"]
            with (
                self.subTest(suffix=suffix),
                mock.patch.object(Path, "open", fake_open),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(sys, "stderr", io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as stop:
                    studio.main()
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("late write failure", err.getvalue())
                self.assertEqual([p.name for p in self.dir.iterdir()], ["swatch.png"])

    def test_16_bit_images_are_rejected(self):
        def chunk(kind, data):
            crc = struct.pack(">I", zlib.crc32(kind + data))
            return struct.pack(">I", len(data)) + kind + data + crc

        header = struct.pack(">IIBBBBB", 8, 8, 16, 2, 0, 0, 0)
        rows = zlib.compress((b"\0" + bytes(range(48))) * 8)
        (self.dir / "rgb.png").write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", header) + chunk(b"IDAT", rows) + chunk(b"IEND", b"")
        )  # fmt: skip
        gray = Image.fromarray(np.arange(64, dtype="uint16").reshape(8, 8) * 999)
        gray.save(self.dir / "gray.png")
        gray.save(self.dir / "gray.tif")
        for name in ("rgb.png", "gray.png", "gray.tif"):
            for args in (
                ("maps.py", name, "out"),
                ("material.py", name, "--tile", "--output", "out.png"),
                ("material.py", name, "--width", 4, "--output", "out.png"),
            ):
                with self.subTest(args=args):
                    r = self.run_tool(*args)
                    self.assert_clean_error(r, self.dir / "out", self.dir / "out.png")
                    self.assertIn("8-bit", r.stderr)

    def assert_netpbm_rejected(self, data, message):
        source = self.dir / "in.ppm"
        source.write_bytes(data)
        for option in (("--width", 8), ("--tile",)):
            out = self.dir / "out.png"
            out.unlink(missing_ok=True)
            r = self.run_tool("material.py", "in.ppm", *option, "--output", out)
            self.assert_clean_error(r, out)
            self.assertRegex(r.stderr, message)
            self.assertEqual(source.read_bytes(), data)

    def test_deep_netpbm_images_are_rejected(self):
        ramp = np.arange(48) * 1361 % 65536
        comments = b"%s # 255\n4\t# wide\r4\r\n# maximum 255\n %d\n"
        for reason, data in [
            ("P6 16-bit", netpbm(b"P6", 65535, ramp)),
            ("P6 just over 8-bit", netpbm(b"P6", 256, ramp % 257)),
            ("P6 with only low values", netpbm(b"P6", 65535, ramp % 200)),
            ("P6 with comments", netpbm(b"P6", 65535, ramp, comments)),
            ("P3 16-bit", netpbm(b"P3", 65535, ramp)),
            ("P3 10-bit", netpbm(b"P3", 1023, ramp % 1024)),
            ("P5 16-bit", netpbm(b"P5", 65535, ramp[:16])),
            ("P2 10-bit", netpbm(b"P2", 1023, ramp[:16] % 1024)),
        ]:
            with self.subTest(reason=reason):
                self.assert_netpbm_rejected(data, "8-bit")

    def test_8_bit_netpbm_images_are_still_read(self):
        ramp = np.arange(48) * 5
        comments = b"%s # 65535\n4\t# wide\r4\r\n# maximum 65535\n %d\n"
        gray = np.repeat(ramp[:16], 3)
        for reason, data, expected in [
            ("P6", netpbm(b"P6", 255, ramp), ramp),
            ("P6 with comments", netpbm(b"P6", 255, ramp, comments), ramp),
            ("P6 with a low maximum", netpbm(b"P6", 51, ramp // 5), ramp),
            ("P3", netpbm(b"P3", 255, ramp), ramp),
            ("P5", netpbm(b"P5", 255, ramp[:16]), gray),
            ("P2", netpbm(b"P2", 255, ramp[:16]), gray),
            ("P4", b"P4\n4 4\n" + b"\xa0" * 4, np.tile(np.repeat([0, 255], 3), 8)),
        ]:
            with self.subTest(reason=reason):
                (self.dir / "in.ppm").write_bytes(data)
                out = self.dir / f"{reason}.png"
                r = self.run_tool("material.py", "in.ppm", "--width", 4, "--output", out)
                self.assertEqual(r.returncode, 0, r.stderr)
                with Image.open(out) as im:
                    pixels = np.asarray(im.convert("RGB")).ravel()
                np.testing.assert_array_equal(pixels, expected)

    def test_damaged_netpbm_files_give_a_short_error(self):
        for reason, data in [
            ("no size", b"P6"),
            ("no maximum", b"P6\n4 4\n"),
            ("unfinished comment", b"P6\n4 4\n# 255"),
            ("zero maximum", b"P6\n4 4\n0\n" + bytes(48)),
            ("oversized maximum", b"P6\n4 4\n65536\n" + bytes(96)),
            ("maximum is not a number", b"P6\n4 4\nabc\n" + bytes(48)),
            ("missing pixels", b"P6\n4 4\n255\n" + bytes(20)),
            ("missing 16-bit pixels", b"P6\n4 4\n65535\n" + bytes(20)),
        ]:
            with self.subTest(reason=reason):
                self.assert_netpbm_rejected(data, "material.py: error: .")

    def sgi(self, bytes_per_channel, channels=3):
        dimensions = 3 if channels > 1 else 2
        head = (474, 0, bytes_per_channel, dimensions, 4, 4, channels)
        body = bytes(range(16 * channels * bytes_per_channel))
        return struct.pack(">hBBHHHH", *head).ljust(512, b"\0") + body

    def test_deep_sgi_jpeg_2000_and_avif_images_are_rejected(self):
        cases = [
            ("a.sgi", self.sgi(2)),
            ("gray.sgi", self.sgi(2, channels=1)),
            ("a.jp2", base64.b64decode(JP2_16_BIT)),
            ("a.j2k", base64.b64decode(J2K_16_BIT)),
        ]
        if "avif" in features.modules and features.check("avif"):
            cases.append(("a.avif", base64.b64decode(AVIF_10_BIT)))
        for name, data in cases:
            (self.dir / name).write_bytes(data)
            for option in (("--width", 8), ("--tile",)):
                with self.subTest(name=name, option=option):
                    out = self.dir / "out.png"
                    out.unlink(missing_ok=True)
                    r = self.run_tool("material.py", name, *option, "--output", out)
                    self.assert_clean_error(r, out)
                    self.assertIn("8-bit", r.stderr)
                    self.assertEqual((self.dir / name).read_bytes(), data)

    def test_8_bit_sgi_jpeg_2000_and_avif_images_are_still_read(self):
        (self.dir / "a.sgi").write_bytes(self.sgi(1))
        names = ["a.sgi"]
        formats = ["jp2", "j2k"] if features.check("jpg_2000") else []
        if "avif" in features.modules and features.check("avif"):
            formats.append("avif")
        with Image.open(self.dir / "swatch.png") as im:
            for mode in ("RGB", "RGBA", "L"):
                for suffix in formats:
                    names.append(f"{mode}.{suffix}")
                    im.convert(mode).save(self.dir / names[-1])
        for name in names:
            with self.subTest(name=name):
                out = self.dir / f"{name}.png"
                r = self.run_tool("material.py", name, "--tile", "--output", out)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertTrue(out.is_file())

    def dds(self, body, dxgi=None, bits=0, masks=()):
        """Build a 4 x 4 texture: one DX10 compressed block or masked raw pixels."""
        header = struct.pack("<7I44x", 124, 0x1007, 4, 4, 0, 0, 0)
        if dxgi:
            header += struct.pack("<2I4s5I", 32, 4, b"DX10", 0, 0, 0, 0, 0)
        else:
            flags = 0x41 if len(masks) == 4 else 0x40
            padded = (*masks, 0)[:4]
            header += struct.pack("<8I", 32, flags, 0, bits, *padded)
        header += struct.pack("<5I", 0x1000, 0, 0, 0, 0)
        if dxgi:
            header += struct.pack("<5I", dxgi, 3, 0, 1, 0)
        return b"DDS " + header + body

    def test_deep_dds_textures_are_rejected(self):
        block, pixels = bytes(range(3, 19)), bytes(range(128))
        for reason, data in [
            ("BC6H unsigned", self.dds(block, dxgi=95)),
            ("BC6H signed", self.dds(block, dxgi=96)),
            (
                "10-bit color",
                self.dds(pixels[:64], bits=32,
                         masks=(0x3FF00000, 0xFFC00, 0x3FF, 0xC0000000)),
            ),
            ("16-bit color", self.dds(pixels[:64], bits=32, masks=(0xFFFF, 0xFFFF0000, 0))),
        ]:  # fmt: skip
            (self.dir / "a.dds").write_bytes(data)
            for option in (("--width", 8), ("--tile",)):
                with self.subTest(reason=reason, option=option):
                    out = self.dir / "out.png"
                    out.unlink(missing_ok=True)
                    r = self.run_tool("material.py", "a.dds", *option, "--output", out)
                    self.assert_clean_error(r, out)
                    self.assertIn("8-bit", r.stderr)
                    self.assertEqual((self.dir / "a.dds").read_bytes(), data)

    def test_8_bit_dds_textures_are_still_read(self):
        block, pixels = bytes(range(64, 80)), bytes(range(64))
        for reason, data in [
            ("BC1", self.dds(block[:8], dxgi=71)),
            ("BC4", self.dds(block[:8], dxgi=80)),
            ("BC5", self.dds(block, dxgi=83)),
            ("BC7", self.dds(block, dxgi=98)),
            ("RGBA", self.dds(pixels, dxgi=28)),
            ("BGR", self.dds(pixels[:48], bits=24, masks=(0xFF0000, 0xFF00, 0xFF))),
            ("5-6-5", self.dds(pixels[:32], bits=16, masks=(0xF800, 0x7E0, 0x1F))),
        ]:
            with self.subTest(reason=reason):
                source = self.dir / "a.dds"
                source.write_bytes(data)
                out = self.dir / f"{reason}.png"
                r = self.run_tool("material.py", source, "--width", 4, "--output", out)
                self.assertEqual(r.returncode, 0, r.stderr)
                with Image.open(source) as original, Image.open(out) as result:
                    np.testing.assert_array_equal(result, original.convert("RGBA"))

    def test_avif_depth_follows_the_primary_image(self):
        def box(kind, *parts):
            body = b"".join(parts)
            return struct.pack(">I4s", 8 + len(body), kind) + body

        def config(bits):
            if bits is None:  # A grid is described by its tiles.
                return box(b"pixi", bytes(4), b"\3\x0a\x0a\x0a")
            flags = {8: 0, 10: 0x40, 12: 0x60}[bits]
            return box(b"av1C", bytes([0x81, 0, flags, 0]))

        # Item 1 is the picture. Item 2 is an extra, such as a gain map.
        for first, second in ((8, 10), (10, 8), (12, 8), (None, 10)):
            for wide in (0, 1):
                with self.subTest(first=first, second=second, wide=wide):
                    ref = ">H" if wide else ">B"
                    links = b"".join(
                        struct.pack(">I" if wide else ">H", item)
                        + b"\1"
                        + struct.pack(ref, item)
                        for item in (1, 2)
                    )
                    ipma = box(b"ipma", bytes([wide, 0, 0, wide]), b"\0\0\0\2", links)
                    pitm = struct.pack(">I" if wide else ">H", 1)
                    props = box(b"ipco", config(first), config(second))
                    meta = box(
                        b"meta", bytes(4), box(b"pitm", bytes([wide, 0, 0, 0]), pitm),
                        box(b"iprp", props, ipma),
                    )  # fmt: skip
                    self.assertEqual(avif_depth(box(b"ftyp", b"avif") + meta), first or second)

    def test_avif_grid_uses_primary_tiles_only(self):
        cases = [(8, AVIF_GRID_8_BIT_GAIN_10_BIT), (10, AVIF_GRID_10_BIT_GAIN_8_BIT)]
        for depth, encoded in cases:
            with self.subTest(depth=depth):
                data = base64.b64decode(encoded)
                self.assertEqual(avif_depth(data), depth)
                if "avif" not in features.modules or not features.check("avif"):
                    continue
                source = self.dir / f"grid-{depth}.avif"
                source.write_bytes(data)
                out = source.with_suffix(".png")
                r = self.run_tool("material.py", source, "--width", 128, "--output", out)
                self.assertEqual(source.read_bytes(), data)
                if depth > 8:
                    self.assert_clean_error(r, out)
                    self.assertIn("8-bit", r.stderr)
                else:
                    self.assertEqual(r.returncode, 0, r.stderr)
                    with Image.open(source) as original, Image.open(out) as result:
                        np.testing.assert_array_equal(result, original.convert("RGBA"))

    def test_short_extensible_header_does_not_hide_damaged_audio(self):
        pcm = np.arange(1, 2001).astype("<i2").tobytes()
        data = chunk(b"data", pcm)
        guid = b"\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71"
        extra = struct.pack("<HHIH", 22, 16, 4, 1) + guid
        full = fmt_chunk(kind=0xFFFE, extra=extra)
        for size in (16, 18, 38, 39, 40):
            fmt = full[:4] + struct.pack("<I", size) + full[8:]
            for reason, audio in [
                ("two audio chunks", data + chunk(b"data", pcm[:200])),
                ("missing audio", b"data" + struct.pack("<I", 9000) + pcm),
            ]:
                with self.subTest(size=size, reason=reason):
                    (self.dir / "bad.wav").write_bytes(container(b"RIFF", fmt, audio))
                    out = self.dir / "t.glb"
                    out.unlink(missing_ok=True)
                    r = self.run_tool("studio.py", "torus", out, "--wav", "bad.wav")
                    self.assert_clean_error(r, out)

    def test_ds64_outside_rf64_does_not_hide_damaged_audio(self):
        for form, order in ((b"RIFF", "<"), (b"RIFX", ">")):
            pcm = np.arange(1, 2001).astype(order + "i2").tobytes()
            fmt, data = fmt_chunk(order), chunk(b"data", pcm, order)
            # A zero RIFF size would stop the check before it reaches the audio.
            ds64 = chunk(b"ds64", bytes(28), order)
            for reason, chunks in [
                ("two audio chunks", (fmt, data, chunk(b"data", pcm[:200], order))),
                ("missing audio", (fmt, b"data", struct.pack(order + "I", 9000), pcm)),
                ("half a sample", (fmt, chunk(b"data", pcm[:-1], order))),
                (
                    "half a stereo frame",
                    (fmt_chunk(order, channels=2, align=4),
                     chunk(b"data", pcm[:-2], order)),
                ),
                ("stereo in a mono block", (fmt_chunk(order, channels=2), data)),
            ]:  # fmt: skip
                with self.subTest(form=form, reason=reason):
                    errors = []
                    for extra in ((), (ds64,)):
                        wav = container(form, *extra, *chunks)
                        (self.dir / "bad.wav").write_bytes(wav)
                        out = self.dir / "t.glb"
                        out.unlink(missing_ok=True)
                        r = self.run_tool("studio.py", "torus", out, "--wav", "bad.wav")
                        self.assert_clean_error(r, out)
                        errors.append(r.stderr)
                    self.assertEqual(*errors)

    def test_ds64_outside_rf64_does_not_reject_valid_audio(self):
        path = self.dir / "a.wav"
        for form, order in ((b"RIFF", "<"), (b"RIFX", ">")):
            pcm = np.arange(1, 2001).astype(order + "i2").tobytes()
            fmt, data = fmt_chunk(order), chunk(b"data", pcm, order)
            path.write_bytes(container(form, fmt, data))
            expected = waveform(path, 32)
            for size in (0, 4, 15, 28):
                ds64 = chunk(b"ds64", b"\xff" * size, order)
                for chunks in ((ds64, fmt, data), (fmt, data, ds64)):
                    with self.subTest(form=form, size=size, first=chunks[0][:4]):
                        path.write_bytes(container(form, *chunks))
                        with warnings.catch_warnings():
                            # SciPy warns about any chunk it does not know.
                            warnings.simplefilter("ignore")
                            actual = waveform(path, 32)
                        np.testing.assert_array_equal(actual, expected)

    def test_rf64_uses_only_its_leading_ds64(self):
        # Older SciPy releases cannot read RF64, so test the check on its own.
        pcm = np.arange(2000, dtype="<i2").tobytes()
        fmt, data = fmt_chunk(), chunk(b"data", pcm)
        path = self.dir / "long.wav"

        def write(*chunks, audio=len(pcm), extra=b""):
            body = b"".join(chunks)
            sizes = struct.pack("<QQQI", 40 + len(extra) + len(body), audio, 0, 0)
            # SciPy skips no padding byte here, whatever the size.
            head = b"ds64" + struct.pack("<I", 28 + len(extra)) + sizes + extra
            path.write_bytes(b"RF64" + b"\xff" * 4 + b"WAVE" + head + body)

        stray = chunk(b"ds64", bytes(28))
        for extra in (b"", b"x", bytes(12)):
            with self.subTest(extra=len(extra)):
                write(fmt, stray, data, extra=extra)
                check_wav(path)
                write(fmt, stray, data, data, extra=extra)
                with self.assertRaisesRegex(ValueError, "more than one"):
                    check_wav(path)
                write(fmt, stray, data, audio=9000, extra=extra)
                with self.assertRaisesRegex(ValueError, "Truncated"):
                    check_wav(path)

    def test_common_wav_encodings_give_the_same_envelope(self):
        ints = np.arange(1, 2001, dtype="<i4") * 8
        path = self.dir / "a.wav"
        plain = ints.astype("<i2").tobytes()
        path.write_bytes(container(b"RIFF", fmt_chunk(), chunk(b"data", plain)))
        expected = waveform(path, 32)
        packed = (ints << 8).astype("<i4").view("u1").reshape(-1, 4)[:, :3].tobytes()
        guid = b"\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71"
        extensible = struct.pack("<HHIH", 22, 16, 4, 1) + guid
        for reason, form, fmt, audio in [
            ("float", b"RIFF", fmt_chunk(kind=3, align=4, bits=32),
             (ints / 32768).astype("<f4").tobytes()),
            ("stereo", b"RIFF", fmt_chunk(channels=2, align=4),
             np.stack([ints, -ints], 1).astype("<i2").tobytes()),
            ("packed 24-bit", b"RIFF", fmt_chunk(align=3, bits=24), packed),
            ("extensible", b"RIFF", fmt_chunk(kind=0xFFFE, extra=extensible), plain),
            ("big-endian", b"RIFX", fmt_chunk(">"), ints.astype(">i2").tobytes()),
        ]:  # fmt: skip
            with self.subTest(reason=reason):
                order = ">" if form == b"RIFX" else "<"
                path.write_bytes(container(form, fmt, chunk(b"data", audio, order)))
                np.testing.assert_allclose(waveform(path, 32), expected, rtol=1e-6)
        path.write_bytes(container(b"RIFF", fmt_chunk(kind=2), chunk(b"data", plain)))
        with self.assertRaisesRegex(ValueError, "ADPCM"):
            waveform(path, 32)

    def test_unsupported_dds_gives_a_short_error(self):
        # Pillow raises NotImplementedError for these. Each tool must report it cleanly.
        renamed = self.dds(bytes(128), dxgi=10)
        fourcc = bytearray(self.dds(bytes(16), dxgi=95))
        fourcc[84:88] = b"ABCD"
        for name, data in [
            ("dx10.dds", self.dds(bytes(128), dxgi=10)),
            ("fourcc.dds", bytes(fourcc)),
            ("renamed.png", renamed),
        ]:
            (self.dir / name).write_bytes(data)
            cases = [
                ("material.py", name, "--tile", "--output", "out.png"),
                ("maps.py", name, "out"),
                ("backplate.py", name, "out"),
            ]
            for args in cases:
                with self.subTest(file=name, tool=args[0]):
                    out = self.dir / args[-1]
                    if out.is_dir():
                        shutil.rmtree(out)
                    out.unlink(missing_ok=True)
                    r = self.run_tool(*args)
                    self.assert_clean_error(r, out)
                    self.assertIn("Unsupported image format", r.stderr)
                    self.assertEqual((self.dir / name).read_bytes(), data)

    def test_output_extensions_ignore_case(self):
        for args in [
            ("studio.py", "noise", self.dir / "a.PNG", "--size", "64"),
            ("studio.py", "studio", self.dir / "b.HDR", "--size", "64"),
            ("material.py", "swatch.png", "--width", "32", "--output", self.dir / "c.PNG"),
        ]:
            r = self.run_tool(*args)
            self.assertEqual(r.returncode, 0, r.stderr)
        for name in ("a.PNG", "b.HDR", "b.png", "c.PNG"):
            self.assertTrue((self.dir / name).is_file(), name)

    def test_documented_commands_use_absolute_paths(self):
        # Relative outputs would land inside the installed skill directory.
        media = re.compile(r"\.(png|jpe?g|hdr|glb|obj|wav|u3m|json)$")
        for doc in ROOT.rglob("*.md"):
            for line in re.findall(r"^python3 .*scripts/.*$", doc.read_text("utf-8"), re.M):
                _, flag, script, *args = shlex.split(line)
                self.assertEqual(flag, "-B", line)
                paths = [a for a in args if media.search(a)]
                if script.endswith(("maps.py", "backplate.py")):
                    paths += args[:2]
                self.assertTrue(paths, line)
                for path in paths:
                    self.assertTrue(path.startswith("/"), line)


if __name__ == "__main__":
    unittest.main()
