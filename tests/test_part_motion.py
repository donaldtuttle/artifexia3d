"""Numerical checks on exported clips, including replay without access to the WAV."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

from test_ocean import load
import art_scene
import audio_motion
import motion
import remake


def parts():
    doc, data = art_scene.empty_scene()
    for j, name in enumerate(("Body", "Lid", "Button")):
        positions = np.array([[-1, 0, -1], [0, 0, 1], [1, 0, -1]]) * 0.01
        i = art_scene.add_mesh(
            doc,
            data,
            name,
            positions,
            np.tile([0.0, 1.0, 0.0], (3, 1)),
            np.array([[0, 0], [0.5, 1], [1, 0]]),
            np.array([[0, 1, 2]]),
            [0.2, 0.4, 0.7],
        )
        doc["nodes"][i]["translation"] = [0.0, j * 0.01, 0.0]
    return doc, data


class PartMotion(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.doc, self.data = parts()

    def tracks(self):
        path = self.folder / "animated.glb"
        art_scene.save(self.doc, self.data, path)
        doc, read = load(path)
        clip = doc["animations"][-1]
        result = {}
        for channel in clip["channels"]:
            sample = clip["samplers"][channel["sampler"]]
            times = read(sample["input"])
            self.assertTrue(np.all(np.diff(times) > 0))
            self.assertEqual(times[0], 0)
            target = channel["target"]
            index = target["node"]
            result[index] = target["path"], times, read(sample["output"])
        return result

    def test_hinge_pivot_preserved(self):
        before = copy.deepcopy(self.doc["nodes"])
        motion.apply(self.doc, self.data, dict(part="Lid", pivot_mm="0,10,-10"))
        self.assertEqual(self.doc["nodes"][:3], before)
        ((i, (path, times, q)),) = self.tracks().items()
        self.assertEqual(path, "rotation")
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(q[-1], q[0])
        pivot = self.doc["nodes"][i]["translation"]
        edge = np.array([0, 0.01, 0.01])
        peak = Rotation.from_quat(q[len(times) // 2])
        np.testing.assert_allclose(peak.apply(edge - pivot) + pivot, [0, 0.03, -0.01], atol=1e-7)

    def test_knob_keeps_preexisting_clip(self):
        doc, data = self.doc, self.data
        motion.apply(doc, data, dict(kind="press", part="Button"))
        old = copy.deepcopy(doc["animations"][0])
        motion.apply(doc, data, dict(kind="knob", part="Body", angle=180))
        self.assertEqual(doc["animations"][0], old)
        ((_, times, q),) = self.tracks().values()
        np.testing.assert_allclose(q[len(times) // 2], [0, 1, 0, 0], atol=1e-6)

    def test_world_rotation_with_reflection(self):
        doc = self.doc
        doc["nodes"].append(dict(name="Mirror", scale=[-2.0, 2.0, 2.0], children=[2]))
        doc["scenes"][0]["nodes"] = [0, 1, 3]
        motion.apply(doc, self.data, dict(kind="knob", part="Button", angle=90))
        ((_, times, q),) = self.tracks().values()
        # The handedness of a rotation reverses inside a mirrored branch.
        vector = Rotation.from_quat(q[len(times) // 2]).apply([0, 0, 1])
        np.testing.assert_allclose(vector * [-2, 2, 2], [2, 0, 0], atol=1e-6)

    def test_press_under_parent(self):
        doc = self.doc
        doc["nodes"].append(
            dict(
                name="Group",
                children=[2],
                scale=[2.0, 1.0, 3.0],
                rotation=Rotation.from_euler("z", 90, degrees=True).as_quat().tolist(),
            )
        )
        doc["scenes"][0]["nodes"] = [0, 1, 3]
        motion.apply(doc, self.data, dict(kind="press", part="Button", travel_mm=6))
        ((_, times, offsets),) = self.tracks().values()
        np.testing.assert_allclose(offsets[len(times) // 2], [-0.003, 0, 0], atol=1e-7)
        np.testing.assert_array_equal(offsets[-1], [0, 0, 0])

    def test_explosion(self):
        motion.apply(self.doc, self.data, dict(kind="exploded", travel_mm=25))
        tracks = self.tracks()
        self.assertEqual(len(tracks), 3)
        peaks = [values[len(values) // 2] for path, _, values in tracks.values()]
        np.testing.assert_allclose(peaks, [[0, -0.025, 0], [0, 0, 0], [0, 0.025, 0]], atol=1e-7)

    def test_invalid_inputs(self):
        for extra in [
            dict(axis="xx"),
            dict(pivot_mm="1,2"),
            dict(angle=float("inf")),
            dict(kind="exploded", part="Lid,Lid"),
            dict(fps=0),
            dict(kind="bogus"),
        ]:
            with self.assertRaises(ValueError):
                motion.apply(*parts(), dict({"part": "Lid"}, **extra))

    def test_wav_bands_and_replay(self):
        # Independent measurement bursts and a phase-inverted second channel.
        rate = 24000
        x = np.zeros(rate * 2)
        for j, freq in enumerate((60, 180, 6100)):
            at = j * rate // 2 + rate // 8
            t = np.arange(rate // 4) / rate
            x[at : at + len(t)] = np.hanning(len(t)) * np.sin(2 * np.pi * freq * t)
        wav = self.folder / "source.wav"
        wavfile.write(wav, rate, np.column_stack((x, -x)).astype("float32"))
        settings = dict(wav=str(wav), kick="Body", bass="Lid", hats="Button", fps=60)
        audio_motion.apply(self.doc, self.data, settings)
        tracks = self.tracks()
        self.assertEqual(len(tracks), 3)
        for j, (_, times, values) in enumerate(tracks.values()):
            self.assertEqual(times[-1], 2)
            self.assertAlmostEqual(values[:, 1].max(), (0.004, 0.003, 0.002)[j])
            self.assertLess(abs(times[values[:, 1].argmax()] - (0.25 + 0.5 * j)), 0.1)

    def test_partial_last_audio_frame_and_gain_change_without_the_recording(self):
        wav = self.folder / "burst.wav"
        x = np.zeros(1001, dtype="<i2")
        x[533] = 20000
        wavfile.write(wav, 8000, x)
        path, made, new = [self.folder / name for name in ("original.glb", "made.glb", "new.glb")]
        art_scene.save(self.doc, self.data, path)
        audio_motion.main([str(path), str(made), "--wav", str(wav), "--hats", "Lid"])
        wav.unlink()
        path.unlink()
        self.assertTrue(remake.remake(made, self.folder / "same.glb")["identical"])
        result = remake.remake(made, new, ["hats_mm=-10"])
        self.assertEqual(result["changed"], {"audio_motion.hats_mm": [2, -10]})
        self.doc, self.data = art_scene.load(new)
        ((_, times, values),) = self.tracks().values()
        np.testing.assert_allclose(times, [0, 1 / 30, 2 / 30, 3 / 30, 1001 / 8000])
        self.assertAlmostEqual(values[:, 1].min(), -0.01)

    def test_silence_and_replay_bounds(self):
        wav = self.folder / "silence.wav"
        wavfile.write(wav, 8000, np.full(800, 128, "uint8"))
        s = dict(wav=str(wav), hats="Button")
        audio_motion.apply(self.doc, self.data, s)
        self.assertFalse(any(s["analysis"]["hats"]))
        for bad in (-1.0, float("nan"), 2.0):
            s["analysis"]["hats"][0] = bad
            with self.assertRaises(ValueError):
                audio_motion.apply(*parts(), s)
        with self.assertRaises(ValueError):
            audio_motion.apply(*parts(), dict(wav=str(wav), kick="Lid", bass="Lid"))
