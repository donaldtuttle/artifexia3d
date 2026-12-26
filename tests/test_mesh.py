"""Check the normal map and tangent frame that a GLB reader actually receives."""

import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts")
)
from maps import normal, png
from mesh import export, swatch


def read_swatch(path):
    """Read the exporter's tightly packed float attributes and bound normal PNG."""
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc, data = json.loads(raw[20 : 20 + size]), raw[28 + size :]
    prim = doc["meshes"][0]["primitives"][0]
    material = doc["materials"][prim["material"]]

    def view(index):
        info = doc["bufferViews"][index]
        start = info.get("byteOffset", 0)
        return data[start : start + info["byteLength"]]

    attrs = {}
    for name, index in prim["attributes"].items():
        acc = doc["accessors"][index]
        buf = view(acc["bufferView"])
        values = np.frombuffer(buf, "<f4", offset=acc.get("byteOffset", 0))
        attrs[name] = values.reshape(acc["count"], -1)

    if "normalTexture" not in material:
        return attrs, None
    texture = doc["textures"][material["normalTexture"]["index"]]
    image = doc["images"][texture["source"]]
    with Image.open(io.BytesIO(view(image["bufferView"]))) as im:
        return attrs, np.asarray(im.convert("RGB"))


class TestMesh(unittest.TestCase):
    def test_normal_map_matches_displaced_relief(self):
        # Two different, off-center bumps make a UV flip or axis swap visible.
        n = 97
        v, u = np.mgrid[:n, :n] / (n - 1)
        h = 0.95 * np.exp(-((u - 0.32) ** 2 / 0.013 + (v - 0.37) ** 2 / 0.025))
        h += 0.6 * np.exp(-((u - 0.68) ** 2 / 0.021 + (v - 0.6) ** 2 / 0.01))
        flat = png(np.zeros((n, n, 3)))
        maps = {"height": png(h), "base_color": flat, "orm": flat}
        width, strength = 0.1, 9
        maps["normal"] = png(normal(h, "balanced", strength, "mirror"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flat.glb"
            export(path, swatch(maps, 0, width, n - 1), maps)
            attrs, image = read_swatch(path)
            raised = Path(tmp) / "raised.glb"
            relief = width * strength / (n - 1)
            export(raised, swatch(maps, relief, width, n - 1), maps)
            displaced, _ = read_swatch(raised)

        # Apply the embedded map to the flat surface so relief is counted once.
        self.assertIsNotNone(image)
        uv = attrs["TEXCOORD_0"]
        rows, cols = image.shape[:2]
        x, y = np.rint(uv * [cols - 1, rows - 1]).astype(int).T
        tex = image[y, x] / 127.5 - 1
        normals = attrs["NORMAL"]
        tangent = attrs["TANGENT"][:, :3]
        bitangent = np.cross(normals, tangent) * attrs["TANGENT"][:, 3:]
        mapped = tex[:, :1] * tangent + tex[:, 1:2] * bitangent + tex[:, 2:] * normals
        for axis in (0, 1):
            match = np.corrcoef(mapped[:, axis], displaced["NORMAL"][:, axis])[0, 1]
            self.assertGreater(match, 0.9, f"Inverted relief on axis {axis}")

        for mesh in (attrs, displaced):
            t = mesh["TANGENT"]
            np.testing.assert_array_equal(t[:, 3], 1)
            np.testing.assert_allclose(np.linalg.norm(t[:, :3], axis=1), 1, atol=1e-6)
            dot = np.sum(t[:, :3] * mesh["NORMAL"], axis=1)
            np.testing.assert_allclose(dot, 0, atol=1e-6)

    def test_vertex_color_swatch_omits_normal_map_and_tangents(self):
        maps = {"height": png(np.eye(4)), "base_color": Image.new("RGB", (4, 4), "red")}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vertex.glb"
            export(path, swatch(maps, 0.01, 0.1, 3), maps, vertex=True)
            attrs, image = read_swatch(path)
        self.assertIn("COLOR_0", attrs)
        self.assertNotIn("TANGENT", attrs)
        self.assertIsNone(image)

    def test_terrain_and_cymatics_stand_upright(self):
        # glTF is +Y up, so height belongs on Y and the visible side faces up.
        for kind in ("fractal", "cymatics"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "sheet.glb"
                script = Path(sys.modules["mesh"].__file__).with_name("studio.py")
                subprocess.run(
                    [sys.executable, "-B", script, kind, path, "--size", "32"],
                    check=True,
                )
                attrs, _ = read_swatch(path)
                width, height, depth = np.ptp(attrs["POSITION"], axis=0)
                np.testing.assert_allclose([width, depth], 0.2, rtol=1e-5)
                self.assertLess(height, 0.1)
                self.assertGreater(attrs["NORMAL"][:, 1].min(), 0)
                # Default vertex colors still run from low to high ground.
                order = attrs["POSITION"][:, 1].argsort()
                self.assertTrue((np.diff(attrs["COLOR_0"][order, 0]) >= -1e-6).all())


if __name__ == "__main__":
    unittest.main()
