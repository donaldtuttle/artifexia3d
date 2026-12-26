"""Check that GLB normal mapping agrees with displaced geometry."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills/artifexia3d/scripts")
)
from maps import normal, png
from mesh import export, swatch


class TestMesh(unittest.TestCase):
    def test_normal_map_matches_displaced_relief(self):
        n = 65
        v, u = np.mgrid[:n, :n] / (n - 1)
        h = np.exp(-((u - 0.5) ** 2 + (v - 0.5) ** 2) / 0.04)
        flat = png(np.zeros((n, n, 3)))
        encoded = png(normal(h, "balanced", 3, "mirror"))
        maps = {"height": png(h), "normal": encoded, "base_color": flat, "orm": flat}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bump.glb"
            export(path, swatch(maps, 0.02, 0.1, n - 1), maps)
            raw = path.read_bytes()
        size = struct.unpack_from("<I", raw, 12)[0]
        doc, data = json.loads(raw[20 : 20 + size]), raw[28 + size :]
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]

        def read(name, width):
            acc = doc["accessors"][attrs[name]]
            start = doc["bufferViews"][acc["bufferView"]]["byteOffset"]
            return np.frombuffer(data, "<f4", acc["count"] * width, start).reshape(
                -1, width
            )

        relief = read("NORMAL", 3)
        sign = read("TANGENT", 4)[:, 3:]
        tex = np.asarray(encoded).reshape(-1, 3) / 127.5 - 1
        # Apply the map to a flat swatch. glTF bitangent = cross(N, T) * w.
        x_axis, z_axis = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        y_axis = np.cross(z_axis, x_axis) * sign
        mapped = tex[:, :1] * x_axis + tex[:, 1:2] * y_axis + tex[:, 2:] * z_axis
        for axis in (0, 1):
            match = np.corrcoef(mapped[:, axis], relief[:, axis])[0, 1]
            self.assertGreater(match, 0.9, f"Inverted relief on axis {axis}")


if __name__ == "__main__":
    unittest.main()
