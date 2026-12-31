"""Check that the inspector sees each fault, reads sizes correctly and draws the right views."""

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

from test_ocean import SCRIPTS

sys.path.insert(0, str(SCRIPTS))
import inspect_glb

CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) - 0.5
SIDES = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
FACES = np.vstack([SIDES[:, [0, 1, 2]], SIDES[:, [0, 2, 3]]])
RED, GREEN, BLUE = [1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]


def box(size=1.0, at=(0, 0, 0), faces=FACES, color=(0.8, 0.8, 0.8, 1), **node):
    return dict(pos=CUBE * size + at, faces=faces, color=color, node=node)


def write(path, *parts, edit=None, image=None):
    """Write one node, mesh and material for each part."""
    data, views, accessors = bytearray(), [], []

    def view(raw):
        data.extend(bytes(-len(data) % 4))
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw)))
        data.extend(raw)
        return len(views) - 1

    def acc(a, kind, code=5126):
        a = np.asarray(a, {5126: "<f4", 5125: "<u4"}[code])
        bounds = dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if a.ndim > 1 else {}
        accessors.append(dict(bufferView=view(a.tobytes()), componentType=code, count=len(a), type=kind, **bounds))
        return len(accessors) - 1

    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[])
    for i, part in enumerate(parts):
        attributes = dict(POSITION=acc(part["pos"], "VEC3"))
        for key, kind in (("NORMAL", "VEC3"), ("TEXCOORD_0", "VEC2")):
            if key in part:
                attributes[key] = acc(part[key], kind)
        prim = dict(attributes=attributes, material=i, indices=acc(np.ravel(part["faces"]), "SCALAR", 5125))
        doc["scenes"][0]["nodes"].append(i)
        doc["nodes"].append(dict(dict(name=f"Part{i}", mesh=i), **part["node"]))
        doc["meshes"].append(dict(primitives=[prim]))
        doc["materials"].append(dict(pbrMetallicRoughness=dict(baseColorFactor=list(part["color"]))))
    if image is not None:
        raw = io.BytesIO()
        image.save(raw, "PNG")
        doc.update(images=[dict(bufferView=view(raw.getvalue()), mimeType="image/png")], textures=[dict(source=0)])
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=0)
    doc.update(accessors=accessors, bufferViews=views)
    if edit:
        edit(doc)
    data.extend(bytes(-len(data) % 4))
    doc["buffers"] = [dict(byteLength=len(data))]
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(data), b"BIN\0") + data
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


class TestInspect(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def run_tool(self, source, code=0):
        sheet = self.dir / "sheet.png"
        command = [sys.executable, "-B", SCRIPTS / "inspect_glb.py", source, sheet, "--size", 128]
        r = subprocess.run(list(map(str, command)), capture_output=True, text=True)
        self.assertEqual(r.returncode, code, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(sheet.exists(), not code)
        return r

    def inspect(self, *parts, **options):
        scene = inspect_glb.Scene(write(self.dir / "in.glb", *parts, **options))
        report = json.loads(json.dumps(inspect_glb.report(scene)))
        # Each view is a square below its own label.
        image = np.asarray(inspect_glb.sheet(scene, 128)).astype(int)
        h, w = image.shape[0] // 2, image.shape[1] // 2
        names = "front", "side", "top", "corner"
        self.views = {
            name: image[(i // 2 + 1) * h - 128 : (i // 2 + 1) * h, i % 2 * w :][:, :128]
            for i, name in enumerate(names)
        }
        return report

    def test_sound_solid(self):
        r = self.inspect(box(0.2, (0, 0.1, 0)))
        np.testing.assert_allclose(r["size_m"], [0.2] * 3, atol=1e-6)
        np.testing.assert_allclose(r["min"], [-0.1, 0, -0.1], atol=1e-6)
        self.assertEqual((r["triangles"], r["warnings"]), (12, []))
        (part,) = r["parts"]
        self.assertEqual((part["name"], part["closed"], part["shells"]), ("Part0", True, 1))

    def test_each_fault_is_reported(self):
        flipped = FACES.copy()
        flipped[4] = flipped[4][::-1]
        cases = dict(
            hole=(box(faces=FACES[1:]), "open_edges", 3),
            mixed=(box(faces=flipped), "flipped_edges", 3),
            fold=(box(faces=np.vstack([FACES, [[0, 1, 7]]])), "crowded_edges", 1),
            sliver=(box(faces=np.vstack([FACES, [[0, 0, 1]]])), "empty_triangles", 1),
        )
        for name, (part, key, count) in cases.items():
            with self.subTest(name):
                r = self.inspect(part)
                self.assertGreaterEqual(r["parts"][0][key], count)
                self.assertTrue(any("Part0" in w for w in r["warnings"] + r["notes"]), r)
        self.assertEqual(self.inspect(box(faces=FACES[1:]))["parts"][0]["open_loops"], 1)

    def test_inside_out_solid_and_mirrored_node(self):
        r = self.inspect(box(faces=FACES[:, ::-1]))
        self.assertIn("inside out", " ".join(r["warnings"]))
        # glTF reverses the winding of a mirrored node, so this one is sound.
        self.assertEqual(self.inspect(box(scale=[-1, 1, 1]))["warnings"], [])

    def test_cavity_needs_a_solid_around_it(self):
        def cube(size, at=(0, 0, 0), back=True):
            return CUBE * size + at, FACES[:, ::-1] if back else FACES

        # A tetrahedron fills one corner of its bounding box, up to x + y + z = 1.
        corner = np.vstack([np.zeros(3), np.eye(3)]), np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        around, along = np.meshgrid(np.arange(24), np.arange(12), indexing="ij")
        u, v = around.ravel() * np.pi / 12, along.ravel() * np.pi / 6
        ring = np.column_stack([(1 + 0.3 * np.cos(v)) * np.cos(u), 0.3 * np.sin(v), (1 + 0.3 * np.cos(v)) * -np.sin(u)])
        a, b = around.ravel() * 12, (around.ravel() + 1) % 24 * 12
        v, w = along.ravel(), (along.ravel() + 1) % 12
        ring = ring, np.vstack([np.stack([a + v, b + v, b + w], 1), np.stack([a + v, b + w, a + w], 1)])
        # A block with a V-shaped groove. The box below it touches the groove only between its corners.
        side = np.array([[0, 0], [3, 0], [3, 2], [1.8, 2], [1.5, 1], [1.2, 2], [0, 2]])
        cap = np.array([[4, 0, 1], [4, 1, 2], [4, 2, 3], [4, 5, 6], [4, 6, 0]])
        i, j = np.arange(7), (np.arange(7) + 1) % 7
        walls = [np.stack([i, j, j + 7], 1), np.stack([i, j + 7, i + 7], 1)]
        groove = np.vstack([np.insert(side, 2, z, axis=1) for z in (0, 2)]), np.vstack([cap[:, ::-1], cap + 7, *walls])
        block, hollow = cube(1, back=False), cube(0.8)
        # The ring comes closest to an upright cube edge between two of its own vertices.
        clearance = (0.7 - 0.05 * 2**0.5) * np.cos(np.pi / 24)
        cases = dict(
            # Name: the shells, how many are inside out, and the gaps to separate pieces.
            hollow_block=([block, hollow], 0, []),
            cavity_in_tetrahedron=([corner, cube(0.1, (0.2,) * 3)], 0, []),
            beyond_tetrahedron=([corner, cube(0.1, (0.8,) * 3)], 1, [1.25 / 3**0.5]),
            through_the_slope=([corner, cube(0.2, (0.3,) * 3)], 1, []),
            across_a_groove=([groove, cube([1.5, 0.8, 1], (1.5, 0.8, 1))], 1, []),
            below_a_groove=([groove, cube([1.5, 0.5, 1], (1.5, 0.5, 1))], 0, []),
            in_the_hole_of_a_ring=([ring, cube(0.1)], 1, [clearance]),
            loose_in_the_hollow=([block, hollow, cube(0.2)], 1, [0.3]),
            hollow_core_in_the_hollow=([block, hollow, cube(0.5, back=False), cube(0.3)], 0, [0.15]),
        )
        for name, (shells, wrong, gaps) in cases.items():
            for order in (1, -1):
                with self.subTest(name, order=order):
                    parts = shells[::order]
                    first = np.cumsum([0] + [len(pos) for pos, _ in parts])
                    r = self.inspect(dict(
                        box(), pos=np.vstack([pos for pos, _ in parts]),
                        faces=np.vstack([faces + n for (_, faces), n in zip(parts, first)]),
                    ))
                    self.assertEqual(r["parts"][0]["shells"], len(shells))
                    self.assertEqual(r["parts"][0].get("inside_out_shells", 0), wrong)
                    self.assertEqual("inside out" in " ".join(r["warnings"]), bool(wrong))
                    self.assertEqual("not touching" in " ".join(r["warnings"]), bool(gaps))
                    found = [piece["gap_m"] for piece in r["separate_pieces"]]
                    np.testing.assert_allclose(found, gaps, rtol=0.005)

    def test_normals_against_faces(self):
        normals = CUBE / np.linalg.norm(CUBE, axis=1, keepdims=True)
        self.assertEqual(self.inspect(dict(box(), NORMAL=normals))["warnings"], [])
        r = self.inspect(dict(box(), NORMAL=-normals))
        self.assertIn("normals", " ".join(r["warnings"]))

    def test_floating_part_and_gap(self):
        r = self.inspect(box(), box(0.2, (0, 0.85, 0)))
        (piece,) = r["separate_pieces"]
        self.assertEqual(piece["parts"], ["Part1"])
        self.assertAlmostEqual(piece["gap_m"], 0.25, delta=0.02)
        self.assertIn("Part1", " ".join(r["warnings"]))
        for name, at in dict(resting=(0, 0.6, 0), sunk=(0, 0.45, 0)).items():
            with self.subTest(name):
                self.assertEqual(self.inspect(box(), box(0.2, at))["separate_pieces"], [])

    def test_missing_uvs_matter_only_with_a_texture(self):
        image = Image.new("RGB", (4, 4), (255, 0, 0))
        self.assertEqual(self.inspect(box())["warnings"], [])
        self.assertIn("UV", " ".join(self.inspect(box(), image=image)["warnings"]))
        r = self.inspect(dict(box(), TEXCOORD_0=CUBE[:, :2] + 0.5), image=image)
        self.assertEqual(r["warnings"], [])
        self.assertEqual(r["images"], [[4, 4]])

    def test_unreadable_texture_is_reported(self):
        def cut(doc):
            doc["images"] = [dict(uri="elsewhere.png")]

        part = dict(box(), TEXCOORD_0=CUBE[:, :2] + 0.5)
        self.assertIn("Textures [0]", " ".join(self.inspect(part, image=Image.new("RGB", (4, 4)), edit=cut)["warnings"]))

    def test_views_face_the_right_way(self):
        # Red lies to the right (+X), green on top (+Y) and blue toward the viewer (+Z).
        self.inspect(box(0.5), box(0.5, (1, 0, 0), color=RED), box(0.5, (0, 1, 0), color=GREEN), box(0.5, (0, 0, 1), color=BLUE))

        def center(view, channel):
            image = self.views[view]
            other = np.delete(image, channel, 2).max(2)
            y, x = np.nonzero(image[..., channel] > other + 60)
            return (x.mean() / 128, y.mean() / 128) if len(x) else None

        red, green, blue = (dict((v, center(v, c)) for v in self.views) for c in range(3))
        self.assertGreater(red["front"][0], blue["front"][0] + 0.2)
        self.assertLess(green["front"][1], blue["front"][1] - 0.2)
        # From the +X side, the front of the model points left.
        self.assertLess(blue["side"][0], red["side"][0] - 0.2)
        # From above, the front of the model points down.
        self.assertGreater(blue["top"][1], green["top"][1] + 0.2)
        self.assertGreater(red["top"][0], green["top"][0] + 0.2)
        self.assertTrue(all(c["corner"] for c in (red, green, blue)))

    def test_back_faces_stand_out(self):
        def pink():
            v = self.views["front"]
            return ((v[..., 0] > 180) & (v[..., 1] < 90) & (v[..., 2] > 120)).mean()

        single = box(faces=FACES[:, ::-1])
        self.inspect(single)
        self.assertGreater(pink(), 0.1)
        self.assertIn("Pink", self.run_tool(self.dir / "in.glb").stdout)
        self.inspect(single, edit=lambda d: d["materials"][0].update(doubleSided=True))
        self.assertEqual(pink(), 0)

    def test_texture_is_drawn_where_the_uvs_put_it(self):
        image = Image.new("RGB", (2, 1), (255, 0, 0))
        image.putpixel((1, 0), (0, 0, 255))
        uv = np.column_stack((CUBE[:, 0] + 0.5, 0.5 - CUBE[:, 1]))
        self.inspect(dict(box(color=(1, 1, 1, 1)), TEXCOORD_0=uv), image=image)
        v = self.views["front"]
        self.assertGreater(v[64, 45, 0], v[64, 45, 2] + 60)
        self.assertGreater(v[64, 83, 2], v[64, 83, 0] + 60)

    def test_texture_transform_follows_the_specification(self):
        # The glTF example that shows only the lower left quadrant of the image.
        image = Image.new("RGB", (2, 2), (255, 0, 0))
        image.putpixel((0, 1), (0, 0, 255))
        moved = dict(offset=[0, 1], rotation=np.pi / 2, scale=[0.5, 0.5])

        def edit(doc):
            slot = doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]
            slot["extensions"] = dict(KHR_texture_transform=moved)

        uv = np.column_stack((CUBE[:, 0] * 0.9 + 0.5, 0.5 - CUBE[:, 1] * 0.9))
        self.inspect(dict(box(color=(1, 1, 1, 1)), TEXCOORD_0=uv), image=image, edit=edit)
        middle = self.views["front"][44:84, 44:84]
        self.assertTrue((middle[..., 2] > middle[..., 0] + 60).all())

    def test_glass_and_cutouts_show_what_is_behind(self):
        def glass(doc):
            doc["materials"][0]["extensions"] = dict(KHR_materials_transmission=dict(transmissionFactor=1))

        def cutout(doc):
            doc["materials"][0]["alphaMode"] = "MASK"

        def marked(doc):
            doc["materials"][0]["alphaMode"] = "BLEND"

        inner = box(0.5, color=RED)
        clear = dict(box(color=(1, 1, 1, 1)), TEXCOORD_0=CUBE[:, :2] + 0.5)
        empty = Image.new("RGBA", (2, 2), (255, 255, 255, 0))
        cases = (box(), None, None, False), (box(), None, marked, False), (box(), None, glass, True), (clear, empty, cutout, True)
        for outer, image, edit, seen in cases:
            with self.subTest(edit=edit):
                self.inspect(outer, inner, image=image, edit=edit)
                r, g, _ = self.views["front"][64, 64]
                self.assertEqual(r > g + 40, seen)

    def test_sparse_values_and_unsupported_features(self):
        def sparse(doc):
            a, views = doc["accessors"][0], doc["bufferViews"]
            # Give vertex 0 the position of vertex 7, using values already in the file.
            views += [dict(views[1], byteLength=4), dict(views[0], byteOffset=84, byteLength=12)]
            index = dict(bufferView=len(views) - 2, componentType=5125)
            a["sparse"] = dict(count=1, indices=index, values=dict(bufferView=len(views) - 1))
            doc["nodes"][0]["extensions"] = dict(EXT_mesh_gpu_instancing={})
            doc["meshes"][0]["primitives"].append(dict(attributes=dict(POSITION=0), mode=1))

        r = self.inspect(box(), edit=sparse)
        pos = inspect_glb.Scene(self.dir / "in.glb").read(0)
        np.testing.assert_allclose(pos, np.vstack([CUBE[7], CUBE[1:]]))
        self.assertIn("instanced", " ".join(r["notes"]))
        self.assertIn("lines", " ".join(r["notes"]))

    def test_nested_transforms(self):
        def nest(doc):
            doc["nodes"].append(dict(name="Top", scale=[2, 2, 2], translation=[0, 5, 0], children=[0]))
            doc["scenes"][0]["nodes"] = [1]

        half = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
        tall = box()
        tall["pos"] = CUBE * [1, 3, 1]
        tall["node"] = dict(rotation=half, translation=[1, 0, 0])
        r = self.inspect(tall, edit=nest)
        np.testing.assert_allclose(r["size_m"], [6, 2, 2], atol=1e-5)
        np.testing.assert_allclose(r["min"], [-1, 4, -1], atol=1e-5)

    def test_generators_pass_and_repeat(self):
        self.assertFalse((SCRIPTS / "inspect.py").exists(), "It would hide Python's inspect module")
        for script, args in (("studio.py", ("torus",)), ("ocean.py", ())):
            source, sheet = self.dir / (script + ".glb"), self.dir / "sheet.png"
            subprocess.run([sys.executable, "-B", SCRIPTS / script, *args, source, "--size", "64"], check=True, capture_output=True)
            first, drawn = self.run_tool(source).stdout, sheet.read_bytes()
            self.assertEqual(json.loads(first)["warnings"], [])
            self.assertIn("fresh", subprocess.run(
                [sys.executable, "-B", SCRIPTS / "inspect_glb.py", source, sheet], capture_output=True, text=True
            ).stderr)
            self.assertEqual(sheet.read_bytes(), drawn)
            sheet.unlink()
            self.assertEqual(self.run_tool(source).stdout, first)
            self.assertEqual(sheet.read_bytes(), drawn)
            sheet.unlink()
        self.assertEqual(json.loads(first)["clips"][0]["seconds"], 3)

    def test_bad_input_fails_cleanly(self):
        def draco(doc):
            doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]

        source = self.dir / "bad.glb"
        source.write_text("not a model, just text")
        self.assertIn("glTF", self.run_tool(source, 2).stderr)
        for message, parts, edit in (
            ("Draco", [box()], draco),
            ("no triangles", [], lambda doc: doc.update(nodes=[{}], buffers=[])),
            ("finite", [dict(box(), pos=CUBE * np.nan)], None),
            ("does not exist", [box(faces=FACES + 1)], None),
        ):
            with self.subTest(message):
                self.assertIn(message, self.run_tool(write(source, *parts, edit=edit), 2).stderr)


if __name__ == "__main__":
    unittest.main()
