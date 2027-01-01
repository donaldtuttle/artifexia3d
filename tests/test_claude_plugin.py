"""Exercise the release builder without Claude, GitHub credentials or a network."""

import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.build_claude_plugin import ICON, MANIFEST, README, ROOT, SKILL, build


class ClaudePluginTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        shutil.copytree(ROOT / SKILL, self.root / SKILL)
        for path in (MANIFEST, README, ICON, Path("LICENSE")):
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, self.root / path)

    def edit_manifest(self, **changes):
        path = self.root / MANIFEST
        manifest = json.loads(path.read_bytes())
        manifest.update(changes)
        path.write_text(json.dumps(manifest), "utf-8")

    def test_archive_matches_skill(self):
        data = build(self.root)
        self.assertEqual(data, build(self.root))
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            self.assertIsNone(archive.testzip())
            files = {
                p.relative_to(self.root).as_posix(): p.read_bytes()
                for p in (self.root / SKILL).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")
            }
            files.update({
                ".claude-plugin/plugin.json": (ROOT / MANIFEST).read_bytes(),
                ".claude-plugin/icon.png": (ROOT / ICON).read_bytes(),
                "README.md": (ROOT / README).read_bytes(),
                "LICENSE": (ROOT / "LICENSE").read_bytes(),
            })
            self.assertEqual(archive.namelist(), sorted(files))
            for path, body in files.items():
                self.assertEqual(archive.read(path), body, path)
            manifest = json.loads(archive.read(MANIFEST.as_posix()))
            self.assertEqual(manifest["name"], "artifexia3d")
            self.assertTrue(manifest["description"])
            self.assertEqual(manifest["author"]["name"], "Donald Tuttle")
            self.assertEqual(manifest["license"], "MIT")
            self.assertIn(b"MIT License", files["LICENSE"])
            self.assertIn(b"/artifexia3d:artifexia3d", files["README.md"])
            icon = files[manifest["icon"].removeprefix("./")]
            self.assertTrue(icon.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(icon[16:24], (512).to_bytes(4, "big") * 2)
            self.assertIn(f'  version: "{manifest["version"]}"', files["skills/artifexia3d/SKILL.md"].decode())

    def test_version_follows_the_release_source(self):
        doc = self.root / SKILL / "SKILL.md"
        doc.write_text('---\nname: artifexia3d\nmetadata:\n  version: "2.3.4"\n---\n', "utf-8")
        with self.assertRaisesRegex(ValueError, "plugin version"):
            build(self.root, "v2.3.4")
        self.edit_manifest(version="2.3.4")
        with zipfile.ZipFile(io.BytesIO(build(self.root, "v2.3.4"))) as archive:
            self.assertEqual(json.loads(archive.read(MANIFEST.as_posix()))["version"], "2.3.4")
        with self.assertRaisesRegex(ValueError, "does not match"):
            build(self.root, "v2.3.3")
        doc.write_text("---\nname: artifexia3d\n---\n", "utf-8")
        with self.assertRaisesRegex(ValueError, "version"):
            build(self.root)

    def test_missing_or_misdirected_packaging_files(self):
        for path in (ICON, README, Path("LICENSE")):
            with self.subTest(path=path):
                (self.root / path).unlink()
                with self.assertRaisesRegex(ValueError, "plugin input"):
                    build(self.root)
                shutil.copyfile(ROOT / path, self.root / path)
        self.edit_manifest(icon="../another.png")
        with self.assertRaisesRegex(ValueError, "icon"):
            build(self.root)

    def test_author_and_license_are_required(self):
        (self.root / "LICENSE").write_text("different terms", "utf-8")
        with self.assertRaisesRegex(ValueError, "licenses"):
            build(self.root)
        shutil.copyfile(ROOT / "LICENSE", self.root / "LICENSE")
        self.edit_manifest(author={})
        with self.assertRaisesRegex(ValueError, "author"):
            build(self.root)

    def test_ignores_local_output_and_refuses_links(self):
        before = build(self.root)
        scripts = self.root / SKILL / "scripts"
        (scripts / "sample.glb").write_bytes(b"local output")
        self.assertEqual(before, build(self.root))
        (scripts / "extra.py").symlink_to(self.root / MANIFEST)
        with self.assertRaisesRegex(ValueError, "link"):
            build(self.root)
