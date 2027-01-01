"""Exercise the release builder without Claude, GitHub credentials or a network."""

import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.build_claude_plugin import MANIFEST, ROOT, SKILL, build


class ClaudePluginTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        shutil.copytree(ROOT / SKILL, self.root / SKILL)
        (self.root / MANIFEST).parent.mkdir()
        shutil.copyfile(ROOT / MANIFEST, self.root / MANIFEST)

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
            self.assertEqual(archive.namelist(), sorted([MANIFEST.as_posix(), *files]))
            for path, body in files.items():
                self.assertEqual(archive.read(path), body, path)
            manifest = json.loads(archive.read(MANIFEST.as_posix()))
            self.assertEqual(manifest["name"], "artifexia3d")
            self.assertTrue(manifest["description"])
            self.assertIn(f'  version: "{manifest["version"]}"', files["skills/artifexia3d/SKILL.md"].decode())

    def test_version_follows_the_release_source(self):
        doc = self.root / SKILL / "SKILL.md"
        doc.write_text('---\nname: artifexia3d\nmetadata:\n  version: "2.3.4"\n---\n', "utf-8")
        with zipfile.ZipFile(io.BytesIO(build(self.root, "v2.3.4"))) as archive:
            self.assertEqual(json.loads(archive.read(MANIFEST.as_posix()))["version"], "2.3.4")
        with self.assertRaisesRegex(ValueError, "does not match"):
            build(self.root, "v2.3.3")
        doc.write_text("---\nname: artifexia3d\n---\n", "utf-8")
        with self.assertRaisesRegex(ValueError, "version"):
            build(self.root)

    def test_ignores_local_output_and_refuses_links(self):
        before = build(self.root)
        scripts = self.root / SKILL / "scripts"
        (scripts / "sample.glb").write_bytes(b"local output")
        self.assertEqual(before, build(self.root))
        (scripts / "extra.py").symlink_to(self.root / MANIFEST)
        with self.assertRaisesRegex(ValueError, "link"):
            build(self.root)
