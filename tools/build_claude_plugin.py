"""Build the Claude plugin from the same skill that the CLI installs."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = Path("skills/artifexia3d")
MANIFEST = Path(".claude-plugin/plugin.json")
# Use the original Claude archive's timestamp so checkout times never affect the build.
ZIP_DATE = (2026, 12, 31, 23, 39, 8)


def build(root, tag=None):
    skill = root / SKILL
    manifest = json.loads((root / MANIFEST).read_text("utf-8"))
    source = (skill / "SKILL.md").read_text("utf-8")
    header, end, _ = source.removeprefix("---\n").partition("\n---\n")
    if not source.startswith("---\n") or not end:
        raise ValueError("Missing SKILL.md front matter")
    versions = re.findall(r'^  version: "([0-9]+\.[0-9]+\.[0-9]+)"$', header, re.M)
    if len(versions) != 1:
        raise ValueError("Expected one metadata.version in SKILL.md")
    version = versions[0]
    if tag is not None and tag not in (version, "v" + version):
        raise ValueError(f"Release tag {tag!r} does not match skill version {version}")
    if manifest["name"] != SKILL.name or f"name: {SKILL.name}" not in header.splitlines():
        raise ValueError("Claude plugin and skill names must match")
    manifest.pop("version", None)
    manifest = {"name": manifest.pop("name"), "version": version, **manifest}
    entries = {MANIFEST.as_posix(): json.dumps(manifest, indent=2).encode()}
    for pattern in ("SKILL.md", "LICENSE", "agents/openai.yaml", "references/*.md", "scripts/*.py"):
        paths = sorted(p for p in skill.glob(pattern) if not p.name.startswith("."))
        if not paths:
            raise ValueError(f"Missing plugin input: {pattern}")
        for path in paths:
            if path.is_symlink() or not path.resolve().is_relative_to(skill.resolve()):
                raise ValueError(f"Unexpected link: {path}")
            entries[path.relative_to(root).as_posix()] = path.read_bytes()

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, payload in sorted(entries.items()):
            info = zipfile.ZipInfo(name, ZIP_DATE)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Require a release tag matching the skill version")
    parser.add_argument("--output", type=Path, default=Path("dist/artifexia3d.plugin"))
    args = parser.parse_args()
    try:
        data = build(ROOT, args.tag)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{hashlib.sha256(data).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
