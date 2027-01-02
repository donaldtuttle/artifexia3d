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
ICON = Path(".claude-plugin/icon.png")
README = Path("docs/claude-plugin.md")
# Use the original Claude archive's timestamp so checkout times never affect the build.
ZIP_DATE = (2026, 12, 31, 23, 39, 8)


def read_file(base, path):
    if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Unexpected link: {path}")
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty plugin input: {path}")
    return path.read_bytes()


def build(root, tag=None):
    skill = root / SKILL
    if skill.is_symlink() or not skill.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unexpected link: {skill}")
    manifest_bytes = read_file(root, root / MANIFEST)
    manifest = json.loads(manifest_bytes)
    source = read_file(skill, skill / "SKILL.md").decode("utf-8").replace("\r\n", "\n")
    header, end, _ = source.removeprefix("---\n").partition("\n---\n")
    if not source.startswith("---\n") or not end:
        raise ValueError("Missing SKILL.md front matter")
    versions = re.findall(r'^  version: "([0-9]+\.[0-9]+\.[0-9]+)"$', header, re.M)
    if len(versions) != 1:
        raise ValueError("Expected one metadata.version in SKILL.md")
    version = versions[0]
    if manifest.get("version") != version:
        raise ValueError(f"Claude plugin version does not match skill version {version}")
    if tag is not None and tag not in (version, "v" + version):
        raise ValueError(f"Release tag {tag!r} does not match skill version {version}")
    if manifest.get("name") != SKILL.name or f"name: {SKILL.name}" not in header.splitlines():
        raise ValueError("Claude plugin and skill names must match")
    if not manifest.get("author", {}).get("name") or manifest.get("license") != "MIT":
        raise ValueError("Claude plugin requires an author and MIT license")
    if manifest.get("icon") != "./" + ICON.as_posix():
        raise ValueError("Claude plugin icon path must match the packaged icon")
    entries = {
        MANIFEST.as_posix(): manifest_bytes,
        ICON.as_posix(): read_file(root, root / ICON),
        "README.md": read_file(root, root / README),
        "LICENSE": read_file(root, root / "LICENSE"),
    }
    for pattern in ("SKILL.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "requirements.txt", "agents/openai.yaml", "assets/hdri/ribbed-drum.json", "references/*.md", "scripts/*.py"):
        paths = sorted(p for p in skill.glob(pattern) if not p.name.startswith("."))
        if not paths:
            raise ValueError(f"Missing plugin input: {pattern}")
        for path in paths:
            entries[path.relative_to(root).as_posix()] = read_file(skill, path)
    if entries["LICENSE"] != entries[(SKILL / "LICENSE").as_posix()]:
        raise ValueError("Root and skill licenses must match")

    return pack(entries)


def pack(entries):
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
    parser.add_argument("--standalone", action="store_true",
                        help="Also write .skill and .zip copies of the plugin's skill next to the plugin")
    args = parser.parse_args()
    try:
        data = build(ROOT, args.tag)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
        if args.standalone:
            with zipfile.ZipFile(io.BytesIO(data)) as plugin:
                skill = pack({name.removeprefix("skills/"): plugin.read(name)
                              for name in plugin.namelist() if name.startswith(SKILL.as_posix() + "/")})
            for suffix in (".skill", ".zip"):
                path = args.output.with_suffix(suffix)
                path.write_bytes(skill)
                print(f"{hashlib.sha256(skill).hexdigest()}  {path}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{hashlib.sha256(data).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
