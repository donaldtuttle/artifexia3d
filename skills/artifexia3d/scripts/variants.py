"""Build every color and material variant that a production file describes, and record checksums."""

import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

import finish
from remake import quietly

SCHEMA = "artifexia-studio/1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(pairs):
    found = dict(pairs)
    if len(found) < len(pairs):
        raise ValueError("The production gives the same name twice in one place")
    return found


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("production", type=Path, help='JSON with "schema": "artifexia-studio/1"')
    p.add_argument("output", type=Path, help="New production JSON in the same folder, with the finished files filled in")
    a = p.parse_args(argv)
    try:
        folder = a.production.resolve().parent
        plan = json.loads(a.production.read_text(encoding="utf-8"), object_pairs_hook=unique)
        if not isinstance(plan, dict) or plan.get("schema") != SCHEMA or not isinstance(plan.get("products"), dict):
            raise ValueError(f'Use a production file with "schema": "{SCHEMA}" and products')
        if a.output.exists() or a.output.resolve().parent != folder or a.output.suffix.lower() != ".json":
            raise ValueError("Choose a new .json beside the production file, so its relative paths stay right")

        def locate(name, what):
            if not isinstance(name, str) or Path(name).is_absolute() or PurePosixPath(name).is_absolute():
                raise ValueError(f"{what} needs a file path relative to the production file")
            return folder / name

        made = []
        for product, entry in plan["products"].items():
            base = locate(entry.get("file"), product)
            found = digest(base)
            if entry.setdefault("sha256", found) != found:
                raise ValueError(f"{product}: {entry['file']} is not the file this production was made with")
            for name, v in entry.get("variants", {}).items():
                look = {k: v[k] for k in ("materials", "parts") if v.get(k)}
                if not look:
                    if v.get("baked"):
                        raise ValueError(f'{product} {name} has no finish any more, but its GLB was built with one. To go back to the base model, '
                                         f'remove "file", "sha256" and "baked". To keep {v.get("file")} as a model of its own, remove only "baked"')
                    target = locate(v.setdefault("file", entry["file"]), f"{product} {name}")
                else:
                    # Written beside the checksum, so a finish or base model that changes later is noticed.
                    text = json.dumps(look, sort_keys=True, separators=(",", ":"))
                    baked = dict(look=hashlib.sha256(text.encode()).hexdigest(), base=found)
                    v.setdefault("file", str(PurePosixPath(entry["file"]).with_suffix("")) + f"-{name}.glb")
                    target = locate(v["file"], f"{product} {name}")
                    if target.exists() and v.get("sha256") == digest(target) and v.get("baked") == baked:
                        continue
                    if target.exists():
                        why = "was built for another finish or base model" if v.get("baked", baked) != baked else "exists and may differ"
                        raise ValueError(f"{v['file']} {why}. Move it away, then run this again")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    quietly(f"{product} {name}", finish.main,
                            [str(base), str(target), *[f"--{k}={json.dumps(x)}" for k, x in look.items()]])
                    made.append(v["file"])
                    v["baked"] = baked
                known = digest(target)
                if not look and v.get("sha256", known) != known:
                    raise ValueError(f"{product} {name}: {v['file']} is not the file this production was made with")
                v["sha256"] = known
        a.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, TypeError, AttributeError) as exc:
        sys.exit(f"variants: {exc}")
    print(json.dumps(dict(production=str(a.output), made=made)))


if __name__ == "__main__":
    main()
