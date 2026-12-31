"""Keep the settings that made a GLB inside the file, so remake.py can build it again."""

import hashlib
import json
import math
import re
from pathlib import Path

KEY = "artifexia3d"


def version():
    """Return the version stated in SKILL.md."""
    try:
        text = (Path(__file__).resolve().parents[1] / "SKILL.md").read_text("utf-8")
    except OSError:
        return "unknown"
    found = re.search(r'^\s+version: "([\d.]+)"', text, re.M)
    return found[1] if found else "unknown"


def note(path, content=None):
    """Describe an input file. Leave out its folder, which can reveal private names."""
    content = Path(path).read_bytes() if content is None else content
    return dict(name=Path(path).name, sha256=hashlib.sha256(content).hexdigest())


def pixels(image):
    """Return the bytes that identify an RGBA picture, however its file is stored."""
    return str(image.size).encode() + image.tobytes()


def step(script, parser, args, names, **inputs):
    """Describe one run. `names` lists the options that shape its result."""
    floats = {x.dest for x in parser._actions if x.type is float}

    def number(x):
        # JSON has no infinity, but float() reads it back from text.
        return float(x) if math.isfinite(x) else str(x)

    settings = {}
    for name in names:
        value = getattr(args, name)
        if name in floats and value is not None:
            many = isinstance(value, (list, tuple))
            value = [number(x) for x in value] if many else number(value)
        settings[name] = value
    result = dict(script=script, settings=settings)
    inputs = {name: info for name, info in inputs.items() if info}
    return {**result, "inputs": inputs} if inputs else result


def read(doc):
    """Return the stored recipe, or None. Its content is unchecked."""
    asset = doc.get("asset")
    extras = asset.get("extras") if isinstance(asset, dict) else None
    found = extras.get(KEY) if isinstance(extras, dict) else None
    return found if isinstance(found, dict) else None


def digest(doc, data):
    """Identify everything in a GLB except its recipe."""
    asset = dict(doc["asset"])
    if isinstance(asset.get("extras"), dict):
        extras = {k: v for k, v in asset.pop("extras").items() if k != KEY}
        if extras:
            asset["extras"] = extras
    text = json.dumps({**doc, "asset": asset}, sort_keys=True)
    return hashlib.sha256(text.encode() + b"\0" + data).hexdigest()


def edited(doc, data):
    """Tell whether anything changed after the recipe was stored."""
    return read(doc).get("sha256") != digest(doc, data)


def stamp(doc, data, steps):
    """Store the recipe in a finished document. Keep any other notes."""
    asset = doc.get("asset")
    if not isinstance(asset, dict) or not isinstance(asset.get("extras", {}), dict):
        return
    asset.setdefault("extras", {})[KEY] = dict(
        version=version(), sha256=digest(doc, data), steps=steps
    )
