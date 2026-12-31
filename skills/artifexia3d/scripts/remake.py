"""Rebuild a GLB from the recipe stored inside it, changing only the settings you name.

Leave out the output to list the settings. A recipe comes from a file, so treat it as data. It
can pick a script below and fill in that script's options. It can never supply a file path.
"""

import argparse
import io
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import maps
import ocean
import recipe
import studio
import turntable
from files import new_file

MODULES = dict(studio=studio, ocean=ocean, maps=maps, turntable=turntable)
# Files that each script reads. Only the person running this can supply them.
INPUTS = dict(
    studio=["wav"], ocean=[], maps=["source", "height", "metal_mask"], turntable=["input"]
)
OUTPUTS = ["output", "out"]


def options(script):
    """Return a script's options by name, without those that hold a path."""
    p = argparse.ArgumentParser(add_help=False)
    MODULES[script].options(p)
    skip = INPUTS[script] + OUTPUTS
    return {x.dest: x for x in p._actions if x.dest not in skip}


def read_recipe(doc):
    """Return the version and steps, or explain what is wrong with them."""
    stored = recipe.read(doc)
    if not stored:
        raise ValueError(
            "This GLB has no ArtIfexia3D recipe. Only files made with version 1.3.0 or later have one"
        )
    steps, clean = stored.get("steps"), []
    if not isinstance(steps, list) or not 1 <= len(steps) <= 20:
        raise ValueError("The recipe is damaged")
    for s in steps:
        script = s.get("script") if isinstance(s, dict) else None
        # Only a turntable takes another step's result.
        if script not in (["turntable"] if clean else list(MODULES)):
            raise ValueError("The recipe names an unknown script")
        settings, inputs = s.get("settings"), s.get("inputs", {})
        if not isinstance(settings, dict) or not isinstance(inputs, dict):
            raise ValueError("The recipe is damaged")
        if not options(script).keys() >= settings.keys():
            raise ValueError(f"The recipe has an unknown setting for {script}")
        if not set(INPUTS[script]) >= inputs.keys() or (clean and inputs):
            raise ValueError(f"The recipe has an unknown input for {script}")
        files = {}
        for name, info in inputs.items():
            info = info if isinstance(info, dict) else {}
            # File names are printed, so accept only what looks like one.
            title = info.get("name")
            ok = isinstance(title, str) and re.fullmatch(r"\w[\w .()+,&@-]{0,99}", title)
            files[name] = dict(name=title if ok else None, sha256=info.get("sha256"))
        command(script, settings, dict.fromkeys(INPUTS[script] + OUTPUTS, "x"), check=True)
        clean.append(dict(script=script, settings=settings, inputs=files))
    made = re.fullmatch(r"[\d.]{1,20}", str(stored.get("version")))
    return made[0] if made else "unknown", clean


def command(script, settings, files, check=False):
    """Return the arguments for a run. No value can turn into another option."""

    def text(x):
        if isinstance(x, bool) or not isinstance(x, (int, float, str)):
            raise ValueError(f"The recipe has a damaged setting for {script}")
        if isinstance(x, str) and x.startswith("-"):
            raise ValueError(f"The recipe has a damaged setting for {script}")
        # argparse mistakes -1e-05 for an option, so write every digit.
        return f"{Decimal(repr(x)):f}" if isinstance(x, float) else str(x)

    p = argparse.ArgumentParser(add_help=False)
    MODULES[script].options(p)
    first, rest = [], []
    for x in p._actions:
        value = files.get(x.dest) if x.dest in INPUTS[script] + OUTPUTS else settings.get(x.dest)
        if not x.option_strings:
            first.append(str(value) if x.dest in files else text(value))
        elif x.nargs == 0:
            if value not in (None, True, False):
                raise ValueError(f"The recipe has a damaged setting for {script}")
            rest += [x.option_strings[-1]] * bool(value)
        elif x.dest in files and value is not None and not check:
            rest.append(f"{x.option_strings[-1]}={value}")
        elif x.dest not in files and value is not None:
            many = isinstance(value, list)
            flag = x.option_strings[-1]
            rest += [flag, *map(text, value)] if many else [f"{flag}={text(value)}"]
    args = first + rest
    if check:
        quietly(script, p.parse_args, args)
    return args


def quietly(script, call, args):
    """Run a command inside this process and turn its usage error into an exception."""
    errors = io.StringIO()
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(errors):
            call(args)
    except SystemExit:
        message = errors.getvalue().split("error: ", 1)[-1].strip()
        raise ValueError(f"{script}: {message}") from None


def labels(steps):
    """Name each step after its script, or by number if a script appears twice."""
    names = [s["script"] for s in steps]
    return [n if names.count(n) == 1 else str(i) for i, n in enumerate(names, 1)]


def change(steps, text):
    """Apply one name=value to the matching step. Return its position and name."""
    name, equals, value = text.partition("=")
    if not equals:
        raise ValueError("Use --set name=value")
    where, _, name = name.strip().replace("-", "_").rpartition(".")
    found = [
        i for i, s in enumerate(steps)
        if where in ("", s["script"], str(i + 1)) and name in options(s["script"])
    ]
    if not found:
        known = [f"{n}.{k}" for n, s in zip(labels(steps), steps) for k in s["settings"]]
        hint = "Use --input for files" if any(name in x for x in INPUTS.values()) else ""
        raise ValueError(
            f"There is no setting named {name}. {hint or 'Choose from ' + ', '.join(known)}"
        )
    if len(found) > 1:
        choices = " or ".join(f"{labels(steps)[i]}.{name}" for i in found)
        raise ValueError(f"More than one step has {name}. Use {choices}")
    x = options(steps[found[0]]["script"])[name]
    value = value.strip()
    if x.nargs == 0:
        if value.lower() not in ("true", "false"):
            raise ValueError(f"{name} is true or false")
        value = value.lower() == "true"
    elif value.lower() == "none" and x.option_strings and x.default is None:
        value = None
    else:
        try:
            parts = re.split(r"[,\s]+", value) if x.nargs else [value]
            parts = [x.type(v) if x.type else v for v in parts]
        except ValueError:
            raise ValueError(f"{name} cannot be {value!r}") from None
        value = parts if x.nargs else parts[0]
    steps[found[0]]["settings"][name] = value
    return found[0], name


def embedded_photo(doc, data, expected):
    """Return the swatch photo stored in the GLB, if it is still the original."""
    try:
        material = doc["materials"][0]["pbrMetallicRoughness"]
        image = doc["images"][doc["textures"][material["baseColorTexture"]["index"]]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        raw = bytes(data[start : start + view["byteLength"]])
        with Image.open(io.BytesIO(raw)) as im:
            same = recipe.note("photo", recipe.pixels(im.convert("RGBA")))["sha256"] == expected
        return raw if same else None
    except (LookupError, TypeError, ValueError, OSError, Image.DecompressionBombError):
        return None


def supplied(items, script, recorded):
    """Match --input values to the files that the first step reads."""
    files = {}
    for item in items:
        name, equals, path = item.partition("=")
        name = name.replace("-", "_")
        if not equals or name not in INPUTS[script]:
            if len(recorded) != 1:
                names = " or ".join(INPUTS[script]) or "none, because this recipe reads no files"
                raise ValueError(f"Use --input name=path. The names here are {names}")
            name, path = next(iter(recorded)), item
        files[name] = Path(path).resolve()
    return files


def build(steps, files, folder):
    """Run every step in a private folder. Return the final GLB."""
    made = None
    for i, s in enumerate(steps):
        out = folder / (f"{i}" if s["script"] == "maps" else f"{i}.glb")
        paths = dict.fromkeys(INPUTS[s["script"]]) | (dict(input=made) if made else files)
        paths |= dict.fromkeys(OUTPUTS, out)
        module = MODULES[s["script"]]
        quietly(s["script"], module.main, command(s["script"], s["settings"], paths))
        made = out
        if s["script"] == "maps":
            made = next(iter(out.glob("*.glb")), None)
            if not made:
                raise ValueError("Set glb to pbr or vertex. Without it there is no GLB")
    return made


def differences(old, new, files):
    """Return {step.setting: [before, after]} for everything that changed."""
    found = {}
    # A new input can bring its own recipe, which adds steps in front.
    for label, a, b in zip(labels(old), old, new[-len(old) :]):
        for name in list(dict.fromkeys([*a["settings"], *b["settings"]])):
            pair = [a["settings"].get(name), b["settings"].get(name)]
            if pair[0] != pair[1]:
                found[f"{label}.{name}"] = pair
        for name, path in files.items() if a is old[0] else ():
            before = a["inputs"].get(name, dict(name=None, sha256=None))
            after = b.get("inputs", {}).get(name, dict(sha256=""))
            if before["sha256"] != after["sha256"]:
                found[f"{label}.{name}"] = [before["name"], path.name]
    return found


def listing(source, made_with, changed_later, steps, photo):
    """Describe the recipe for whoever is about to change it."""
    shown = []
    for s in steps:
        known, settings = options(s["script"]), {}
        for name, value in s["settings"].items():
            settings[name] = dict(value=value)
            if known[name].choices and len(known[name].choices) < 20:
                settings[name]["choices"] = list(known[name].choices)
            if known[name].help:
                settings[name]["help"] = known[name].help
        entry = dict(script=s["script"], settings=settings)
        if s["inputs"]:
            entry["inputs"] = {
                k: dict(name=v["name"], stored_in_glb=k == "source" and bool(photo))
                for k, v in s["inputs"].items()
            }
        shown.append(entry)
    return dict(input=str(source), made_with=made_with, edited=changed_later, steps=shown)


def remake(source, output=None, changes=(), inputs=(), discard_edits=False):
    doc, data = turntable.read_glb(source)
    made_with, steps = read_recipe(doc)
    changed_later = recipe.edited(doc, data)
    recorded = steps[0]["inputs"]
    photo = "source" in recorded and embedded_photo(doc, data, recorded["source"]["sha256"])
    if output is None:
        return listing(source, made_with, changed_later, steps, photo)
    if changed_later and not discard_edits:
        raise ValueError(
            "This GLB was edited after it was made. A rebuild loses those edits. "
            "Add --discard-edits to rebuild it anyway"
        )
    files = supplied(inputs, steps[0]["script"], recorded)
    before = [dict(s, settings=dict(s["settings"])) for s in steps]
    targets = [change(steps, text) for text in changes]
    with TemporaryDirectory() as folder:
        folder, used = Path(folder), dict(files)
        for name, info in recorded.items():
            if name not in files:
                if name != "source" or not photo:
                    known = info["name"] or "file"
                    raise ValueError(
                        f"This model was made from {info['name'] or 'a file'}. "
                        f"Add --input {name}=/path/to/{known}"
                    )
                (folder / "photo").mkdir()
                used[name] = folder / "photo" / (info["name"] or "source.png")
                used[name].write_bytes(photo)
        made = build(steps, used, folder)
        new_doc, new_data = turntable.read_glb(made)
        after = recipe.read(new_doc)["steps"]
        for i, name in targets:
            if name not in after[i - len(steps)]["settings"]:
                raise ValueError(f"{name} has no effect on this model")
        for name in files:
            # A turntable drops its input's name when that file brings its own recipe.
            if name != "input" and name not in after[-len(steps)].get("inputs", {}):
                raise ValueError(f"{name} has no effect on this model")
        changed = differences(before, after, files)
        with new_file(output) as f:
            f.write(made.read_bytes())
    result = dict(
        output=str(output), made_with=made_with, rebuilt_with=recipe.version(), changed=changed
    )
    if not changed:
        result["identical"] = recipe.digest(new_doc, new_data) == recipe.digest(doc, data)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("source", type=Path, help="GLB made by an ArtIfexia3D script")
    p.add_argument("output", type=Path, nargs="?", help="New .glb. Leave out to list settings")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="Change one setting. Repeat for more")
    p.add_argument("--input", action="append", default=[], metavar="[NAME=]PATH",
                   help="Supply a file that the recipe names, or swap it")
    p.add_argument("--discard-edits", action="store_true",
                   help="Rebuild a file that was edited after it was made")
    a = p.parse_args()
    if not a.output and (a.set or a.input or a.discard_edits):
        p.error("Add a fresh .glb path for the result")
    if a.output and (
        a.output.suffix.lower() != ".glb" or a.output.exists() or a.output.is_symlink()
    ):
        p.error("Choose a fresh .glb path")
    try:
        info = remake(a.source, a.output, a.set, a.input, a.discard_edits)
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
        p.error(str(exc))
    except RecursionError:
        p.error("The GLB is nested too deeply")
    except MemoryError:
        p.error("Not enough memory for this input")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
