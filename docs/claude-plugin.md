# ArtIfexia3D

Build editable 3D products, PBR textures and lighting rigs from a description or a reference image. Export a GLB at a specified scale, inspect its geometry and rebuild it with one setting changed.

## Try it in Claude

Open a chat with code execution and file creation enabled. Select **ArtIfexia3D** from the **+** or **/** menu. In Claude Code, type `/artifexia3d:artifexia3d` followed by your request.

> Make a 38 mm fluted aluminum knob with a 6 mm bore. Return a GLB and four inspection views. Check for holes and flipped faces.

Keep the GLB for your next request.

> Rebuild the knob with an 8 mm bore. Keep the outer dimensions and finish unchanged.

The model stores the settings used to build it. For a project that used an external texture or recording, keep that source file too.

## Set up a local Python environment

The tools require Python 3.10 or newer. In the environment Claude uses to run the scripts, install the dependencies.

```sh
python3 -m pip install pillow numpy scipy
```

The [workflow guide](skills/artifexia3d/SKILL.md) covers inspection, materials, lighting and animation. See the [project on GitHub](https://github.com/donaldtuttle/artifexia3d) for examples and the [latest release](https://github.com/donaldtuttle/artifexia3d/releases/latest) for updates.

Created by [Donald Tuttle](https://github.com/donaldtuttle). Distributed under the [MIT license](LICENSE).
