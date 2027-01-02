# ArtIfexia3D

Build editable 3D products, PBR textures and lighting rigs from a description or a reference image. Export a GLB at a specified scale, inspect its geometry and rebuild it with one setting changed.

## Try it in Claude

Open a chat with code execution and file creation enabled. Select **ArtIfexia3D** from the **+** or **/** menu. In Claude Code, type `/artifexia3d:artifexia3d` followed by your request.

> Make a 38 mm fluted aluminum knob with a 6 mm bore. Return a GLB and four inspection views. Check for holes and flipped faces.

Keep the GLB for your next request.

> Rebuild the knob with an 8 mm bore. Keep the outer dimensions and finish unchanged.

The model stores the settings used to build it. For a project that used an external texture or recording, keep that source file too.

## Build a city

> Build a steampunk city with seed 42, a clock tower and a moving train. Return the animated GLB and a separate night HDR. Keep the street plan and make a second version with the train parked for a camera flight.

The [city guide](skills/artifexia3d/references/craft-and-flight.md#cities) covers the modern, steampunk and cyberpunk styles. Open the GLB in [Export Viewer](https://donaldtuttle.github.io/Export-Viewer-Web/) and load the HDR for lighting. Keep any [custom style](skills/artifexia3d/references/city-styles.md) with the project for future rebuilds.

## Prepare a custom environment

> Extend this render into a 360° HDR and identify the estimated lighting and reconstructed areas. Prepare three lighting spheres, the light report and a matching shot for Export Viewer.

Follow the [HDRI guide](skills/artifexia3d/references/hdri-from-render.md). For a full 2:1 Radiance HDR, start directly with `hdri_handoff.py`. Use Export Viewer skill v1.1.2 or later for the raster sun and shadow settings.

## Set up a local Python environment

The tools require Python 3.10 or newer. In the environment Claude uses to run the scripts, install the dependencies.

```sh
python3 -m pip install pillow numpy scipy
```

The render-to-HDR and lighting handoff tools also use `opencv-python-headless`. Install `OpenEXR>=3.3` for optional EXR output or `mitsuba` to render the spheres independently.

The [workflow guide](skills/artifexia3d/SKILL.md) covers inspection, materials, lighting and animation. See the [project on GitHub](https://github.com/donaldtuttle/artifexia3d) for examples and the [latest release](https://github.com/donaldtuttle/artifexia3d/releases/latest) for updates.

Created by [Donald Tuttle](https://github.com/donaldtuttle). Distributed under the [MIT license](LICENSE). See the [third-party notices](skills/artifexia3d/THIRD_PARTY_NOTICES.md) for citygen attribution.
