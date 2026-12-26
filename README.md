# ArtIfexia3D

Build a material, a 3D sample and an environment with a matching camera view. ArtIfexia3D combines an agent skill with local Python tools for texture processing, procedural modeling and image-based lighting.

[View on skills.sh](https://skills.sh/donaldtuttle/artifexia3d/artifexia3d) · [Skill instructions](skills/artifexia3d/SKILL.md) · [Material guide](skills/artifexia3d/references/materials.md) · [Procedural studio](skills/artifexia3d/references/studio.md) · [HDRI & Backplate](skills/artifexia3d/references/backplates.md)

## Install or update

The public skill is version **1.0.1** and uses the [MIT License](LICENSE). Install it in your project, then install the Python dependencies in a Python 3.10+ virtual environment.

```sh
npx skills add donaldtuttle/artifexia3d --skill artifexia3d
python3 -m pip install pillow numpy scipy
```

To update an existing project install, run this from the project root. For a global install, replace `-p` with `-g`.

```sh
npx skills update artifexia3d -p
```

**Upgrading from an unversioned copy?** Re-export older PBR GLBs from the original inputs. Remove any green-channel flip you added to compensate for inverted relief. Standalone PNGs, vertex-color GLBs and OBJs are unaffected by that fix. [See the lighting comparison](#pbr-glb-relief-check).

**New in 1.0.1**

- Re-export WAV-driven tori to use the loudest sample across all channels in each segment. The radius follows the smoothed peaks.
- U3M reports include image paths regardless of extension. Failed map exports leave no partial output folder.
- If you automate the scripts, handle exit code 2 for invalid input. Earlier versions returned 1 for some of these errors.

## HDRI & Backplate

> Create a dawn panorama of an empty alpine overlook with a wide stone foreground. Give me a matching backplate for a product render using a 24 mm lens on a 36 mm sensor.

Use a host image generator for scenic concepts or start with your own 2:1 panorama. The local projector samples the source directly. Change the lens or look around the same scene without regenerating the surroundings.

| Input | Result |
| --- | --- |
| sRGB panorama (PNG or JPEG) | Clean perspective PNG, camera settings and a review sheet |
| Linear Radiance panorama (.hdr) | The same outputs plus a linear RGBE backplate |
| Either source with --check-only | Framing, horizon, seam and pole views with camera metadata |

Backplates default to 2000 × 1000. Match another render size with --width and --height. A flat photograph can guide a new scene. It cannot supply unseen directions. A display-range concept cannot reproduce the radiance of a captured HDR environment.

## Try it

> Use ArtIfexia3D to turn this fabric photo into a 240 mm wide swatch. Keep the full rectangle. Give me OpenPBR maps, a displaced GLB with sheen and an HDR softbox environment.

> Turn my WAV into a closed torus with amplitude driving the tube radius. Export a vertex-color GLB.

> Inspect both sides of this U3M textile, flag missing images and explain how to reproduce the front in KeyShot.

## What runs locally

| Workflow | Outputs |
| --- | --- |
| Photo and swatch preparation | Proportional resizing, edge blending, repeat preview |
| PBR and OpenPBR | PNG maps, ORM, layer masks, labeled grid and ZIP |
| Material samples | Embedded PBR GLB, vertex-color GLB, UV-mapped OBJ, adjustable relief |
| Procedural textures | Seeded weave, marble and periodic noise |
| Procedural geometry | QOFT-inspired fractal relief, cymatics, torus and WAV-driven forms |
| Lighting | Linear 2:1 Radiance HDR studio environment and tone-mapped PNG |
| U3M | JSON front/back inventory and local texture path checks |

## Run from a checkout

Use Python 3.10+ and a fresh destination for each run. Install dependencies in your preferred virtual environment.

```sh
python3 -m pip install pillow numpy scipy
cd skills/artifexia3d
python3 scripts/studio.py weave linen.png --seed 7
# Inspect linen.png before deriving passes.
python3 scripts/maps.py linen.png sample --preset fabric --wrap --workflow openpbr --glb pbr --layers sheen --relief-mm 0.3 --strength 0 --steps 512
python3 scripts/studio.py studio softbox.hdr --size 4096 --rotate 35
python3 scripts/backplate.py softbox.hdr view --yaw -10 --pitch 15 --hfov 90 --width 1024
```

Use --help on each script for controls. The Python helpers run locally. Host agents may have their own data handling policies.

## PBR GLB relief check

With light from above, the upper slopes of both bumps should brighten. Compare the **old export** (left), **1.0.0** (center) and **displaced geometry** (right).

![The old export lights the lower slopes. The corrected export and displaced geometry both light the upper slopes.](docs/glb-relief.png)

Godot 4.8 imported the three GLBs. A CPU calculation applied the same directional light to the imported data. The old swatch reversed the vertical component of the normal map in viewers that use supplied tangents. The corrected swatch uses `TANGENT.w = +1` with its +Y normal map. Blender 4.3.2 Cycles rendered both versions alike after recalculating tangents.

## Run the tests

From the repository root, run the suite after installing the Python dependencies.

```sh
python3 -B -m unittest discover -s tests -v
```

The mesh test reads the embedded normal texture, UVs and tangent frame from a GLB and checks both axes against displaced geometry. Synthetic panoramas exercise projection across the wrap seam, camera tilt, known lens settings, pole sampling, color interpolation, exposure and HDR file handling. Use the review sheet for visual checks on real scenes. The workflow has not been validated inside KeyShot.

## Scope and verification

Photo-derived masks are artistic estimates. MaterialX, USD, KeyShot wiring and animation are guided workflows. Host integration, rendering and measured material recovery are outside the local exporters. OBJ files carry geometry and UVs. GLB is the self-contained preview format.

Seven sample GLBs passed Khronos glTF Validator with zero errors and warnings. A rectangular test produced informational non-power-of-two notices. A 2000 × 1000 HDR was decoded to floating point and retained values above 1. Tests also checked alpha, ORM order, gloss inversion, ZIP integrity, edge matching and U3M path handling. These checks do not establish compatibility with every renderer.
