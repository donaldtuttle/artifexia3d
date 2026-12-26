# ArtIfexia3D

Build a material, a 3D sample and the studio lights to inspect it. ArtIfexia3D combines an agent skill with local Python tools for texture processing, procedural modeling and image-based lighting.

[View on skills.sh](https://skills.sh/donaldtuttle/artifexia3d/artifexia3d) · [Skill instructions](skills/artifexia3d/SKILL.md) · [Material guide](skills/artifexia3d/references/materials.md) · [Procedural studio](skills/artifexia3d/references/studio.md)

```sh
npx skills add donaldtuttle/artifexia3d --skill artifexia3d
```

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
python3 scripts/maps.py linen.png sample --preset fabric --wrap --workflow openpbr --glb pbr --layers sheen --relief-mm 0.3
python3 scripts/studio.py studio softbox.hdr --rotate 35
```

Use --help on each script for controls. The Python helpers run locally. Host agents may have their own data handling policies.

## Scope and verification

Photo-derived masks are artistic estimates. MaterialX, USD, KeyShot wiring and animation are guided workflows. Host integration, rendering and measured material recovery are outside the local exporters. OBJ files carry geometry and UVs. GLB is the self-contained preview format.

Seven sample GLBs passed Khronos glTF Validator with zero errors and warnings. A rectangular test produced informational non-power-of-two notices. A 2000 × 1000 HDR was decoded to floating point and retained values above 1. Tests also checked alpha, ORM order, gloss inversion, ZIP integrity, edge matching and U3M path handling. These checks do not establish compatibility with every renderer.
