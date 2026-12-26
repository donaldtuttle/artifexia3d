# ArtIfexia3D

Turn a material swatch into a set of aligned PNG maps for KeyShot, glTF or OpenPBR. Inspect a labeled contact sheet before wiring the maps into a shader.

```sh
npx skills add donaldtuttle/artifexia3d --skill artifexia3d
```

> Use ArtIfexia3D on this woven fabric photo. Keep the full rectangle, use fine normals, and give me a KeyShot setup and a packed ORM map.

For generated swatches, approve the base color before creating maps. For uploaded photos, start with a flat, evenly lit sRGB image. Inferred relief, roughness and occlusion are artistic starting points. Metalness comes from your material choice.

## Local use from a checkout

Use Python 3 with Pillow, NumPy and SciPy. Choose a new output directory.

```sh
python3 -m pip install pillow numpy scipy
python3 skills/artifexia3d/scripts/maps.py fabric.png fabric_out --detail fine --roughness 0.75
```

The helper writes individual PNGs, a preview and a ZIP. Add `--workflow openpbr` for layer masks and slot aliases. Use `--help` for controls. See the [skill instructions](skills/artifexia3d/SKILL.md) for channel conventions and setup.
