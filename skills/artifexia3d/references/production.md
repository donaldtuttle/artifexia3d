# Finishes and productions

Two tools change how a model looks without touching its shape or motion:

| Request | Tool |
| --- | --- |
| One new look for a GLB | `finish.py` |
| Every finish of a product line | `variants.py` |

Both work on any GLB, including exports from KeyShot, Maya or MoI3D.

## Change a finish

```sh
python3 -B scripts/finish.py /work/bottle.glb /work/bottle-rust.glb --materials '{"Body":{"color":"#A8432B","roughness":0.34}}'
python3 -B scripts/finish.py /work/bottle.glb /work/bottle-brass.glb --materials '{"Brass":{"color":"#C9A35B","metallic":1,"roughness":0.24}}' --parts '{"Lid":"Brass"}'
```

- `materials` goes by material name. Values you leave out stay as they are. A new name creates a material.
- `parts` gives a part, and everything below it, a material by name.
- `inspect_glb.py` lists part names. An unknown material name makes `finish.py` list the known ones.

| Value | Range |
| --- | --- |
| color, glow_color | #RRGGBB |
| metallic, roughness, clearcoat, clearcoat_roughness, transmission, opacity | 0 to 1 |
| ior | 1 to 3 |
| glow | 0 to 1000. 10 to 30 blooms |
| plain | true removes the material's textures |

- On a textured material, a color tints the texture. Add `"plain": true` for a flat color.
- It changes values, not pictures. For other label artwork, export another GLB and list it as a variant.
- A finish that no visible part uses is refused.

## Build a product line

A production file describes products, finishes, cameras, lighting and outputs. This skill reads `products` and leaves the rest alone.

```json
{
  "schema": "artifexia-studio/1",
  "products": {
    "bottle": {
      "file": "bottle.glb",
      "variants": {
        "rust": {"materials": {"Body": {"color": "#A8432B", "roughness": 0.34}}},
        "brass-cap": {"materials": {"Brass": {"color": "#C9A35B", "metallic": 1, "roughness": 0.24}}, "parts": {"Lid": "Brass"}}
      }
    }
  }
}
```

```sh
python3 -B scripts/variants.py /work/plan.json /work/ready.json
```

- It writes `bottle-rust.glb` and `bottle-brass-cap.glb` beside the base model, and a new production file with a checksum for every asset.
- Run it again after adding a finish. Files that match their checksum stay. A file it does not know is never replaced.
- `baked` in the ready file records the finish and the base model that each GLB was built from. If you change either, `variants.py` and Export Viewer refuse the old GLB. Move it away and run `variants.py` again on your own plan, not on the ready file with its old checksums.
- Keep the base model beside its finishes. Export Viewer compares it in every run.
- A finish without any settings left is refused too. To go back to the base model, remove its `file`, `sha256` and `baked`. To keep the GLB as a model of its own, remove only `baked`.
- Every finish keeps its recipe, so `remake.py` can change it later. Then remove its `sha256` from the file, move the old GLB away and run `variants.py` again.

## Hand over to Export Viewer

If the Export Viewer skill is available, give it `ready.json`. Its `produce.py` renders every combination, checks each picture and refuses assets that changed. Its production guide covers cameras, lighting, outputs, limits and corrections.

Before the handover:

1. Run `inspect_glb.py` on the base model. Fix holes, flipped faces and floating parts here. The renderer cannot.
2. Name the parts and materials that a brief may mention, such as `Lid` or `Label`.
3. Build embedded cameras, motion and the matching HDR here. Leave fog, sun, glow and framing to the renderer.
4. For a custom Radiance HDR, run `hdri_handoff.py` and pass its starting shot to Export Viewer’s `render.py --shot`. Keep this separate from the batch production file. See [HDRI from a render](hdri-from-render.md#6-hand-over-to-export-viewer).
