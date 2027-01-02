# ArtIfexia3D changelog

See the [README](README.md#scope-and-verification) for earlier upgrade notes.

## [1.10.0](https://github.com/donaldtuttle/artifexia3d/releases/tag/v1.10.0)

- Extend a render into a 360° environment with camera measurement, two perspective examples, panorama completion and optional EXR output. The [HDRI guide](skills/artifexia3d/references/hdri-from-render.md) explains the limits of estimated lighting and reconstructed areas.
- Generate a sphere GLB, starting shot and light report with `hdri_handoff.py`. Use Export Viewer skill v1.1.2 for directional raster shadows.
- Include the ribbed drum settings in the Claude plugin and both standalone archives. Only the new HDR tools require OpenCV.

## [1.9.1](https://github.com/donaldtuttle/artifexia3d/releases/tag/v1.9.1)

- [PR #19](https://github.com/donaldtuttle/artifexia3d/pull/19) updates `product_lighting.py` to fit the camera and light rig to the resting product and sampled motion in each existing clip. Run `motion.py` before `product_lighting.py`.
- Camera fitting now accounts for opposite-sign rotation keys, stepped motion, cubic tangents and short movements between evenly spaced samples.
- Rebuilding a previously animated and automatically lit model may change its framing. Named cameras retain their rest pose. See the [product guide](skills/artifexia3d/references/product-workflows.md#physical-light-rigs) for sampling limits.

## 1.9.0

[Version 1.9.0](https://github.com/donaldtuttle/artifexia3d/releases/tag/v1.9.0) combines the city features developed in 1.7.0 through 1.9.0.

- Added a cyberpunk city with neon facades, moving air cars, advertising barges, a holographic whale and two embedded cameras.
- `city.py` discovers `city_NAME.py` styles alongside the scripts or in the directory specified by `ARTIFEXIA3D_STYLES`. The [style guide](skills/artifexia3d/references/city-styles.md) includes a working example.
- `remake.py` can switch city styles while preserving the street plan. Keep the original style file with the GLB for reproducible rebuilds.
- The Claude plugin, standalone skill and ZIP include the same skill files and [citygen attribution](THIRD_PARTY_NOTICES.md).

## 1.8.0

- Added a steampunk city with a clock tower, animated gears, trains and airships.
- Added `night_sky.py` for HDR night environments with controls for moonlight, stars, glow and smog.
- Use `--motion off` to park moving parts before adding a flight.

## 1.7.0

- Added `city.py` and `city_materials.py` for seeded street layouts, districts, buildings and textured facades. Split the GLB by district, block or building.
- Added city recipes and boulevard routes for rebuilding scenes and planning flights.
