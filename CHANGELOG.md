# ArtIfexia3D changelog

[Version 1.9.0](https://github.com/donaldtuttle/artifexia3d/releases/tag/v1.9.0) combines the city features developed in 1.7.0 through 1.9.0. See the [README](README.md#scope-and-verification) for earlier upgrade notes.

## 1.9.0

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
