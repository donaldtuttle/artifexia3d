# City styles

A style is one Python file, `scripts/city_NAME.py`. `city.py` lists it under `--style NAME` if it has a `PRESET` and a class `Style`. Nothing else has to change, and `remake.py` knows it too. NAME uses small letters, digits and underscores.

## Start small

This complete style makes a desert town. It keeps the modern buildings and changes colors and ground:

```python
"""A sandstone town in the desert, without towers."""

import city
import city_materials as looks

PRESET = dict(
    seed=5, radius_m=320, extent_m=700.0, core=0.0, avenues=5, block_m=80.0, avenue_m=14.0, street_m=9.0, organic=0.9, trees=150,
    midtown_colors="#D9B98A,#C9A06C", house_colors="#E3C79A,#D2AE7C,#EAD7B5", industry_colors="#B89468",
)


class Style(city.Modern):
    def paint(self, look, walls, rng):
        sand = {"Land": "#D8B684", "Grass": "#CFAE7C", "Paving": "#C8A878", "Shingles": "#B98F5E", "Flat roofs": "#D8BE94"}
        if look in sand:
            return looks.ground(rng, sand[look], 0.06, 0.95, 512)
        return super().paint(look, walls, rng)
```

`PRESET` holds defaults for any setting of `city.py` except `style`. Settings that the user types win.

## What a style can replace

| Method | Task |
| --- | --- |
| `paint(look, walls, rng)` | Return the maps of a material, or None if `dress` finishes it. `walls` maps facade names to style and color |
| `dress(doc, data, look, material)` | Finish a material without maps, such as neon or smoke |
| `strength(look)` | Brightness of a light map |
| `erect(m, owner, kind, wall, lot, bays, floors, rng)` | Model one building. Return its height in meters |
| `plaza(m, lot)` | Fill the round block in the center |
| `trees(m, spots, rng)` | Plant trees at `[x, z, height]` spots |
| `furnish(m)` | Add fixed things between the buildings |
| `complete(doc, data, write)` | Add landmarks and moving parts. `write(meshes)` stores them and returns their nodes |
| `facts` | A dict of notes for the `City route` node, such as counts |

Streets, blocks, lots, sidewalks, trees, splitting into parts and rebuilding come for free.

## Which class to build on

- `city.Modern` for new colors, facades or building shapes without lights and motion.
- `city_steampunk.Style` for a city with lamps, glowing materials and moving parts. `city_cyberpunk.py` does this and is the best example to read.

`city_steampunk.py` also has the modeling helpers: `lathe`, `tube`, `solid`, `box`, `loft`, `panel`, `band`, `slope` and `plume`.

## Rules that keep a city sound

- Work in meters with +Y up. Streets lie at 0 and lots at `city.KERB`.
- Stay inside `lot.quad`. `lot.face` points to the street and `lot.side` along it.
- Draw all chance from the `rng` that a method gets, or from `self.dice(number)`. Otherwise rebuilds differ.
- Put building parts under `owner`, so splitting works. Use walls of whole bays and stories, so windows are never cut.
- A band or roof with a closed top glows over its whole area. Keep neon below the roof.
- Move nodes with `self.move`, which also gives them a resting place and respects `--motion off`.
- Use invented names, letters and pictures on signs.

## Check it

1. Build three seeds and `--lit 0`.
2. Run `inspect_glb.py` on each and fix its warnings.
3. Rebuild one with `remake.py` and look for `"identical": true`.
4. Build with `--split building`.
5. Look at it from the sky and from the street in a renderer.

## Use a style without installing it

Put the file in any folder and name that folder:

```sh
ARTIFEXIA3D_STYLES=/path/to/styles python3 -B scripts/city.py /work/desert.glb --style desert
```

`remake.py` needs the same variable. A style file is a program, so read one from a stranger before you run it. To keep a style for good, add it to `scripts/` and install the whole skill again.
