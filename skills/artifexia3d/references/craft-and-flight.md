# Craft, canyons and chase cameras

These tools work in **meters**, unlike the millimeter product tools. +Y is up. A craft's nose points to -Z and its right side to +X. Run from the folder containing `SKILL.md`.

| Request | Tool | Output |
| --- | --- | --- |
| Model a ship, jet, drone or vehicle | `hardsurface.py` | GLB |
| Engine flames or exhaust glow | `plume.py` | GLB |
| River canyon with rock layers, arches and boulders | `canyon.py` | GLB |
| Rocks, or copies of any object, over the ground | `scatter.py` | GLB |
| Fly a craft with a chase camera | `flight.py` | GLB |
| Another camera that follows any part | `follow_camera.py` | GLB |
| Space or alien sky | `space_sky.py` | HDR |
| Engine sound that matches the flight | `flight_audio.py` | WAV |

`shapes.py` is a library. Import it when a request needs a shape that the tools lack.

## Full example

```sh
python3 -B scripts/hardsurface.py /work/craft.glb
python3 -B scripts/canyon.py /work/land.glb --seed 11
python3 -B scripts/flight.py /work/land.glb /work/fly.glb --craft /work/craft.glb --climb 318
python3 -B scripts/plume.py /work/fly.glb /work/fly-hot.glb
python3 -B scripts/space_sky.py /work/sky.hdr --flight /work/fly-hot.glb
python3 -B scripts/flight_audio.py /work/fly-hot.glb /work/fly.wav
python3 -B scripts/inspect_glb.py /work/fly-hot.glb /work/views.png
```

- Inspect the craft alone first. It is too small to see in a view of the whole canyon.
- Add flames **after** the flight. They then loop with it and stretch in turns.
- The canyon takes a minute or two and makes a file near 40 MB. Try ideas with `--grid 256 --texture 1024`.
- Open the GLB and HDR together in Export Viewer. Show the HDRI and turn on bloom. Its camera follows by itself.

## Model a hard-surface craft

### How to think about the form

1. **Fix the size and the axes.** Choose length and wingspan before any shape.
2. **Set the main body** with one loft of 6 to 9 sections. Get the side view right first.
3. **Place the large shapes:** wings, engines, fins. Overlap them into the body. Do not try to weld them.
4. **Break up the surface** with a spine, raised panels and dark openings. Use three sizes of detail: large, medium and small.
5. **Add color last.** Use one main color, one dark, one metal and one small accent. Put the accent where the eye should go.
6. **Design for the camera.** A chase camera sees the top and rear, so put the detail there.

### The four shapes

| Shape | Numbers | Good for |
| --- | --- | --- |
| `loft` | Sections of `[z, x, y, half width, half height, power]` | Body, canopy, engine pods, intakes |
| `blade` | Stations of `[x, y, z of front edge, chord, thickness]` | Wings, fins, tailplanes |
| `box` | `[x0, x1, y0, y1, z0, z1]` plus `taper` | Panels, spines, vents |
| `ring` | Center `[x, y]` plus a closed `profile` of `[z, radius]` | Nozzles, collars, trim |

### Loft advice

- **Power sets the character.** 2 is round. 2.5 to 3.5 is a soft box, like a fuselage. Above 5 is nearly square.
- Raise the power along the body: round at the nose, boxier at the middle.
- End the nose with a very small section instead of a point. This avoids pinched shading.
- Put sections closer together where the outline curves. Two are enough for a straight run.
- Move `y` between sections to droop a nose or raise a tail.
- A canopy is a second loft, sunk partly into the body, in glossy near-black.

### Wing advice

- Move `z` back along the span for sweep. Shorten the chord for taper.
- Lower `y` toward the tip for a predatory look. Raise it for a friendly or glider look.
- Real wings are thin: use a thickness near 5 to 8% of the chord.
- For a color band, start a new blade exactly where the last one ends, with the same numbers. Make it a hair thicker, so the surfaces do not flicker together.
- Use `"thick": "x"` for upright fins. Lean them outward by moving `x`.

### Shading advice

- `crease` is the angle, in degrees, below which faces blend. Use about 28 for bodies, 34 for mixed shapes and 50 for canopies.
- If a smooth part looks faceted, raise it. If a panel edge looks soft, lower it.
- Painted metal: metallic 0.1, roughness 0.36. Bare metal: 0.9 and 0.32. Glass-like: 0 and 0.05.
- `glow` makes a part emissive. 10 to 30 blooms. It lights nothing around it.

### Change or replace parts

```sh
python3 -B scripts/hardsurface.py /work/racer.glb --accent-color '#00A8E8' --parts '{"Canards":null,"Pod":{"mirror":true,"color":"dark","shapes":[{"loft":[[-2,5,-0.9,0.1,0.1,2],[0,5,-0.9,0.3,0.3,2],[3,5,-0.9,0.1,0.1,2]]}]}}'
```

- `null` removes a preset part. A known name changes only the settings you give. A new name adds a part.
- `--preset none` starts empty. Several shapes can share one part.
- `mirror` copies a part to the other side. Model the right side, at positive X.
- `{"Exhaust":{"mirror":true,"exhaust":[x,y,z,radius]}}` marks where flames start.
- Parts overlap, like a display model. The result is not one printable solid.
- To fly a model from Maya or MoI3D, export a GLB with the nose at -Z. Skip this tool.

## Engine flames

`plume.py` nests cones inside one another. Each fades to nothing at its tip, through vertex opacity.

- **Outer cones:** wide, long, blue and nearly invisible.
- **Inner cones:** narrow, short, white and very bright.
- **Outline:** it swells slightly after the nozzle, then narrows to a point.
- **Flicker:** smoothed random length. Width moves far less, or the flame looks like jelly.
- **Turns:** flames stretch with the bank angle.

| Look | Settings |
| --- | --- |
| Blue jet (default) | `--length 12` |
| Afterburner | `--length 18 --outer-color '#FF6A1E' --core-color '#FFF2C8' --flicker 0.2` |
| Ion drive | `--length 5 --outer-color '#35F0D0' --flicker 0.02` |
| Idle | `--length 3 --strength 0.4` |

- Without markers, name the nozzle parts: `--part 'Nozzle L,Nozzle R'`. Flames leave their +Z side.
- If steps show in a close-up, raise `--shells`.
- No flame is visible without bloom or a dark background. It makes no smoke, heat haze or light on other objects.
- KeyShot import of vertex opacity and emissive strength is untested.

## Canyons

How `canyon.py` builds the land:

1. **Route first.** The river is a circle with whole-numbered waves added. It always closes.
2. **Carve by distance.** Ground height blends from river bank to mountain, by distance from the river.
3. **Roughen the walls, not the floor.** Gullies and spurs fade out near the river. This avoids a racetrack look and keeps a clear lane.
4. **Ledges and color share one height.** Rock bands then line up around the whole canyon.
5. **Split the detail.** The mesh holds the large form. The normal map holds only what the mesh cannot.
6. **Spend the grid where it matters.** 85% covers the canyon. The rest stretches to the horizon.

- Smaller `--wall-m` gives steeper walls. `--bends` sets how hard the flight turns.
- Arches flare at the base and continue underground. Loose rocks hide the join.
- The ground is one height field, with no caves or overhangs. Water is flat and still, and reflects only the sky.
- One texture covers everything, so ground close to the camera looks soft.

### Your own river

Draw the river as a closed loop of points, at least four, in meters around 0, 0.

```sh
python3 -B scripts/canyon.py /work/land.glb --route /work/route.json --arches 0.3,0.7 --masks /work/masks
```

```json
{"points": [[520, -60], [430, 250], [60, 560], [-330, 260], [-600, 120], [-120, -520], [300, -300]]}
```

- A smooth curve runs through every point. The GLB stores it, so `flight.py` follows it and `remake.py` needs no file.
- Keep neighboring bends farther apart than twice `--wall-m`, or their walls merge.
- `--masks` saves rock, dust, snow and water as grayscale PNGs, plus 16-bit height. They share the land's UVs and add up to white. Use them to blend your own materials in KeyShot or Maya. `height.txt` has the scale.

## Scatter

```sh
python3 -B scripts/scatter.py /work/land.glb /work/rocky.glb --ground Canyon --count 500 --size-m 7 --spacing-m 7 --route-gap-m 34 --route-reach-m 120 --slope-max 28 --zones '{"keep_out":[[430,250,60]]}'
```

- It makes its own stones. `--item /work/crate.glb` copies any still GLB instead. Copies share one mesh, so the file stays small.
- `--route-gap-m` keeps a lane free along the river. `--route-reach-m` keeps copies near it.
- `zones` takes circles of `[x, z, radius]`. `keep_out` stays empty. With `only`, everything lands inside.
- The rules apply to the middle of each copy. Add half its size to gaps that matter.
- Scatter **before** the flight, so the flight checks its distance to every copy.

## Flight and chase camera

`flight.py` follows the canyon river, or an oval or figure eight over any other landscape.

- **Clearance is measured on the real banked craft,** wingtips included, at every key. The path rises where needed.
- Arches, rocks and all other meshes count as obstacles. A near miss stops the run and names the object and time.
- The finished GLB stores speed, bank and closest distances in the `Craft flight` node's extras. Report those numbers, not guesses.
- `--route` flies your own loop. With `[x, y, z]` points it also follows your heights, and still rises where the ground needs it.
- The clip stores a list of `events`: each arch or object passed, the highest point and the hardest turn. `flight_audio.py` places its sounds by that list, and Export Viewer shows those frames on its contact sheet.
- For a landscape in another scale, set `--craft-length`, `--altitude` and `--clearance` in its meters.

What makes a chase camera feel alive:

- **It is late.** It reacts a few frames after the craft.
- **It rolls less than the craft,** about 40%. Full roll feels glued on. No roll feels like a drone shot.
- **It swings wide** on the outside of turns.
- **It looks ahead,** at a point between the craft and the route in front.
- **Distance varies** slowly, by about 20%.
- **Shake is tiny.** If you notice it, halve it.

Banking is for looks, not physics. The camera checks its height and obstacles but can still lose sight of the craft behind a wall, so watch the result.

## Follow any part

`follow_camera.py` adds a camera to any GLB, as often as you like. Each effect has its own setting.

```sh
python3 -B scripts/follow_camera.py /work/fly.glb /work/fly-side.glb --target "Craft flight" --name "Side camera" --side 0.7 --height 0.1 --distance 1.3 --lag 0.2 --look-ahead 0.25 --bank 0.3 --shake 0.002 --clearance 2
```

| Setting | Effect |
| --- | --- |
| `--view path` | Stays behind the direction of travel. Default |
| `--view part` | Stays behind the part's own +Z side, so it turns with a lid or dial |
| `--view world` | Keeps one direction. Use it for a part that stands still |
| `--distance`, `--height`, `--side` | Place, in sizes of the target |
| `--lag` | Seconds that it reacts late |
| `--look-ahead` | Seconds that it aims ahead |
| `--bank` | Share of the target's roll that it copies |
| `--shake` | Hand-held movement |
| `--clearance` | Stops if the camera comes closer than this to other parts, in meters |

- If the target's motion loops, so does the camera.
- The camera joins the existing clip, so players keep both in step.
- `--clearance` measures to points and face centers. On large flat faces, allow extra room.

## Sky and sound

- `--flight` places the planet ahead of the highest point of the flight, and the sun to its side. By default it aims for Export Viewer, which turns imports a quarter turn.
- For three.js and other viewers that keep the file's own axes, add `--viewer gltf`. If the planet still misses, the viewer maps panoramas differently, so rotate the HDR there.
- Use the printed `sun_direction` for a matching light. It is valid only in the viewer that the sky was made for.
- `flight_audio.py` bends the engine with the bank, pans with the turns, fades canyon echo as the craft climbs, and adds a rush at each pass in the event list. `--music 0` removes the chords.
- The GLB holds no sound. Combine the video and WAV when encoding.

## Change a finished flight

```sh
python3 -B scripts/remake.py /work/fly-hot.glb /work/longer.glb --set plume.length=18 --input /work/craft.glb
```

`remake.py` needs the craft file again, because only its checksum is stored. To redesign the craft, change `craft.glb` first, then supply the new one. Sky and sound are separate files. Run their commands again.
