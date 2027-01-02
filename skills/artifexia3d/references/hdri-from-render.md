# Close a single render into a 360 HDR environment

Use this workflow to extend a single 8-bit sRGB render into a 360° environment. Reproject the source into the front view and reconstruct the missing areas. Describe which areas were synthesized and which light intensities are estimates. For a new scene from text, or for a style reference only, use [Environments and backplates](backplates.md).

Install `opencv-python-headless` alongside the core dependencies. Add `OpenEXR>=3.3` for half-size EXR output or `mitsuba` for a separate sphere render. To start from an existing 2:1 Radiance HDR, [skip to the handoff](#6-hand-over-to-export-viewer).

## 1. Classify the source

| Source | Signs | Tool |
| --- | --- | --- |
| Perspective, parallel side walls | Straight floor lines, both walls share one vanishing point | `scripts/hdri_parallel_walls.py` as the starting point |
| Perspective, angled side walls | Each wall has its own vanishing point | `scripts/hdri_converging_walls.py` as the starting point |
| Panorama slice | Straight edges bow, a round building bulges, horizon is level | `scripts/hdri_close.py` with a JSON file |

The two wall scripts are worked examples. Their constants were measured on one render each. Copy the script into the project with `hdri_core.py`, `files.py` and `radiance.py` from the same scripts folder. Replace the measurements using step 2. They are not general tools. `hdri_close.py` is general for slices wider than 180 degrees.

Never load a slice as a full panorama because it looks like one. Its aspect ratio proves nothing. Measure it.

## 2. Measure

```sh
python3 -B scripts/hdri_measure.py lines 0,57,308,272 1518,272,1792,78
python3 -B scripts/hdri_measure.py drum --horizon 640 --left 420 --right 1375 --center-top 105 --edge-top 385 --image-width 1792
python3 -B scripts/hdri_measure.py floor render.png floor.png --cx 897 --horizon 640 --px-per-deg 8
python3 -B scripts/hdri_measure.py wall render.png wall.png --cx 896 --horizon 645 --focal 896 --vp 560 --side left
```

- Lines that are parallel in the scene meet at the vanishing point. Its row is the horizon. Measure each wall separately. If the two points differ by more than about 100 pixels, the walls are not parallel.
- Floor and wall lines of a generated image rarely agree exactly. Use a compromise horizon and keep each wall's own edge lines for sampling.
- One vanishing point does not reveal the focal length. Assume 90 degrees across (`focal = width / 2`) and tell the user.
- For a round building, `drum` tests which scale makes its outline a real cylinder. Read `within_3_percent`. The range is often wide, so confirm with the floor view and report coverage as an estimate.
- In the floor view, joints must be straight. In the wall view, seams must be vertical and bands level. If not, fix the camera before building anything.
- Read joint positions, wall seams, bands and columns from these views. The extension lines up with them.

## 3. Find the light

- **Visible fixtures:** mask each group with a box or polygon and give it its own gain. Use about 40 to 70 for lines and strips, 10 to 25 for broad glows. Keep floor reflections outside the mask.
- **No fixtures:** compare lit and unlit faces, shadow direction and the brightest sky. Place one soft source that agrees with all of them, outside the frame if necessary. State its azimuth and elevation.
- Intensity above white is an estimate, because clipped pixels contain no measurement. Aim for a peak of 50 to 150 and a mean radiance of 0.3 to 0.5.
- Neutralize colored fringes around lights, or they tint every reflection.

## 4. Close the sphere

- **Walls that reach the frame edge:** continue the same plane. Fold the render's own panels where its resolution is enough. Close to the camera it usually is not, so generate matching material there and line up the seams.
- **Rear:** angled walls meet on their own. Parallel walls can use the front turned 180 degrees, which avoids a mirror image. An open scene can reflect its crop edges.
- **Floor:** continue the measured joints. Keep a large plain area under the camera.
- **Floor reflections:** mirror about the wall base, not the horizon, because the camera stands above the floor.
- **Sky and poles:** fill in polar space so nothing pinches. Fade the render's sky over at least 70 rows.
- **Vignette:** lift dark frame corners before extending them, or they become patches in reflections.

Reflected areas repeat recognizable shapes. Say where they are.

### Settings for hdri_close.py

Start from [ribbed-drum.json](../assets/hdri/ribbed-drum.json). Pixel values refer to the source image.

| Key | Meaning |
| --- | --- |
| `px_per_deg`, `cx`, `horizon` | Camera from step 2. `cx` becomes the image center |
| `emitters` | `box` or `polygon`, `gain`, `threshold` in display values, `tint` |
| `neutralize` | `box`, `amount`, `tint` for fringes |
| `bridge_rows` | `box` and `ramp`. Replaces a dark band near the crop edges by the rows around it. Keep it clear of emitter rows |
| `rear` | `left_to` and `right_to`: source columns that meet behind the camera, `blend_deg` |
| `sky` | `fade_rows` for the zenith, `stars`, `star_peak` |
| `floor` | `fade_rows` for the nadir, `tone`, `joints_x` and `joints_z` in eye heights, `joint_width` |
| `sharpen`, `exposure`, `seed` | Optional |

```sh
python3 -B scripts/hdri_close.py render.png scene.json output/scene --width 4096
python3 -B scripts/hdri_close.py render.png scene.json final/scene --width 8192
```

Draft at 4096. The tool writes `NAME.hdr`, `NAME-preview.jpg` and `NAME.json`, plus `NAME-half.exr` when OpenEXR is installed. Use a fresh output name.

## 5. Test before delivery

```sh
python3 -B scripts/hdri_test.py final/scene.hdr final/check --spheres
```

1. Open the views. Check front against the render, both sides, the rear wrap, zenith and nadir.
2. Open the pushed image, 3 stops up. Look for steps where the render's sky or floor ends.
3. Open the spheres. Check highlight shape, shadow direction and color casts.
4. Read the JSON. A peak far above 150 usually means a wrong mask. `wrap_step_vs_typical` should be near 1 or below.

Then deliver the HDR, the preview and a short note: assumed field of view, what is invented, estimated intensities, and which renderer was actually used for the test.

## 6. Hand over to Export Viewer

```sh
python3 -B scripts/hdri_handoff.py final/scene.hdr final/scene
```

This takes a 2:1 equirectangular Radiance RGBE file (`-Y +X`) and writes three spheres in a GLB, a starting shot and a light report. The viewer also accepts EXR for rendering. Use the original HDR for this analysis. Run the next command from the Export Viewer skill, using absolute paths to the same project files.

```sh
python3 -B scripts/render.py --runtime RUNTIME --model final/scene-spheres.glb --hdr final/scene.hdr --shot final/scene-shot.json --output final/scene-check.png
```

- The shot sets `hdriRotation` to 90. Without it, the viewer's front camera looks 90 degrees left of the image center. Measured in v1.0.1.
- To orbit and keep the same background, add the same number of degrees to `azimuth` and `hdriRotation`.
- The viewer's ground shadow follows its key light, not the HDR. The shot aims a nearly dark `sun` along the HDR's light so the shadow falls correctly. When orbiting, turn its direction too. Shadow strength follows `directionality`, and even light gets contact shading only. This needs an Export Viewer skill with the `sun` distance fix (1.1.2). In 1.1.1 a `sun` in a product shot removes the light and its shadow.
- Use NumPy and raster mode (`samples: 0`) when the shot includes `sun`. For path tracing, omit `sun` and let the environment provide the light.
- Swap in the product GLB and keep the shot file with `--shot`. The sphere render’s `--replay` record is tied to its own GLB. Exposure is a starting point for a 50% grey surface facing the camera.
- `directionality` below about 0.2 means even light from all sides. Add a light there, or matte objects look flat.
- Render at this stage instead of using `hdri_test.py --spheres` if Export Viewer is available. It shows the renderer that will make the final.

The environment file, its seams and its light intensities belong here. Exposure, rotation, added lights, bloom, fog and framing belong to the viewer.

## Notes for KeyShot

- The source is at the center of the image. Rotate the environment rather than editing the file.
- At brightness 1 these scenes are low key. Start at 1.5 to 3.
- If strips surround the scene evenly, matte objects look flat. Add one pin in the HDRI Editor.
- Long lenses enlarge the source's own resolution. Use the original render as a backplate, or depth of field.
