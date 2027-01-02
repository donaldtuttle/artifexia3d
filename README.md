# ArtIfexia3D

[![skills.sh installs](https://skills.sh/b/donaldtuttle/artifexia3d)](https://skills.sh/donaldtuttle/artifexia3d)

**AI agent skill for procedural 3D modeling, PBR materials, studio lighting, animation and product visualization. Integrates with Export Viewer for automated rendering and supports KeyShot, glTF and OpenPBR workflows.**

Describe a product in plain language, from the dimensions of a jar to the way its lid opens. ArtIfexia3D’s local Python tools turn material photos or procedural patterns into editable PBR maps and bundle them with the model in a GLB file at the scale you specify. For KeyShot, you can also create studio lighting and matching backplates from the same HDRI.

[Downloads](#install-or-update) · [Procedural cities](#procedural-cities) · [Install with npx](#install-with-npx) · [Run the demo](#run-from-a-checkout) · [Benchmark](#cross-platform-reproducibility) · [View on skills.sh](https://skills.sh/donaldtuttle/artifexia3d/artifexia3d) · [Skill instructions](skills/artifexia3d/SKILL.md) · [MIT license](LICENSE)

## Rendering and companion tools

| Tool | What you can do |
| --- | --- |
| [Export Viewer](https://donaldtuttle.github.io/Export-Viewer-Web/) | Open a GLB in your browser, compare finishes in real time or with path tracing, and record physics and animation. |
| [Export Viewer AI Skill](https://github.com/donaldtuttle/Export-Viewer-Web/tree/main/skills/export-viewer) | Give the skill ArtIfexia3D’s `ready.json` to render every combination of finishes, camera views and lighting setups in a batch and check each image for quality. |
| [KeyShot Python](https://github.com/donaldtuttle/Unofficial_KeyShot_Python) | Use the unofficial Python API references and example scripts to automate scene setup and rendering in KeyShot. |
| [Scanbench](https://github.com/donaldtuttle/Scanbench) | Prepare CAD assemblies, repair scanned meshes and optimize geometry before rendering. |

## Procedural cities

> Build a cyberpunk city with seed 42. Give me a GLB with the moving air cars and a matching night HDR. Then make a second, static copy for a camera flight.

| Modern | Steampunk | Cyberpunk |
| :---: | :---: | :---: |
| ![Modern city with radial avenues](docs/examples/modern.jpg) | ![Steampunk skyline with airships](docs/examples/steampunk.jpg) | ![Cyberpunk towers and neon signs](docs/examples/cyberpunk.jpg) |

Open the animated GLB in [Export Viewer](https://donaldtuttle.github.io/Export-Viewer-Web/), load the night HDR and choose the **Skyline** or **Street** camera. For a separate flight along the boulevard, park the moving parts first.

```sh
python3 -B skills/artifexia3d/scripts/city.py neon.glb --style cyberpunk --seed 42
python3 -B skills/artifexia3d/scripts/night_sky.py night.hdr
python3 -B skills/artifexia3d/scripts/remake.py neon.glb parked.glb --set motion=off
```

Use `--split building` for individual buildings or keep the default district groups for playback. The [city guide](skills/artifexia3d/references/craft-and-flight.md#cities) covers scale, lighting and flight routes. The [style guide](skills/artifexia3d/references/city-styles.md) explains how to add a style. Custom styles are Python programs. Use a trusted folder and keep the exact style file with your project for rebuilds.

## Material example

> Use this photo of a 240 mm wide upholstery swatch. Keep the full frame. Create a 2 × 2 repeat preview, an OpenPBR texture set and a 3D sample with a little sheen.

The output includes editable texture maps, a labeled preview and a textured GLB for inspection in a 3D viewer. The repeat preview reveals whether a stripe that looks fine on one swatch forms a distracting grid across a whole chair.

| Base color | Tangent-space normal | Packed ORM |
| :---: | :---: | :---: |
| ![Grayscale over-and-under weave](docs/examples/linen_base_color.png) | ![Normal map showing the direction of each thread](docs/examples/linen_normal.png) | ![Packed occlusion, roughness and metalness channels](docs/examples/linen_orm.png) |

*Three maps from the same procedural weave. The normal map gives a flat surface the appearance of relief. The ORM texture packs occlusion, roughness and metalness into its red, green and blue channels.*

## Who it’s for

- **Product visualization artists** preparing finishes, lighting and camera views for a design review.
- **Industrial designers and color, material and finish (CMF) teams** comparing fabric, leather, paint or metal at a known scale.
- **Material and technical artists** who need individual texture channels, packed maps or a repeatable Python workflow.
- **Creative coders** exploring procedural surfaces, standing-wave patterns and geometry driven by a recording.

## Why it matters

> Make the fabric less glossy and frame a tighter shot. Keep the weave, scale and lighting unchanged.

An artist can increase roughness to soften the highlights and project a narrower view from the original panorama. The same weave, physical scale and lighting carry over to the new shot. The maps, model and camera settings give the next artist a reproducible starting point.

## What it does

| Input | Output |
| --- | --- |
| An evenly lit swatch photo | Physically based rendering (PBR) maps, a tiling preview and a ZIP. OpenPBR adds masks for coat, fuzz and other layers. |
| A texture and a physical width | A textured or vertex-color GLB, or a UV-mapped OBJ with separate textures. Displacement gives the surface real depth. |
| A U3M textile file | An inventory of both sides, with local images, missing files and external or unsafe paths identified. |
| A pattern and a seed | Repeatable weave, marble or noise textures applied to a UV-mapped swatch at a specified width. |
| A shape and its parameters | QOFT-inspired fractal relief, cymatic plates and closed tori. |
| Dimensions in millimeters | A bottle, jar, case or knob with real wall thickness, rounded edges and UVs. |
| Part names and a sentence such as “lid sits on body” | Parts placed by their measured size, a fitted camera and a glTF light rig. |
| A part name | A hinge, knob, button press or exploded view that opens and closes. |
| A terrain GLB | An FPV camera flight that banks into turns and keeps its distance from the ground. |
| A self-contained GLB | An animated turntable with a configurable pivot. Existing clips, materials and textures are preserved. |
| Any self-contained GLB | Front, side, top and 3/4 views in one image, plus a report on size, holes, flipped faces, floating parts and missing UVs. |
| A GLB made by these scripts and one change | The same model with only that setting changed. No need to repeat the original prompt. |
| A wave direction, loop duration and seed | An animated ocean GLB with morph targets and an optional floating ring. |
| A WAV recording | A 3D ring whose tube thickens at louder passages, or up to three parts that move with the kick, bass and hats. The GLB contains no audio. |
| A studio lighting brief | A linear Radiance HDR environment with a warm key, cool fill and rim light, plus a PNG preview. |
| A single render or a wide panorama slice | A [reconstructed 360° HDR environment](skills/artifexia3d/references/hdri-from-render.md), a preview and a report. Light levels above clipping and areas outside the frame are estimates. |
| A 2:1 Radiance HDR | An Export Viewer shot JSON, a light report and a GLB with gloss black, chrome and grey spheres. |
| A 360° panorama | A perspective backplate, camera settings and a review sheet for the horizon, seam and poles. |

[Products and motion](skills/artifexia3d/references/product-workflows.md) · [Material guide](skills/artifexia3d/references/materials.md) · [Procedural studio](skills/artifexia3d/references/studio.md) · [Environments and backplates](skills/artifexia3d/references/backplates.md)

## Cross-platform reproducibility

**ChatGPT, Claude and Grok produced identical mesh data, byte for byte**, when each ran the same two ArtIfexia3D commands. The December 2026 fixed-settings test covered one weave pattern, seed 41 and one run per platform.

### Fixed settings · ART-FABRIC-001

Each platform generated a 240 × 240 mm swatch with 66,049 vertices and 131,072 triangles. Resampling the 1,024 × 1,024 height map to the 257 × 257 mesh grid reduced the 0.30 mm relief setting to 0.264706 mm of measured peak-to-valley relief.

| Compared across all three exports | Result |
| --- | --- |
| Positions, normals, triangle indices, UVs and tangents | All 4,743,216 bytes matched |
| Material definitions | Identical |
| Decoded base color, height and normal maps | Identical pixels |
| Packed ORM and sheen maps | Relative to ChatGPT, 21 ORM pixels differed in Grok’s output and 2 sheen pixels in Claude’s. Each difference was one 8-bit level. |
| Complete GLB files | Different file hashes. All three passed Khronos glTF validation. |

<details>
<summary>Reproduce the mesh and check its SHA-256</summary>

Use [the tested v1.0.7 checkout](https://github.com/donaldtuttle/artifexia3d/tree/d27986ebb2286c9a36045fcc71f8d39ffe2992b2) with the [Python dependencies](#install-or-update) installed. Run this in a POSIX shell from the repository root.

```sh
scripts="$PWD/skills/artifexia3d/scripts"
work=$(mktemp -d)
python3 -B "$scripts/studio.py" weave "$work/fabric.png" --size 1024 --seed 41
python3 -B "$scripts/maps.py" "$work/fabric.png" "$work/out" --workflow openpbr --preset fabric --material dielectric --detail fine --roughness 0.75 --wrap --glb pbr --layers sheen --width-mm 240 --steps 256 --relief-mm 0.30 --strength 0
echo "$work/out/fabric.glb"
```

For this export, each accessor occupies one tightly packed buffer view. The following check hashes the five views in accessor order, excluding the GLB header, JSON and encoded images.

```sh
python3 - "$work/out/fabric.glb" <<'PY'
import hashlib, json, struct, sys
from pathlib import Path

glb = Path(sys.argv[1]).read_bytes()
size = struct.unpack_from("<I", glb, 12)[0]
doc = json.loads(glb[20:20 + size])
payload = memoryview(glb)[28 + size:]
mesh = hashlib.sha256()
for accessor in doc["accessors"]:
    view = doc["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0)
    mesh.update(payload[start:start + view["byteLength"]])
print(mesh.hexdigest())
PY
```

Expected mesh SHA-256

```text
b72467b8138f2cd104a43ae70e45cc0eda2f889bd39958dbc466229e7d0dbc44
```

</details>

### Open-ended prompt · 150 mm swatch

A second test asked each platform for a 150 mm square of woven fabric with subtly raised threads for a close-up render. Each chose its own approach. All three delivered the requested dimensions and passed Khronos validation.

Claude then replayed each documented workflow, including custom code, in one environment. **All three replays matched their respective original meshes exactly.** Two also matched every texture pixel. The third differed by one 8-bit level in 73 pixels. One complete GLB matched byte for byte.

To reproduce a particular design, save the script revision, commands, seeds, dependency versions and any custom code alongside the asset. The open-ended prompt alone produced three different designs.

## Install or update

[ArtIfexia3D v1.10.0](https://github.com/donaldtuttle/artifexia3d/releases/tag/v1.10.0) includes the same skill in all three downloads. Choose one format for your agent.

| Format | Use |
| --- | --- |
| [artifexia3d.plugin](https://github.com/donaldtuttle/artifexia3d/releases/latest/download/artifexia3d.plugin) | Install the complete Claude plugin with its manifest, icon and guide. |
| [artifexia3d.skill](https://github.com/donaldtuttle/artifexia3d/releases/latest/download/artifexia3d.skill) | Upload the standalone skill to an agent that accepts `.skill` files. |
| [artifexia3d.zip](https://github.com/donaldtuttle/artifexia3d/releases/latest/download/artifexia3d.zip) | Use a ZIP importer or extract the `artifexia3d/` folder for a manual install. |

The standalone archives are byte-for-byte identical. GitHub’s **Source code** downloads contain the entire repository.

### Claude plugin

1. Save the `.plugin` file and leave it zipped.
2. Open [Plugins](https://claude.ai/plugins) in Claude on the web or use **Plugins** in Claude Desktop. If the sidebar says **Customize**, open **Customize → Plugins**.
3. Choose **Add → Upload plugin**, select the file and check that ArtIfexia3D is enabled under **Your plugins**. Attaching the file to a conversation only shares it with that chat.
4. Start a chat with code execution enabled. Open **+** or type `/` to select ArtIfexia3D. In Claude Code, use `/artifexia3d:artifexia3d` for the installed plugin.

> Use ArtIfexia3D to make a 38 mm fluted knob with a 6 mm bore. Return the GLB and its four inspection views.

The plugin includes the same scripts as the [public skill](skills/artifexia3d). They need Python 3.10+, Pillow, NumPy and SciPy. If you manage the Python environment yourself, use the [dependency instructions](#python-dependencies) below. For help with the upload, see [Claude’s plugin guide](https://support.claude.com/en/articles/13837440-use-plugins-in-claude).

### Install with npx

Use Node.js with `npx` to install the skill in the project. Choose the target agent when prompted.

```sh
npx skills add donaldtuttle/artifexia3d --skill artifexia3d
```

To update a project install, run `npx skills update artifexia3d -p`. For a global install, use `-g` instead.

### Python dependencies

Activate the **Python 3.10+** virtual environment used by the agent and install the dependencies.

```sh
python3 -m pip install pillow numpy scipy
```

For the render-to-HDR and Export Viewer handoff tools, also install `opencv-python-headless`. Add `OpenEXR>=3.3` for half-size EXR output or `mitsuba` for the optional sphere render.

On Windows, use `python` if the environment does not provide `python3`. Start a fresh agent session after installation.

## Try it

**Make a product turntable**

> Add one four-second turn at 30 fps to this GLB. Turn it around its vertical axis through the origin. Keep the materials and existing animation clips intact.

**Check a model before you use it**

> Inspect this GLB. Show me the four views, then list anything I should fix before rendering or 3D printing.

**Build and open a case**

> Build a 120 × 78 × 56 mm case with 2.4 mm walls and a fluted knob centered on its right side. Animate the lid opening 96 degrees, then fit the camera and add three-point lighting.

**Fly over a landscape**

> Generate fractal terrain with seed 7. Fly an FPV camera over it in an eight-second figure eight, 12 mm above the ground.

**Change a finished model**

> Make the waves in this ocean GLB half as high. Keep everything else the same.

**Loop an ocean**

> Generate a three-second looping ocean at 15 fps with a floating ring. Verify that both the waves and the ring return to their starting poses.

See the [animation guide](skills/artifexia3d/references/animation.md) for pivots, track types and loop checks. Drop the GLB into [Export Viewer](https://donaldtuttle.github.io/Export-Viewer-Web/) to play it. Its [desktop animation tools](https://github.com/donaldtuttle/Export-Viewer-Web/blob/main/docs/guide.md#create-and-export-an-animation) can also record a physics drop, orbit the camera or export an MP4.

**Compare terrain detail in two GLB exports**

> Generate fractal terrain with seed 7. Export a 97 × 97 vertex grid for the preview and a 193 × 193 grid for the close-up. Keep the width and phase fixed. Report the triangle count and file size of each GLB.

The preview has 18,432 triangles and the close-up has 73,728. The finer grid adds smaller ridges, so heights can differ even where the two grids line up.

**Review a textile for KeyShot**

> Inspect both sides of this U3M file. Flag missing textures and explain where to connect the available maps in KeyShot. Preserve the scale and rotation recorded for each side.

**Build a form from sound**

> Turn this WAV into a closed torus. Use 256 samples around the ring. Export a vertex-color GLB and identify where the loudest passage appears.

### HDRI & Backplate

> Use this panorama to make two 2000 × 2000 backplates. Use a 24 mm lens for the wide shot and a 50 mm lens for the detail, both on a 36 mm sensor. Keep the camera level and report whether the source has enough detail for each shot.

A **backplate** is the flat background behind a rendered product. ArtIfexia3D projects it from the same panorama used for lighting and reflections. The camera can pan, tilt or change focal length from a fixed viewpoint. Moving across the room requires a new capture or a 3D scene.

![Studio panorama with a mint outline around the selected view, its perspective projection and checks of the seam and both poles](docs/examples/softbox-review.png)

*The demo’s review sheet shows the camera view in mint. The clean backplate has no guides.*

Use a full 2:1 equirectangular PNG, JPEG or Radiance `.hdr`. HDR input also produces a linear HDR backplate. Use `--check-only` to inspect a panorama before export. Scenic concepts from text need an image generator in the host agent. A generated PNG lacks the radiance data of a captured HDR environment.

### From a render to product lighting

> Extend this courtyard render into a 360° HDR. Tell me which parts you had to invent. Prepare a shot for Export Viewer with the courtyard centered behind my product.

The [HDRI guide](skills/artifexia3d/references/hdri-from-render.md) covers camera measurement, two worked perspective examples and a configurable workflow for panorama slices wider than 180°. Adapt the measurements and emitter masks to your source. The supplied [ribbed drum preset](skills/artifexia3d/assets/hdri/ribbed-drum.json) illustrates one particular image.

For an existing 2:1 Radiance HDR, run the handoff directly from the repository root.

```sh
python3 -B skills/artifexia3d/scripts/hdri_handoff.py scene.hdr output/scene
```

In [Export Viewer skill v1.1.2](https://github.com/donaldtuttle/Export-Viewer-Web/tree/skill-v1.1.2/skills/export-viewer), use `output/scene-shot.json` with `--shot`, the original environment with `--hdr` and `output/scene-spheres.glb` with `--model`. Replace the spheres with the product when you like the lighting. The light report is in `output/scene-handoff.json`. Shots with `sun` use raster mode.

## Run from a checkout

The demo runs without an agent or a source photo. Install the Python dependencies above, then run this in a POSIX shell from the repository root. The demo writes to a fresh temporary directory.

```sh
scripts="$PWD/skills/artifexia3d/scripts"
demo=$(mktemp -d)
echo "Demo files in $demo"

python3 -B "$scripts/studio.py" weave "$demo/linen.png" --seed 7
# Inspect linen.png before deriving the material.
python3 -B "$scripts/maps.py" "$demo/linen.png" "$demo/sample" --preset fabric --wrap --workflow openpbr --glb pbr --layers sheen --width-mm 240 --relief-mm 0.3 --strength 0 --steps 512
python3 -B "$scripts/studio.py" studio "$demo/softbox.hdr" --size 4096 --rotate 35
python3 -B "$scripts/backplate.py" "$demo/softbox.hdr" "$demo/view" --yaw -10 --pitch 15 --hfov 90 --width 1024
```

| Open this file | What to inspect |
| --- | --- |
| `sample/repeat.png` | Look for seams where the four copies meet. |
| `sample/linen.glb` | Orbit the 240 mm swatch and check the raised threads under grazing light. |
| `sample/linen_maps.zip` | Unpack the individual maps, labeled preview, repeat preview and GLB. |
| `softbox.hdr` | Load the lighting in the renderer. Use `softbox.png` for a quick preview. |
| `view/review.png` | Check the framing against the panorama. Use `view/camera.json` to match the camera and `view/backplate.png` or `view/backplate.hdr` as the background. |

The mesh already carries the weave, so `--strength 0` prevents shading the same relief twice. To reproduce the normal map pictured above, omit both `--relief-mm 0.3` and `--strength 0`, and choose a fresh output folder.

## PBR GLB relief check

A valid GLB can still light a raised feature like a dent. With the light above these two bumps, the upper slopes should brighten. Compare the older export on the left with the corrected normal map in the center and the displaced geometry on the right.

![The older export lights the lower slopes. The corrected export and displaced geometry both light the upper slopes.](docs/glb-relief.png)

Godot 4.8 imported the three samples. A CPU calculation applied the same directional light to each. The correction in v1.0.0 uses `TANGENT.w = +1` with a +Y normal map. Viewers that recalculate tangents may hide the difference.

## Build the Claude plugin

From a checkout, run this command with Python 3.10 or later. The builder uses the standard library.

```sh
python3 -B tools/build_claude_plugin.py --standalone
```

The builder writes `artifexia3d.plugin`, `artifexia3d.skill` and `artifexia3d.zip` to `dist/`. The plugin contains the [plugin guide](docs/claude-plugin.md) as `README.md`, the MIT license, the cube icon and the full [skill](skills/artifexia3d). All three archives use fixed timestamps and include the [third-party notices](THIRD_PARTY_NOTICES.md).

For a new release, set the same version in [SKILL.md](skills/artifexia3d/SKILL.md) and the [plugin manifest](.claude-plugin/plugin.json). The build fails if they disagree. Publish a GitHub release with the matching tag, such as `v1.10.0`.

The [release workflow](.github/workflows/claude-plugin.yml) checks the tag, runs the packaging tests and validates the unpacked archive with Claude Code’s strict directory checks. It attaches the three archives to the release and downloads each one for a byte comparison. The download links above follow the latest release. For a retry, choose **Actions → Claude plugin → Run workflow** and select the release tag. An existing asset is checked and left intact. Selecting a branch runs only the checks and build.

## Scope and verification

- **Material accuracy.** Lighting in a source photo can affect estimated height and roughness. Supply a known physical width and use measured maps when accuracy matters.
- **KeyShot workflows.** The material, lighting and backplate workflows were tested in KeyShot before the repository was created. ArtIfexia3D prepares the assets and provides setup guidance. Scene assembly and rendering take place in KeyShot.
- **Other formats.** The material guide covers shader connections for MaterialX and USD Preview Surface.
- **Local processing.** The Python tools run locally. Check the agent’s data handling settings before sharing client assets.

Run the tests from the repository root.

```sh
python3 -B -m unittest discover -s tests -v
```

The [test suite](tests) checks model faults, exact rebuilds, product dimensions, part motion, flight clearance, GLB lighting direction, WAV peaks, small swatches, U3M paths, camera projection, HDR handling and export failures.

<details>
<summary>Version 1.10.0 and upgrade notes</summary>

**1.10.0**

- [Build a 360° environment from a render](skills/artifexia3d/references/hdri-from-render.md) and hand its lighting to Export Viewer skill v1.1.2. The existing modeling, material, city and motion scripts are unchanged.
- The new HDR tools use OpenCV. Existing workflows keep their original Python dependencies.

**1.9.1**

- The fitted product camera and lights now account for moving parts. [Animate the product before lighting it](skills/artifexia3d/references/product-workflows.md#physical-light-rigs).
- Rebuilding an animated model with automatic framing can change the composition. A named camera keeps its original pose.

**1.9.0**

- Build cyberpunk cities, discover additional city styles and change styles while keeping the street layout. See the [changelog](CHANGELOG.md) for the full update since 1.6.0.
- The release now includes standalone `.skill` and `.zip` downloads alongside the Claude plugin.

**1.8.0**

- Added steampunk cities with moving trains, airships and gears, HDR night skies and a way to park moving parts for flights.

**1.7.0**

- Added procedural streets, districts, textured buildings and a boulevard route for camera flights.

**1.6.0**

- Added `finish.py` and `variants.py`. They recolor any GLB by material or part name and build a whole product line from one production file, which Export Viewer can render.
- Added `scatter.py` for rocks or copies of any GLB, with slope, spacing, height and keep-out zones.
- Added `follow_camera.py`, a camera for any part with its own lag, look-ahead, bank, shake and clearance.
- `canyon.py` and `flight.py` take your own closed route. `canyon.py` can save rock, dust, snow, water and height masks.
- Flights store a list of events that the sound and Export Viewer share.
- `space_sky.py` can aim the planet for three.js and other viewers that keep the file's own axes, with `--viewer gltf`. Export Viewer stays the default.
- JSON settings can also name a `.json` file. A stored recipe still can't.

**1.5.0**

- Added `hardsurface.py`, `plume.py`, `canyon.py`, `flight.py`, `space_sky.py` and `flight_audio.py` for craft, engine flames, canyons, chase cameras, space skies and flight sound. `shapes.py` holds their lofts, blades, boxes and rings.

**1.4.1**

- Added the author, cube icon, installation and usage guide, and top-level MIT license to the Claude plugin.
- Added version checks and strict plugin validation to the release process. The modeling, inspection and material tools are unchanged.

**1.4.0**

- Added `product.py`, `assemble.py`, `product_lighting.py`, `motion.py`, `audio_motion.py` and `flythrough.py`. They work in millimeters and can be chained, with each other and with the older scripts.
- `remake.py` can change any step of such a chain, including one part of an assembly.
- A turntable or motion added to a model from another app no longer needs that model for a rebuild. The GLB keeps a copy of its scene description. That added 9 KB to a 4.5 MB model and 23 KB to a 9.6 MB one.

**1.3.0**

- Added `remake.py`. It rebuilds a GLB from the settings stored inside it, so any assistant can change one thing and keep the rest.
- GLB files from `studio.py`, `ocean.py`, `maps.py` and `turntable.py` now store their settings and the names of their input files, never folders. Rename a file first if its name is private. Geometry, materials and animation are the same as before.
- Files made with earlier versions have no stored settings.

**1.2.0**

- Added `inspect_glb.py`. It draws a GLB from four sides and reports its size, parts and modeling faults, so an assistant can check its own work without a renderer.
- The skill now asks assistants to inspect every GLB they create. Existing commands give the same output.

**1.1.0**

- Added `ocean.py` for looping waves with a floating ring and `turntable.py` for a full spin around a chosen pivot.
- Added a guide to glTF animation and loop checks. The turntable tool asks for a separate scene when several scenes share the same root nodes.

**1.0.9**

- `studio.py` and `material.py` accept output extensions in any letter case, such as `.PNG` and `.HDR`. They used to reject them.
- `studio.py --help` describes every option. For meshes, `--size` counts vertices per side, so a terrain or plate at 97 has 96 segments.
- Commands that worked before give the same output.

**1.0.8**

- The skill description now highlights procedural 3D modeling, procedural textures, PBR materials and GLB exports.
- Both the [original 1.0.7](https://github.com/donaldtuttle/artifexia3d/commit/d27986ebb2286c9a36045fcc71f8d39ffe2992b2) and the [revised description](https://github.com/donaldtuttle/artifexia3d/commit/d514f2d19d6cd029a0df3977e31e1c904fd3674d) shipped as 1.0.7. Version 1.0.8 identifies the revised description. The Python scripts are unchanged.

**1.0.7**

- `material.py`, `maps.py` and `backplate.py` report unsupported image formats, such as some DDS variants, with exit code 2 and a short message. They used to crash with a Python traceback and exit code 1. No output is written in either case.
- Apple icon files (`.icns`) are not checked for depth. An icon with an embedded 16-bit JPEG 2000 image is still converted to 8-bit without a message. Convert icons in a color-managed application first.
- Valid inputs give the same output as before.

**1.0.6**

- `material.py` rejects DDS textures deeper than 8 bits per channel: BC6H (HDR) and uncompressed 10-bit or 16-bit color. It used to reduce them to 8-bit without a message. Convert them in a color-managed application first.
- 8-bit DDS textures and all other valid inputs give the same output as before.

**1.0.5**

- `material.py` rejects SGI, JPEG 2000 and AVIF images deeper than 8 bits per channel. It used to reduce them to 8-bit without a message. Convert them in a color-managed application first. Other formats, such as HDR DDS textures, are not checked.
- WAV files with an extensible format header that is too short are rejected. They could hide missing audio or a second audio chunk.
- Valid 8-bit images and valid recordings give the same output as before.

**1.0.4**

- `material.py` rejects PPM images with a maximum value above 255, in binary and text form. It used to reduce them to 8-bit without a message. Convert them in a color-managed application first. The depth check covers PNG, TIFF and Netpbm files, not every format Pillow can open.
- A stray `ds64` chunk in a WAV file no longer hides missing audio, a second audio chunk or a wrong block size. Re-export any torus made from such a file.
- Valid exports are unchanged.

**1.0.3**

- **Fractal terrain has natural ridges and valleys.** It replaces the woven, grid-like pattern of earlier versions. The same seed now gives a different landform, so keep existing exports if a scene depends on them. Physical width is unchanged. Relief is lower, and each export varies with its seed.
- WAV files with more than one audio chunk, or audio that ends partway through a sample, are rejected.
- `material.py` rejects images deeper than 8 bits per channel. Convert them in a color-managed application first.
- If the HDR or its PNG preview cannot be saved, neither file is left behind.

**1.0.2**

- **Terrain and cymatics now lie flat.** GLB and OBJ exports put height on +Y, the up axis in glTF. Earlier versions put it on +Z, so the sheets stood on edge. Remove any manual rotation when replacing an older export. In a Z-up application, check the import axis for OBJ files. Shape, scale and vertex colors are unchanged. Swatches and tori keep their orientation.
- WAV files with missing audio or a mismatched block size are rejected. Re-export any torus made from a damaged recording.
- `maps.py` rejects 16-bit PNG input. Convert to 8-bit sRGB first.
- A failed write leaves no partial file, and outputs never follow symlinks.

**1.0.1**

Re-export WAV tori to use the loudest sample across channels in each segment. U3M inspection now includes image paths regardless of extension. Failed map exports leave no partial output folder. Scripts report invalid input with exit code 2.

For assets made with an unversioned copy, re-export PBR GLBs from the original inputs and remove any green-channel flip added to compensate for inverted relief. Standalone PNGs, vertex-color GLBs and OBJs were unaffected by the tangent correction.

</details>

[MIT License](LICENSE) © 2026 Don Tuttle · [Third-party notices](THIRD_PARTY_NOTICES.md)
