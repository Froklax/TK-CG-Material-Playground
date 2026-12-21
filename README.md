# TK-CG-Material-Playground

A computer graphics project that generates approximate physically based rendering (PBR) texture maps from photographs of real-world surfaces. The texture generation pipeline supports standalone command-line usage and integration with a 3D renderer.

Try it yourself:
https://froklax.github.io/TK-CG-Material-Playground/

## 1. Project structure

```text
TK-CG-Material-Playground/
├── src/
│   ├── preprocessing.py  # Image loading, cropping and lighting correction
│   ├── seamless.py       # Tileable texture generation
│   ├── texture_maps.py   # Albedo, height, normal and roughness maps
│   ├── pipeline.py       # Texture generation and PNG export
│   └── server.py         # Local HTTP API integrating the pipeline with the 3D playground
├── web/
│   ├── index.html        # Interactive 3D Material Playground UI
│   ├── styles.css        # Studio UI styles
│   └── js/
│       ├── math.js       # Matrix, vector, spherical and ray-picking math
│       ├── geometry.js   # Procedural Sphere, Beveled Cube and Plane meshes
│       ├── shaders.js    # Custom GLSL ES 3.00 Cook-Torrance PBR shaders
│       ├── renderer.js   # WebGL2 renderer, camera/object controls and light gizmos
│       ├── cropper.js    # Interactive square photo cropper
│       └── app.js        # UI bindings and backend pipeline integration
├── inputs/               # Input photographs
├── outputs/              # Generated textures and evaluation results
├── tests/                # Unit and integration tests
├── main.py               # Generate texture maps (CLI)
├── playground.py         # Launch the interactive 3D PBR Material Playground
├── evaluate.py           # Evaluate algorithms and performance
├── requirements.txt
└── README.md
```

## 2. Setup

Requires Python 3.10 or newer. NumPy is used for numerical operations and Pillow for image loading, filtering, resizing and export.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 3. Generate texture maps

Place a photograph in `inputs/`. JPG, JPEG, PNG and WEBP are supported. For best results, use a sharp close-up taken perpendicular to the surface with reasonably even lighting.

```bash
python main.py --input inputs/wood.jpeg
```

By default, the output is saved to `outputs/textures/<input-name>/` at a resolution of 512 × 512 pixels.

```text
outputs/textures/wood/
├── albedo.png
├── height.png
├── normal.png
├── roughness.png
└── preview.png
```

`preview.png` displays all four maps together. Running the same input filename again overwrites its previous texture maps unless a different output folder is specified.

### Available arguments

| Argument | Default | Description |
|---|---|---|
| `--input PATH` | Required | Path to the input photograph. |
| `--output PATH` | `outputs/textures/<input-name>/` | Custom output directory. |
| `--size N` | `512` | Width and height of generated maps (minimum 16 pixels). |
| `--crop LEFT TOP RIGHT BOTTOM` | Center square crop | Select a square region using source-image pixel coordinates. |
| `--no-lighting` | Off | Disable lighting normalization. |
| `--no-seamless` | Off | Disable seamless edge blending. |
| `--normal-strength N` | `8.0` | Control the strength of the generated normal map (non-negative). |
| `--help` | — | Display usage and available arguments. |

### Examples

```bash
# Generate at 1024 × 1024 resolution
python main.py --input inputs/wood.jpeg --size 1024

# Select a square crop (coordinates must be inside the image)
python main.py --input inputs/fabric.jpeg --crop 100 100 500 500

# Reduce normal-map intensity
python main.py --input inputs/fabric.jpeg --normal-strength 4

# Disable lighting correction and preserve the existing output
python main.py --input inputs/wood.jpeg --no-lighting --output outputs/textures/wood_no_lighting

# Disable seamless processing
python main.py --input inputs/wood.jpeg --no-seamless --output outputs/textures/wood_no_seamless
```

## 4. Evaluation

`evaluate.py` runs visual comparisons, controlled synthetic validation and processing-time measurements. It does not require the 3D renderer.

Run synthetic evaluation only:

```bash
python evaluate.py
```

Evaluate the actual photographs (synthetic validation also runs automatically):

```bash
python evaluate.py --input inputs/plastic_table_uneven_lighting.jpg inputs/plastic_table_side_lighting.jpg inputs/plastic_table_angled_macro.jpg inputs/wood.jpeg inputs/fabric.jpeg
```

Custom resolutions and repeats:

```bash
python evaluate.py --input inputs/wood.jpeg --sizes 256 512 1024 --repeats 5
```

### Available arguments

| Argument | Default | Description |
|---|---|---|
| `--input PATH [PATH ...]` | None | One or more input photographs. Without input, use a synthetic image for benchmarking. |
| `--output PATH` | `outputs/evaluation/` | Evaluation output directory. |
| `--sizes N [N ...]` | `256 512 1024` | Texture resolutions to evaluate (minimum 32 pixels). |
| `--repeats N` | `3` | Number of timed runs per input and resolution (minimum 1). |
| `--help` | — | Display usage and available arguments. |

### Evaluation outputs

```text
outputs/evaluation/
├── synthetic/
│   ├── input.png
│   ├── lighting.png
│   ├── normal.png
│   ├── validation.csv
│   └── benchmark/          # Only when no photo is supplied
└── photos/                 # When real photos are supplied
    ├── comparisons/
    │   ├── wood/
    │   │   ├── lighting.png
    │   │   └── tiling.png
    │   └── fabric/
    │       ├── lighting.png
    │       └── tiling.png
    ├── performance.csv
    └── seamless.csv
```

| Output | Purpose |
|---|---|
| `lighting.png` | Compare the image before and after lighting correction. |
| `tiling.png` | Compare 2 × 2 repeated textures before and after edge blending. |
| `validation.csv` | Synthetic lighting RMSE, normal angular error and roughness response. |
| `performance.csv` | Median, minimum and maximum processing time in milliseconds; excludes PNG export. |
| `seamless.csv` | Opposite-edge MAE before/after blending and overall texture-change MAE. |

Synthetic normal validation uses an analytically known height surface; it does not establish the accuracy of normals recovered from real photographs. Roughness response is a sanity check, not a physical roughness measurement. Edge MAE checks border consistency but cannot establish that a repeated pattern is visually seamless.

Re-running evaluation with the same output directory overwrites matching reports and images. Remove the old evaluation folder if a clean run is needed.

## 5. Run tests

```bash
python -m unittest discover -s tests -v
```

Tests check flat surfaces, normal-vector direction and length, seamless borders, lighting correction, pipeline output shapes and PNG export. Temporary test files are removed automatically.

## 6. Renderer integration

The renderer can import the pipeline directly instead of calling the CLI or running the evaluation script:

```python
from src.pipeline import generate_texture_maps

maps = generate_texture_maps("inputs/wood.jpeg", size=512)

albedo = maps["albedo"]
height = maps["height"]
normal = maps["normal"]
roughness = maps["roughness"]
```

| Map | Array shape | Interpretation |
|---|---|---|
| Albedo | `(size, size, 3)` | RGB base color (sRGB) |
| Height | `(size, size)` | Relative surface height |
| Normal | `(size, size, 3)` | Tangent-space normal, +Y up (OpenGL convention) |
| Roughness | `(size, size)` | Approximate surface roughness |

All arrays are NumPy `uint8` in the range 0–255, with row 0 at the top. Treat height, normal and roughness as linear data, not sRGB. The renderer must handle texture orientation consistently with its UV and tangent-space conventions.

Generated PNG maps in `outputs/textures/` can also be loaded directly by the renderer.

## 7. Interactive 3D Material Playground

Launch the interactive WebGL2 PBR playground (no additional Python or Node dependencies required):

```bash
python playground.py
```

By default, the server starts at `http://127.0.0.1:8000` and opens your browser automatically.

| Argument | Default | Description |
|---|---|---|
| `--host HOST` | `127.0.0.1` | Host interface to bind. |
| `--port PORT` | `8000` | Port to listen on. |
| `--no-browser` | Off | Do not open a browser window automatically. |

### Playground capabilities

- **3D meshes & overlays**: Switch between procedural high-resolution **Sphere**, watertight **Beveled Cube**, and horizontal **Plane** meshes, with toggles for **Wireframe**, **Grid**, and **Light orbs**.
- **Custom PBR shader (GLSL ES 3.00)**: Implements Cook-Torrance microfacet BRDF (GGX normal distribution, Smith-Schlick GGX geometry, Fresnel-Schlick), tangent-space normal mapping (+Y OpenGL convention), smoothed outward height-map vertex displacement, offset-limited Parallax Occlusion Mapping (POM) with explicit UV gradients, height-based cavity AO, procedural studio IBL ambient, ACES filmic tone mapping, and linear-to-sRGB encoding.
- **Camera & object controls**:
  - **Orbit & pan**: Left-drag to orbit camera, Middle-drag (or `Ctrl`+Left-drag) to pan, scroll wheel for **Blender-style zoom to mouse position**, and double-click or **Reset view** to recenter.
  - **Object rotation**: Right-drag, `Shift`+Left-drag, or toggle **Orbit / Rotate** to spin the object using camera-relative trackball rotation (with **Global axis**, **Invert X / Y**, **Auto-rotate**, and Yaw/Pitch/Roll sliders).
- **Interactive lighting**: Three studio lights (**Key**, **Fill**, **Rim**) with color, intensity, azimuth, elevation, distance, key-light orbit animation, **Ambient / Exposure**, and **direct 3D dragging** of glowing light orbs inside the viewport.
- **Material parameters & baking**:
  - Real-time sliders for **Roughness ×** (`0`–`4`), **Roughness +** (`-1`–`1`), **Normal**, **Height** & height mode (`Displace + parallax`, `Displacement`, `Parallax only`), **Tiling** (`0.5×`–`8×`), **Metallic**, and albedo color controls (**White bal.**, **Hue**, **Saturation**, **Brightness**, **Contrast**), with per-setting `↺` reset buttons.
  - **Bake parameters to material**: Bakes albedo color, roughness, normal, and height adjustments directly into the PNG maps (plus `material_settings.json` with Blender shader notes) for plug-and-play export.
- **Maps & display inspection**:
  - Multi-select **Maps** toggles (`albedo`, `height`, `normal`, `roughness`) to enable/disable individual maps in the PBR shader, a **Lit / Unlit** toggle, and a **Display** debug dropdown (`Shaded`, `Albedo`, `Normal (tangent)`, `Height`, `Roughness`, `Normal (world)`).
- **Integrated pipeline, library & history**:
  - **Materials**: Browse, load, or delete saved material folders in `outputs/textures/`.
  - **Generate from photo**: Drag-and-drop/upload a photo or choose a sample from `inputs/`, adjust an interactive square crop, configure size / normal strength / lighting normalization / tiling, and generate live via `src.pipeline.generate_texture_maps`.
  - **Export**: Rename and save directly to `outputs/textures/<name>/` or download a `.zip` bundle.
  - **Undo / Redo**: Full snapshot history (`Ctrl+Z`, `Ctrl+Shift+Z` / `Ctrl+Y`, and toolbar buttons) across parameter edits, baking, rotations, lighting, map toggles, and material changes.

## 8. Methods and limitations

- Lighting correction: estimate local illumination using Gaussian-blurred luminance, then apply a bounded correction gain relative to median illumination.
- Seamless texture: blend opposite borders using cosine-weighted edge blending.
- Albedo: use the lighting-corrected RGB image as an approximate base-color map.
- Height: use high-pass filtering to retain local details, with robust contrast scaling and soft compression.
- Normal: calculate Sobel gradients from the height map, normalize the vectors and encode them as RGB.
- Roughness: estimate local intensity variation using a 3 × 3 window.

The maps are heuristic estimates, not physical measurements. Strong shadows, reflections, printed patterns, compression noise and perspective distortion may be interpreted as geometry or roughness. Edge blending can also alter patterns near the borders. Crop problematic regions or use a more evenly illuminated photograph when necessary.
