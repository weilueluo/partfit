<div align="center">

# partfit

**Automatically assemble 3D models from images.**

[![CI](https://github.com/weilueluo/partfit/actions/workflows/ci.yml/badge.svg)](https://github.com/weilueluo/partfit/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weilueluo/partfit/blob/main/demos/colab_partfit.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-38BDF8.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

</div>

https://github.com/user-attachments/assets/30a79c84-8c43-4169-b5e7-4c48ff6e9473

---

## News

- [2026/12/29] **[v0.4.0](https://github.com/weilueluo/partfit/releases/tag/v0.4.0)** — Choose from [seven VLM provider options](docs/quickstart.md#vision-models-and-providers) with `--vlm-model`, use one fal key for detection and segmentation, or keep images local with `--vlm-model none`. This release also fixes stale caches, reports missed parts, and improves animated GLB exports, Blender, ComfyUI and the Space demo.
- [2026/12/14] Replaced nvdiffrast (non-commercial license) with custom NVIDIA Warp based rasterizer (Apache-2.0)
- [2026/12/14] **v0.3.0** (formerly RigFit) improved mean fitted-view IoU from **0.56 to 0.75** in the original nvdiffrast comparison. A separate [Warp comparison](docs/benchmarks.md#all-scenes-v02-to-v03) measured **0.77** over eleven scenes and **58 s** over five, excluding Gemini and SAM.

---

## What It Does

![Concept images plus base model and unplaced 3D parts assembled by partfit](docs/img/pipeline_hero.jpg)

Fits existing meshes to orthographic concept views of characters, creatures, vehicles and props. It does not generate meshes or rig static parts. Check the preview and `report.json` for missed parts and overlaps.

---

## Comparison

![Ranger comparison across Concept, PartFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_ranger.jpg)

![Warhorse comparison across Concept, PartFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_warhorse.jpg)

![Mech comparison across Concept, PartFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_mech.jpg)

| Method | Ranger Match ↑ | Warhorse Match ↑ | Mech Match ↑ | Notes |
|---|---:|---:|---:|---|
| **PartFit (Ours)** | **0.85** | **0.79** | **0.78** | Parts sit where the images show them, the right way round and the right size |
| Raw Placement | 0.20 | 0.12 | 0.16 | Heavy clipping and mis-scaled parts |
| Blender SW + DT | 0.32 | 0.22 | 0.11 | Shrinkwrap crushes armor and cloth into the base |
| RSWT + ARAP | 0.27 | 0.09 | 0.16 | High clipping and heavy surface distortion |

<sub>How well every part covers the pixels the images give it (IoU over all views, 1 is perfect). Mesh overlaps and all eleven scenes are in [docs/benchmarks.md](docs/benchmarks.md).</sub>

---

## How It Works

PartFit treats assembly as a **multi-view inverse rendering** problem: it optimizes the pose and shape of existing meshes so their projections match the reference images. Its [differentiable rasterizer](src/partfit/pipeline/raster.py) uses NVIDIA Warp to compute triangle visibility and silhouettes, and PyTorch to propagate image-space errors back to 3D parameters.

```text
  Views + base mesh ──▶ [1] Orthographic camera calibration          ~4 s
                             │
                             ▼
  Unplaced meshes   ──▶ [2] Per-view segmentation and part matching ~18 s
                             │
                             ▼
                        [3] Per-part pose search and refinement     ~27 s
                             │
                             ▼
                        [4] Joint pose and shape optimization        ~4 s
                             │
                             ▼
                        [5] Layer ordering and export ──▶ GLB        ~5 s
```

The chart scales one Mech run's five stage times to the [**58 s average**](docs/benchmarks.md#all-scenes-v02-to-v03). The split is illustrative, not a measured breakdown: the Mech run used local SAM 2.1, while the benchmark excludes Gemini and SAM calls.

1. **Camera calibration** — PartFit estimates orthographic scale and translation for each view by aligning the rendered base mesh with reference silhouettes, colors, and edges.
2. **Segmentation and matching** — A vision-language model (VLM) predicts per-part bounding boxes in one call per scene. SAM 3.1 (hosted) or SAM 2.1 (local) converts them to masks. DINOv2 patch features and color resolve overlaps. Without a VLM, PartFit uses the same appearance cues to match local SAM regions to mesh renders, then repeats the matching after an initial fit.
3. **Pose estimation** — PartFit refines the cameras against the visible base and optionally corrects axis-wise proportion differences (`--warp`). It then uses each part's masks across views to estimate 3D bounds, scores 576 candidate rotations, and refines up to 12 distinct poses with Adam. Combining silhouette overlap with DINOv2 similarity distinguishes orientations with nearly identical outlines.
4. **Joint optimization** — PartFit renders all parts together and minimizes the mismatch between visible part labels and target masks across views. Each part has a pose, a uniform scale, and a cubic B-spline lattice. Separate strain penalties limit affine changes (`--affine`) and local deformation (`--deform`). Setting both to zero preserves shape.
5. **Layer ordering and export** — With `--contact`, PartFit accepts mesh adjustments only if they reduce triangle crossings. It then uses the visible labels along camera rays to order overlapping surfaces and exports a single GLB or separate GLBs with `assembly.json`, preserving the base rig and animations.

See [docs/architecture.md](docs/architecture.md) for layer boundaries and module details.

---

## Quickstart

### Install

```bash
git clone https://github.com/weilueluo/partfit.git
cd partfit
pip install -e ".[gpu]"
export FAL_KEY="your-key"  # optional: both VLM grounding and SAM 3.1 via fal
```

**One fal key covers both hosted steps.** With only a fal key configured, PartFit sends the reference views and part renders to fal's OpenRouter Vision endpoint once per uncached scene, then calls fal SAM 3.1 for each visible part in each view. Fitting still runs on your machine. Use `--vlm-model none` to keep images local. Local matching misses parts more often and can confuse mirrored objects such as boots.

| Gemini | SAM | Match ↑ |
|---|---|---:|
| **yes** | **3.1 (`FAL_KEY`)** | **0.75** |
| yes | 2.1 (local) | 0.73 |
| no | 2.1 (local) | 0.57 |

<sub>How well the parts of the finished models cover the pixels the images give them, as above; mean of 11 scenes.</sub>

Choose a VLM with `--vlm-model provider:model` or `PARTFIT_VLM_MODEL`. See [providers and API keys](docs/quickstart.md#vision-models-and-providers).

### Run

Prepare a folder with orthographic turnaround views (`front`, `left`, `back`, `right`) and one object per `.glb`. Each detected object is placed once, so two boots are two files. See [input and rig requirements](docs/quickstart.md#3-prepare-a-scene-directory).

```text
my_scene/
├── meta.json        # {"up_axis": "+Y", "forward_axis": "+Z"}
├── base.glb         # base 3D model (rigged or static)
├── views/           # front.png, left.png, back.png, right.png
└── parts_raw/       # hat.glb, cloak.glb, armor.glb, ...
```

Run from the CLI:

```bash
# Single merged GLB (default)
partfit assemble my_scene --out output_dir
partfit inspect output_dir/my_scene/my_scene_assembled.glb

# Separated fitted part GLBs + assembly.json placement manifest
partfit assemble my_scene --out output_dir --output-mode parts
partfit inspect output_dir/my_scene/assembly.json

# Let the cape bend more, and keep the sword's exact shape (default: every part may bend a little)
partfit assemble my_scene --out output_dir --deform cape=3 sword=0 --affine sword=0
```

Or from Python:

```python
from partfit import assemble_scene

report = assemble_scene("my_scene", "output_dir", output_mode="both")
print(report["glb"], report["assembly_manifest"])
```

---

## Demos & Integrations

Watch `partfit` assemble a character, a vehicle, and an armored creature live side-by-side:

https://github.com/user-attachments/assets/4f1c8d32-d007-48d0-b13f-17d88133ac05

- **Google Colab** — [Run `demos/colab_partfit.ipynb`](https://colab.research.google.com/github/weilueluo/partfit/blob/main/demos/colab_partfit.ipynb) (T4 / L4 / A100 GPU)
- **Hugging Face Space** — [`demos/hf_space/`](demos/hf_space/README.md) (Gradio app with interactive 3D viewer)
- **Blender 4.2+ Extension** — [`bridges/partfit-blender/`](bridges/partfit-blender/README.md) (3D Viewport panel via isolated subprocess; separate GPL-3.0-or-later package)
- **ComfyUI Nodes** — [`bridges/partfit-comfyui/`](bridges/partfit-comfyui/README.md) (`PartFitAssemble`, `PartFitScanMeshFolder` + Tripo/Hunyuan3D workflow)
- **Unreal Editor** — [`bridges/partfit-unreal/`](bridges/partfit-unreal/README.md) (Interchange glTF import helper)

---

## Documentation

- [Quickstart](docs/quickstart.md) — setup, scene folder format, CLI options, and Python API
- [Architecture](docs/architecture.md) — pipeline design and module boundaries
- [Benchmarks](docs/benchmarks.md) — eleven scenes, other methods, speed, and mesh overlaps

## License

`partfit`, `bridges/partfit-comfyui`, `bridges/partfit-unreal`, and `demos/` are licensed under [Apache-2.0](LICENSE).
- The optional Blender extension (`bridges/partfit-blender`) is licensed separately under GPL-3.0-or-later and communicates strictly over subprocess and GLB files.
