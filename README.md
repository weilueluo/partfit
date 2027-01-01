<div align="center">

# partfit

**Fit 3D parts to a base mesh using orthographic reference images.**

[![CI](https://github.com/weilueluo/partfit/actions/workflows/ci.yml/badge.svg)](https://github.com/weilueluo/partfit/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weilueluo/partfit/blob/main/demos/colab_partfit.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-38BDF8.svg)](https://github.com/weilueluo/partfit/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://github.com/weilueluo/partfit/blob/main/pyproject.toml)

</div>

https://github.com/user-attachments/assets/30a79c84-8c43-4169-b5e7-4c48ff6e9473

## News

- [2026/12/29] **[v0.4.0](https://github.com/weilueluo/partfit/releases/tag/v0.4.0)** — Select one of seven vision providers with `--vlm-model provider:model` or keep images local with `--vlm-model none`.
- [2026/12/14] A custom NVIDIA Warp rasterizer replaced nvdiffrast.
- [2026/12/14] **v0.3.0** — [Mean fitted-view IoU](https://github.com/weilueluo/partfit/blob/main/docs/benchmarks.md#all-scenes-v02-to-v03) rose from **0.56 to 0.75**.

## What It Does

![Reference views, base mesh and loose parts combined into an assembled model](https://raw.githubusercontent.com/weilueluo/partfit/main/docs/img/pipeline_hero.jpg)

PartFit places existing meshes and preserves the base rig and animations. It does not generate geometry or skin static parts.

## How It Works

PartFit uses **multi-view inverse rendering** to fit all parts jointly. It optimizes pose, scale, and deformation so the visible part labels rendered from each camera match the reference masks.

```text
Base mesh + views → Calibrate orthographic cameras
                           ↓
Loose meshes ─────→ Estimate part masks (VLM + SAM or local matching)
                           ↓
                    Rank poses by silhouette IoU and DINOv2 similarity
                           ↓
                    Refine all parts via differentiable rendering
                           ↓
                    Resolve layer order → Export GLB
```

## Usage

### Install

Install from PyPI with Python 3.11+. A CUDA GPU is recommended. CPU assembly also requires the `gpu` extra.

```bash
python -m pip install "partfit[gpu]"
```

For `partfit inspect` only, install `partfit` without extras.

### Run

Use orthographic views and one GLB per part. For a pair of boots, supply two files.

```text
my_scene/
├── meta.json    # {"up_axis": "+Y", "forward_axis": "+Z"}
├── base.glb
├── views/       # front.png, left.png, back.png, right.png
└── parts_raw/   # hat.glb, cloak.glb, ...
```

```bash
partfit assemble my_scene --vlm-model none
```

This keeps images local. The first run downloads model weights. Open `partfit_out/my_scene/my_scene_assembled.glb` or check `stage5_final.png` and `report.json` in the same directory.

For hosted detection, set `FAL_KEY` and use `--vlm-model fal:google/gemini-3.8-flash`, or select another [provider and model](https://github.com/weilueluo/partfit/blob/main/docs/quickstart.md#vision-models-and-providers). The provider receives the views and part renders. Fitting runs locally.

### Command-line options

`partfit assemble SCENE [SCENE ...] [OPTIONS]`

| Option | Default | Effect |
|---|---|---|
| `--vlm-model MODEL` | `PARTFIT_VLM_MODEL`, then automatic | `provider:model` for detection or `none` for local matching and segmentation. |
| `--device DEVICE` | `cuda` | Run the solver on `cuda` or `cpu`. |
| `--out DIR` | `partfit_out` | Write each scene to `DIR/<scene_name>/`. |
| `--output-mode MODE` | `assembled` | Export one GLB, `parts` with `assembly.json`, or `both`. |
| `--part-frame FRAME` | `local` | Store placement in the manifest (`local`) or bake it into vertices (`world`). |
| `--warp TARGET` | `model` | Adjust base proportions (`model`), rescale the views (`image`), or do neither (`none`). |
| `--affine [PART=]0\|1` | `1` | Allow changes to part proportions. |
| `--deform [PART=]X` | `1` | Control local deformation from `0` (off) to `4` (most flexible). |
| `--contact` / `--no-contact` | Off | Reduce mesh intersections at the cost of a looser image fit. |
| `--config FILE` | None | Load YAML or JSON settings. Explicit flags take precedence. |

Use the filename stem for per-part settings. For example, `--affine hat=0 --deform hat=0 cloak=3` preserves the hat's shape and lets the cloak bend more.

`partfit inspect FILE` prints a JSON summary of a mesh or `assembly.json`. Run `partfit assemble --help` for all flags and aliases.

## Demos & Integrations

https://github.com/user-attachments/assets/4f1c8d32-d007-48d0-b13f-17d88133ac05

- [Google Colab](https://colab.research.google.com/github/weilueluo/partfit/blob/main/demos/colab_partfit.ipynb) — GPU notebook
- [Hugging Face Space](https://github.com/weilueluo/partfit/blob/main/demos/hf_space/README.md) — Gradio app with a 3D viewer
- [Blender 4.2+](https://github.com/weilueluo/partfit/blob/main/bridges/partfit-blender/README.md) — 3D Viewport extension
- [ComfyUI](https://github.com/weilueluo/partfit/blob/main/bridges/partfit-comfyui/README.md) — assembly nodes and example workflow
- [Unreal Editor](https://github.com/weilueluo/partfit/blob/main/bridges/partfit-unreal/README.md) — glTF import helper

## License

PartFit, the ComfyUI and Unreal integrations, and the demos use [Apache-2.0](https://github.com/weilueluo/partfit/blob/main/LICENSE).
The [Blender extension](https://github.com/weilueluo/partfit/blob/main/bridges/partfit-blender/LICENSE) is a separate GPL-3.0-or-later package that communicates via subprocess and GLB files.
