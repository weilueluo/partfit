# Usage

PartFit 0.4 fits existing GLB parts to a base mesh using orthographic reference images. Use `--vlm-model` to select a vision provider or keep all images local.

## 1. Requirements

- Python 3.11+. A CUDA GPU with at least 8 GB VRAM is recommended. `--device cpu` is slower and still requires the `gpu` extra.
- Internet access on the first run for DINOv2 weights (about 350 MB) and, for local segmentation, SAM 2.1 weights (about 900 MB). Hugging Face Hub caches both.

Model terms are separate from PartFit's license. See [DINOv2](https://github.com/facebookresearch/dinov2), [SAM 2.1](https://github.com/facebookresearch/sam2) and the [SAM 3 license](https://github.com/facebookresearch/sam3/blob/main/LICENSE) for the underlying models. Hosted Gemini and fal usage is subject to their service terms.

## 2. Install

```bash
python -m pip install "partfit[gpu]"
partfit --version
```

For mesh I/O and `partfit inspect` without the solver, use `python -m pip install partfit`.

## 3. Prepare a Scene Directory

Create a folder containing your base mesh, unplaced parts, turnaround concept views, and coordinate-axis metadata:

```text
my_character/
├── meta.json
├── base.glb
├── views/
│   ├── front.png
│   ├── left.png
│   ├── back.png
│   └── right.png
└── parts_raw/
    ├── hat.glb
    ├── cloak.glb
    ├── left_boot.glb
    └── right_boot.glb
```

`meta.json` specifies the base mesh's up and forward axes (glTF default is `+Y` up, `+Z` forward):

```json
{
  "up_axis": "+Y",
  "forward_axis": "+Z"
}
```

- **Views:** Use orthographic PNGs named `front.png`, `left.png`, `back.png`, and `right.png`. Providing multiple angles helps resolve depth and orientation.
- **Parts:** Place one `.glb` per object in `parts_raw/`. Each detected object is placed once: for two boots, give two files. Nothing is mirrored or split.
- **Rigs:** Use uncompressed triangle meshes with at most one skin palette per file and TRS animation on joints or their armature ancestors. Morph targets, independent animation of unrelated nodes and multiple skin palettes are unsupported. Weighted part joints are matched to base joints by exact name. Parts with unmatched weighted joints export as static with a warning. Static inputs are not automatically skinned. Fitted parts use the base animations, not their own clips.

## 4. Run via CLI

```bash
partfit assemble my_character --vlm-model none
partfit inspect partfit_out/my_character/my_character_assembled.glb
```

`none` disables both hosted steps, even if API keys are set. For hosted detection and segmentation, set `FAL_KEY` and use `--vlm-model fal:google/gemini-3.8-flash`. Fitting runs locally in both cases.

`partfit assemble SCENE [SCENE ...] [OPTIONS]` accepts multiple scene directories. If one fails, the batch continues and returns a nonzero exit code. Use `partfit assemble --help` for the full syntax.

| Option | Default | Values |
|---|---|---|
| `--vlm-model` | Automatic | `provider:model` or `none`; see [provider selection](#vision-models-and-providers). |
| `--device` | `cuda` | PyTorch/Warp device, e.g. `cpu` or `cuda`. |
| `--out` | `partfit_out` | Parent directory for [scene outputs](#outputs). |
| `--output-mode` | `assembled` | `assembled` for one GLB, `parts` for separate GLBs and a manifest, or `both`. |
| `--part-frame` | `local` | `local` or `world` for separate GLBs. |
| `--warp` | `model` | Adjust the base and rig (`model`), adjust the views (`image`), or disable proportion correction (`none`). |
| `--affine` | `1` | `[PART=]0` or `[PART=]1` to disable or allow changes in proportions. |
| `--deform` | `1` | `[PART=]X` from `0` to `4` for local deformation. |
| `--contact` / `--no-contact` | Off | Reduce triangle crossings, potentially at the expense of image alignment. |
| `--config` | None | [YAML or JSON file](#settings-in-a-file) with scene and part settings. |

`partfit inspect FILE` accepts GLB, glTF, OBJ, PLY, STL, or a PartFit `assembly.json` manifest and prints JSON.

### Settings in a file

Group per-part settings by filename stem:

```yaml
warp: model
contact: false
vlm_model: null          # automatic, provider:model, or none
output_mode: assembled   # assembled, parts, both
part_frame: local        # local, world
parts:
  cloak: {affine: true, deform: 3}
  hat: {affine: false, deform: 0}
```

CLI flags override the file. Each run saves its scene and part settings to `config.yaml` in the output directory. Reuse it with `--config`.

### Vision models and providers

Use `--vlm-model provider:model` (Python/YAML: `vlm_model`) or set `PARTFIT_VLM_MODEL` as your default. The CLI overrides the settings file, which overrides the environment. `--gemini-model` and `gemini_model` remain aliases. The model ID after the first colon is passed through unchanged; no model registration is needed.

| Provider | Example selection | Key |
|---|---|---|
| [fal OpenRouter Vision](https://fal.ai/models/openrouter/router/vision/api) | `fal:google/gemini-3.8-flash` | `FAL_KEY` or `FAL_API_KEY` |
| OpenRouter | `openrouter:anthropic/claude-sonnet-4.6` | `OPENROUTER_API_KEY` |
| Vercel AI Gateway | `vercel:openai/gpt-4o` | `AI_GATEWAY_API_KEY` |
| Google | `google:gemini-3.8-flash` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| OpenAI | `openai:gpt-4o` | `OPENAI_API_KEY` |
| Anthropic | `anthropic:claude-sonnet-4-6` | `ANTHROPIC_API_KEY` |
| OpenAI-compatible endpoint | `custom:your-model-id` | `PARTFIT_VLM_API_KEY` and `PARTFIT_VLM_BASE_URL` (API base ending in `/v1`, not `/chat/completions`) |

Without a selection, PartFit uses `google/gemini-3.8-flash` with the first available key in this order: `GEMINI_API_KEY`, OpenRouter, Vercel, fal. Otherwise it matches locally. `GOOGLE_API_KEY` alone does not enable uploads. Direct OpenAI, Anthropic and custom endpoints require explicit selection. Provider failures stop the scene rather than routing images to another provider.

Pick a model that can compare multiple images, identify the same part across views, and return JSON with normalized bounding boxes. The direct and chat APIs need structured output support; fal receives the schema in its prompt. All responses are checked before caching.

**Image processing:** Each uncached scene sends all reference views and part renders in one vision-language model (VLM) request. With a fal key, PartFit also sends each visible part's view, description and box to [SAM 3.1](https://fal.ai/models/fal-ai/sam-3-1/image/api), even when another provider handles the VLM request. Without a fal key, SAM 2.1 runs locally. `--vlm-model none` keeps both steps local.

**Local matching:** PartFit fits the parts twice, using the first fit to refine the masks. Check the preview for mirrored parts placed on the same side or parts missed because they resemble the underlying mesh.

### Outputs

Each scene writes to `<out>/<scene_name>/`. Choose a different directory from the input scene and distinct scene names in a batch. Cached boxes and masks are checked against the inputs and models before reuse.

A part with fewer than 20 assigned pixels in every solver view is omitted with a warning and listed in `report.json` under `not_found`. If no part qualifies, assembly fails. When reusing a directory, use the current manifest or report, not a directory listing, to identify the files from this run.

| File | Description |
|---|---|
| `<scene_name>_assembled.glb` | Final modular GLB with base mesh (original skeleton preserved) + all fitted parts (`--output-mode assembled\|both`) |
| `base.glb` | Copied verbatim unless `--warp model` adjusts proportions, in which case the adjusted base, rig and animations are serialized (`--output-mode parts\|both`) |
| `parts/<name>.glb` | One fitted GLB per part, with its size and its changed shape baked in |
| `assembly.json` | glTF 2.0 (`+Y` up, `+Z` forward, right-handed, metres) placement manifest with exact proper `SE(3)` transforms (`position`, `rotation_quat_xyzw`, `scale`, `matrix_4x4`), bounds, and layer order |
| `stage5_final.png` | Reference views above the corresponding renders of the assembly |
| `report.json` | Timings, paths, part settings, `not_found`, resolved `vlm_model` (also `gemini_model` for compatibility), `masks_by`, `feature_model`. With `--contact`, `crossings_after` is measured after layer ordering; `stage5.crossings_after` is the intermediate count. |
| `config.yaml` | Reusable scene and part settings |

#### Separated Part Frame (`--part-frame`)

- **`local` (default):** Each `parts/<name>.glb` is centered at `(0, 0, 0)` in its local rigid frame; `assembly.json` stores the exact proper `SE(3)` transform (`scale = [1, 1, 1]`, `det(R) = +1`) to place it onto `base.glb`.
- **`world`:** Each `parts/<name>.glb` stores final base-aligned world vertices directly; `assembly.json` records identity placement transforms alongside `world_pivot` and `world_orientation_quat_xyzw`.

### Shape constraints (`--affine`, `--deform`)

PartFit always optimizes translation, rotation and uniform scale. `--affine` allows global changes in proportions. `--deform` controls local changes such as bending and tapering. Higher values reduce the deformation penalty; `0` disables local changes.

Use filename stems to override individual parts. `--deform 2 hat=0 --affine hat=0` allows more deformation for all parts except `hat.glb`, which retains its shape. In a batch, each scene applies only the names it contains. `--flex` is the legacy alias for `--deform`.

With `--contact`, `--deform` also sets how far a part's surface may move to resolve intersections: at `1` each vertex may move up to 4.8 % of the base model's bounding-box diagonal (1.8 % under a part that never deforms).

## 5. Run from Python

```python
from partfit import assemble_scene, load_separated_assembly

report = assemble_scene(
    scene_dir="my_character",
    out_dir="partfit_out/my_character",
    output_mode="both",
    vlm_model="none",
)
print("GLB:", report["glb"])
print("Manifest:", report["assembly_manifest"])

# Reconstruct a separated export back into one world-space Asset (CPU-only)
asset, manifest = load_separated_assembly(report["assembly_manifest"])
```

To process several scenes with one renderer:

```python
from partfit import Renderer, assemble_scene

renderer = Renderer(device="cuda")

for scene in ["scene_a", "scene_b"]:
    assemble_scene(scene, f"partfit_out/{scene}", ren=renderer)
```

## 6. Editor & Workflow Integrations

- **Blender 4.2+:** Install the add-on from [`bridges/partfit-blender/`](../bridges/partfit-blender/README.md) to pick base/parts from the 3D Viewport and re-import the assembled GLB in one click.
- **ComfyUI:** Load [`bridges/partfit-comfyui/`](../bridges/partfit-comfyui/README.md) to chain Tripo3D / Hunyuan3D / Meshy generation directly into `PartFitAssemble`.
- **Unreal Engine:** Import the output `.glb` with [`bridges/partfit-unreal/`](../bridges/partfit-unreal/README.md).
