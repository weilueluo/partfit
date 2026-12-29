# Quickstart

Assemble unplaced 3D part meshes (from Tripo3D, Hunyuan3D, Meshy, or artist exports) onto any bare 3D base mesh guided by turnaround concept images.

## 1. Requirements

- **Python 3.11+**
- **NVIDIA CUDA GPU** recommended (8+ GB VRAM). `--device cpu` also runs the solver with the `[gpu]` dependencies, but can be much slower.
- **`FAL_KEY`** (optional): one key for both vision-language model (VLM) grounding and SAM 3.1 masks. [Other providers](#vision-models-and-providers) can handle the VLM step. Without a fal key, SAM 2.1 runs locally.
- **Internet on the first run** to download the DINOv2 weights (about 350 MB) and, if using local segmentation, the SAM 2.1 weights (about 900 MB). Hugging Face Hub caches the weights.
- Hosted detection sends the concept views and rendered part images to the selected provider. `GOOGLE_API_KEY` alone **does not** enable uploads; it is available when you explicitly name a Gemini model. `FAL_API_KEY` is an alias for `FAL_KEY`. Use `--vlm-model none` to keep image processing local even when keys are set.
- If the selected service fails, the affected scene fails. A batch continues with the other scenes and returns a nonzero exit code.

> **Lightweight CPU install:** `pip install -e .` installs the pure-Python GLB/OBJ codecs and `partfit inspect` without pulling PyTorch or CUDA dependencies.

Model terms are separate from PartFit's license. See [DINOv2](https://github.com/facebookresearch/dinov2), [SAM 2.1](https://github.com/facebookresearch/sam2) and the [SAM 3 license](https://github.com/facebookresearch/sam3/blob/main/LICENSE) for the underlying models. Hosted Gemini and fal usage is subject to their service terms.

## 2. Install

```bash
git clone https://github.com/weilueluo/partfit.git
cd partfit

# Install PartFit with GPU pipeline dependencies (PyTorch, DINOv2, SAM 2.1, Warp)
pip install -e ".[gpu]"
```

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
    └── boots.glb
```

`meta.json` specifies the base mesh's up and forward axes (glTF default is `+Y` up, `+Z` forward):

```json
{
  "up_axis": "+Y",
  "forward_axis": "+Z"
}
```

- **Views:** Provide canonical orthographic turnaround PNGs (`front`, `left`, `back`, `right`). At least `front.png` is required; all 4 views give the highest 3D accuracy.
- **Parts:** Place one `.glb` per object in `parts_raw/`. Each detected object is placed once: for two boots, give two files. Nothing is mirrored or split.
- **Rigs:** Use uncompressed triangle meshes with at most one skin palette per file and TRS animation on joints or their armature ancestors. Morph targets, independent animation of unrelated nodes and multiple skin palettes are unsupported. Weighted part joints are matched to base joints by exact name. Parts with unmatched weighted joints export as static with a warning. Static inputs are not automatically skinned. Fitted parts use the base animations, not their own clips.

## 4. Run via CLI

```bash
# Optional: use fal for both grounding and segmentation
export FAL_KEY="your-key"

# Assemble one or more scenes (default: single merged GLB)
partfit assemble my_character --out partfit_out

# Export separated fitted part GLBs + assembly.json placement manifest
partfit assemble my_character --out partfit_out --output-mode parts

# Export both the merged GLB and separated parts (optionally in baked world space)
partfit assemble my_character --out partfit_out --output-mode both --part-frame local

# Optional: let all parts deform further to match the views (default 1; see below)
partfit assemble my_character --out partfit_out --deform 2

# Optional: set single parts (file names in parts_raw/, without .glb): the cape deforms more, the belt never, the sword keeps its exact shape
partfit assemble my_character --out partfit_out --deform cape=3 belt=0 sword=0 --affine sword=0

# Optional: also resolve contacts (fewer mesh crossings, a looser match to the views)
partfit assemble my_character --out partfit_out --contact

# Optional: if the views show the base with other proportions than its model, change the views instead of the model ("none": neither)
partfit assemble my_character --out partfit_out --warp image

# Choose a provider and model, or keep all images local
partfit assemble my_character --out partfit_out --vlm-model fal:google/gemini-3.8-flash
partfit assemble my_character --out partfit_out --vlm-model none

# Optional: take the settings from a file (see below)
partfit assemble my_character --out partfit_out --config my_character.yaml

# Inspect any GLB/OBJ mesh or a PartFit assembly.json manifest
partfit inspect partfit_out/my_character/my_character_assembled.glb
partfit inspect partfit_out/my_character/assembly.json
```

### Settings in a file

On the command line settings are grouped by what they do; in a YAML (or JSON) file they are grouped by part:

```yaml
warp: model              # what gives way where the views show other proportions: model, image, none
contact: false
vlm_model: null          # automatic, provider:model, or none
output_mode: assembled   # assembled, parts, both
part_frame: local        # local, world
parts:
  cloak: {affine: true, deform: 3}
  hat: {affine: false, deform: 0}
```

What the file leaves out keeps its default, and what is given on the command line comes before the file. Every run writes the settings it used, for every part, to `config.yaml` in its output folder: change that one and pass it back with `--config`.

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

Without a selection, PartFit uses the default model (`google/gemini-3.8-flash`) with the first available key in this order: `GEMINI_API_KEY`, OpenRouter, Vercel, fal. Bare names retain the default vendor; `vendor/model` selects a router. Direct OpenAI, Anthropic and custom endpoints require explicit selection. With no default key, PartFit matches locally. `none` always disables both hosted steps. Provider failures stop the scene rather than sending images to another provider.

Pick a model that can compare multiple images, identify the same part across views, and return JSON with normalized bounding boxes. The direct and chat APIs need structured output support; fal receives the schema in its prompt. All responses are checked before caching.

**Requests and privacy:** Each uncached scene sends all reference views and loose-part renders in one VLM request. With a fal key, each visible part/view box then sends its view, description and box to [SAM 3.1](https://fal.ai/models/fal-ai/sam-3-1/image/api) ($0.01 per request). Three parts visible in four views each mean one VLM call plus 12 SAM calls. Retries can add requests; a full cache hit needs neither.

### Gemini models

The following models were benchmarked in December 2026 (one answer per scene):

| Rank | Model | Box match |
|---|---|---|
| 1 | `gemini-4-neon` | 0.89 |
| 2 | `gemini-4-carbon` | 0.88 |
| 3 | `gemini-3.8-flash` (default) | 0.88 |
| 4 | `gemini-3.1-pro-preview` | 0.86 |
| 5 | `gemini-4-hydrogen` | 0.84 |

Box match: how well its boxes overlap the true extent of the parts (IoU, mean over the ten scenes all of them answered). The first three are close enough that their order may change from run to run; `gemini-3.8-flash` was the cheapest of the five.

### With and without Gemini

| | Match ↑ |
|---|---:|
| Gemini and SAM 3.1 | 0.75 |
| Gemini and SAM 2.1 | 0.73 |
| `--vlm-model none`, or no key | 0.57 |

How well the parts of the finished models cover the pixels the views give them: IoU, mean over eleven scenes ([benchmarks](benchmarks.md)).

Without Gemini these go wrong most: of two parts that mirror one another, such as boots, both may land on the same side (the numbers count such a pair as one part, so they flatter this mode), and a part that looks like what it covers, such as face armour on a horse, can be missed. It also takes longer, since the parts are placed twice.

### Outputs

Each scene writes to `<out>/<scene_name>/`. Choose a different directory from the input scene and distinct scene names in a batch. Cached boxes and masks are checked against the inputs and models before reuse.

A part with fewer than 20 assigned pixels in every solver view is omitted with a warning and listed in `report.json` under `not_found`. If no part qualifies, assembly fails. When reusing a directory, use the current manifest or report, not a directory listing, to identify the files from this run.

| File | Description |
|---|---|
| `<scene_name>_assembled.glb` | Final modular GLB with base mesh (original skeleton preserved) + all fitted parts (`--output-mode assembled\|both`) |
| `base.glb` | Copied verbatim unless `--warp model` adjusts proportions, in which case the adjusted base, rig and animations are serialized (`--output-mode parts\|both`) |
| `parts/<name>.glb` | One fitted GLB per part, with its size and its changed shape baked in |
| `assembly.json` | glTF 2.0 (`+Y` up, `+Z` forward, right-handed, metres) placement manifest with exact proper `SE(3)` transforms (`position`, `rotation_quat_xyzw`, `scale`, `matrix_4x4`), bounds, and layer order |
| `stage5_final.png` | The concept views, and under each the assembled result seen the same way |
| `report.json` | Timings, paths, part settings, `not_found`, resolved `vlm_model` (also `gemini_model` for compatibility), `masks_by`, `feature_model`. With `--contact`, `crossings_after` is measured after layer ordering; `stage5.crossings_after` is the intermediate count. |
| `config.yaml` | The settings of the run, to change and pass back with `--config` |

#### Separated Part Frame (`--part-frame`)

- **`local` (default):** Each `parts/<name>.glb` is centered at `(0, 0, 0)` in its local rigid frame; `assembly.json` stores the exact proper `SE(3)` transform (`scale = [1, 1, 1]`, `det(R) = +1`) to place it onto `base.glb`.
- **`world`:** Each `parts/<name>.glb` stores final base-aligned world vertices directly; `assembly.json` records identity placement transforms alongside `world_pivot` and `world_orientation_quat_xyzw`.

#### What May Happen to a Part's Shape (`--affine`, `--deform`)

Every part is moved, turned and sized evenly (a similarity transform, `Sim(3)`) to match the concept views. Two more things may happen to it, and each can be set for all parts or for single ones:

- **`--affine 0|1` (default `1`):** one matrix for the whole part, so that its proportions may change: longer, wider, flatter.
- **`--deform X` (default `1`, from `0` to `4`):** a smooth free-form deformation on top, which differs from place to place: bending, bulging, tapering. The default allows a small amount, enough to put right what an affine map cannot. `X` divides what it costs; `0` is never.

| | proportions change | deforms |
|---|---|---|
| default | yes | a little |
| `--deform cape=3` | yes | more |
| `--deform belt=0` | yes | never |
| `--affine sash=0` | no | a little |
| `--affine sword=0 --deform sword=0` | no | never: it keeps its exact shape |

Name a part by its file name in `parts_raw/` without the extension. `--deform 2 belt=0` sets all parts and one exception. With several scenes in one call, each scene uses the names it has. `report.json` records every part's values. `--flex` is the old name of `--deform`.

With `--contact`, `--deform` also sets how far a part's surface may move to resolve intersections: at `1` each vertex may move up to 4.8 % of the base model's bounding-box diagonal (1.8 % under a part that never deforms).

## 5. Run from Python

```python
from partfit import assemble_scene, load_separated_assembly

report = assemble_scene(
    scene_dir="my_character",
    out_dir="partfit_out/my_character",
    output_mode="both",   # "assembled" | "parts" | "both"
    part_frame="local",   # "local" | "world"
    affine=True,          # may proportions change: one value for all parts, or {"sword": False}
    deform=1.0,           # how freely parts deform beyond that, 0-4: one value for all, or {"cape": 3, "sword": 0}
    contact=False,        # also resolve contacts
    warp="model",         # what gives way where the views show other proportions: "model" | "image" | "none"
    vlm_model=None,       # automatic, "provider:model", or "none"
    device="cuda",
)
print("GLB:", report["glb"])
print("Manifest:", report["assembly_manifest"])
print("Crossings:", report["crossings_before"], "->", report["crossings_after"])  # counted by the contact stage; -1 without it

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
