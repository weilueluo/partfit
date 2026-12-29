"""Stage 2: which part every pixel of the pictures shows. A VLM boxes the parts; SAM (segment.py) turns the boxes into masks. Or, without a VLM, match.py."""
from __future__ import annotations

import hashlib
import itertools
import json
import warnings
from dataclasses import field, make_dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from partfit.core.types import Mesh
from partfit.pipeline import common as C
from partfit.pipeline import segment as S
from partfit.pipeline import vlm
from partfit.pipeline.calibrate import CalibratedConceptView, square
from partfit.pipeline.features import MODEL as FEATURE_MODEL
from partfit.pipeline.match import label_pictures, settle

FORMAT = 8
# boxes: per view [ymin, xmin, ymax, xmax], of 1000, where the VLM gave one; masks: per view, what SAM took from it
PartGrounding = make_dataclass("PartGrounding", ["name", "description", ("boxes", dict, field(default_factory=dict)), ("masks", dict, field(default_factory=dict))])
# by_looks: nobody said where the parts are, they were found by what they look like (match.py)
SceneGrounding = make_dataclass("SceneGrounding", ["parts", "part_order", "label_maps", ("by_looks", bool, False), ("model", str, "none"), ("masks_by", str, "")])


def _fingerprint(vnames, views, concepts, part_order, part_gpus, base_gpu, model):
    digest = hashlib.sha256(json.dumps([FORMAT, vlm.cache_identity(model), vnames, part_order, _ASK]).encode())

    def add(array):
        a = np.ascontiguousarray(array)
        digest.update(str((a.shape, a.dtype)).encode())
        digest.update(a)

    for name in vnames:
        add(concepts[name])
        add(views[name].fg)
        cam = views[name].cam
        if cam is not None:
            add([cam.right, cam.up, cam.ray])
    for mesh in [base_gpu, *(part_gpus[p] for p in part_order)]:
        if mesh is not None:
            for tensor in (mesh.verts_full, mesh.faces_full, mesh.norms_full, mesh.vcol_full):
                add(tensor.detach().cpu().numpy())
    return digest.hexdigest()


def _cached_json(path):
    if path and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (ValueError, OSError):
            pass
    return {}

_ASK = """Find every loose part in the pictures of the complete subject. Each is there once; of two that mirror one another, one is on the left and one on the right. The pictures go around the subject: what is on the right of the front picture is on the left of the back picture, and it is the side that the left picture looks at; what is on the left of the front picture is on the right of the back picture, and the right picture looks at it.
Answer with JSON: {"parts": {"PART_1": {...}, ...}}, for each part
- "description": a few words that describe this part and nothing else, by its colour, material and form as the subject's pictures show it
- "boxes": for each of VIEWS the box [ymin, xmin, ymax, xmax] tightly around everything that can be seen of it, from 0 to 1000 in that picture, or [] if nothing can"""
def _part_picture(part: C.GpuMesh, ren: C.Renderer, size: int = 320) -> np.ndarray:
    """The part as given, from four sides, next to one another."""
    v = part.verts_full.detach().cpu().numpy()
    lo, hi = v.min(0), v.max(0)
    cams = []
    for eye in ((0.0, -1.0, 0.0), (0.65, -0.7, 0.3), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        ray = -C.unit(np.array(eye))
        right = C.unit(np.cross(ray, [0.0, 0.0, 1.0]))
        cams.append(C.OrthoCamera("part", right, np.cross(right, ray), ray, 0.5 * (lo + hi), size / float(np.linalg.norm(hi - lo)), size))
    shown = ren.render_views_vcol(part.verts_full, part.faces_full, part.vcol_full, part.norms_full, cams, resolution=size, shade=True, antialias=True, bg_color=0.94)[0]
    return np.concatenate((shown.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), 1)
def _call_vlm(views: dict[str, CalibratedConceptView], concepts: dict[str, np.ndarray], parts: list[C.GpuMesh], ren: C.Renderer, model: str) -> dict:
    """Where the pictures show each part, and what it looks like there: asked with pictures of the parts, not with their names."""
    vnames, said = [v for v in C.CARDINAL_VIEWS if v in views], []
    for vn in vnames:
        said += [f"The complete subject, {vn}:", square(concepts[vn])]
    for i, part in enumerate(parts, 1):
        said += [f"The loose part PART_{i} from four sides, not placed or turned as on the subject:", _part_picture(part, ren)]
    return vlm.ask(model, [*said, _ASK.replace("VIEWS", ", ".join(vnames))], [f"PART_{i}" for i in range(1, len(parts) + 1)], vnames)
def _one_place(boxes: dict[str, dict[str, list[int]]], cams: dict[str, C.OrthoCamera]) -> None:
    """Two pictures from opposite sides show the same outline mirrored, so a part's box in one overlaps its box in the other. Of two parts that
    look alike the VLM now and then says the one for the other: where neither part's boxes overlap, and exchanged both do, they are exchanged."""
    for a, b in (("front", "back"), ("left", "right")):
        if a not in cams or b not in cams:
            continue
        def place(view: str, box: list[int]) -> np.ndarray:  # ((from, to) across, (from, to) down), as the first of the two sees it
            cam, ref = cams[view], cams[a]
            across = (cam.center_3d + ((np.array(box[1::2]) / 1000 - 0.5) * cam.img_size / cam.px_per_m)[:, None] * cam.right - ref.center_3d) @ ref.right
            down = (cam.center_3d - ((np.array(box[::2]) / 1000 - 0.5) * cam.img_size / cam.px_per_m)[:, None] * cam.up - ref.center_3d) @ -ref.up
            return np.sort([across, down])
        def meet(p: str, q: str) -> bool:
            x, y = place(a, boxes[p][a]), place(b, boxes[q][b])
            return bool((np.maximum(x[:, 0], y[:, 0]) < np.minimum(x[:, 1], y[:, 1])).all())
        for p, q in itertools.combinations([p for p in boxes if boxes[p].get(a) and boxes[p].get(b)], 2):
            if not meet(p, p) and not meet(q, q) and meet(p, q) and meet(q, p):
                boxes[p][b], boxes[q][b] = boxes[q][b], boxes[p][b]
def ground_parts_in_concepts(views: dict[str, CalibratedConceptView], concepts: dict[str, np.ndarray], part_meshes: dict[str, Mesh], part_gpus: dict[str, C.GpuMesh], base_gpu: C.GpuMesh, ren: C.Renderer,
                             cache_dir: Path | None = None, vlm_model: str | None = None, device: str = "cuda") -> SceneGrounding:
    """Reuse cached boxes and masks for this VLM, or match locally with ``none``."""
    model = vlm.resolve(vlm_model)
    part_order, vnames = sorted(part_meshes.keys()), [v for v in C.CARDINAL_VIEWS if v in views]
    sz = views[vnames[0]].rgb.shape[0]
    gp, mp, rp = ((cache_dir / f) if cache_dir else None for f in ("stage2_grounding.json", "stage2_masks.npz", "stage2_vlm_raw.json"))
    asked = model or "none"
    key = _fingerprint(vnames, views, concepts, part_order, part_gpus, base_gpu, asked) if cache_dir else ""
    segmenter = "fal-sam-3.1" if asked != "none" and S.provider() else S.LOCAL_MODEL
    mask_key = f"{key}:{segmenter}:{FEATURE_MODEL}:{sz}"
    meta = _cached_json(gp)
    if mp and mp.is_file() and meta.get("key") == mask_key:
        try:
            with np.load(mp) as npz:
                if npz["key"].item() == mask_key:
                    parts = {p: PartGrounding(p, **meta["parts"][p], masks={vn: npz[f"union__{p}__{vn}"] for vn in vnames}) for p in part_order}
                    labels = {vn: npz[f"label__{vn}"] for vn in vnames}
                    return SceneGrounding(parts, part_order, labels, asked == "none", asked, meta["masks_by"])
        except (BadZipFile, EOFError, KeyError, TypeError, ValueError, OSError):
            pass  # Interrupted writes are cache misses, not assembly failures.
    sees, parts = {vn: square(concepts[vn]) for vn in vnames}, {p: PartGrounding(p, p) for p in part_order}
    if asked == "none":
        if model is None:
            warnings.warn("No default VLM key: matching parts locally (docs/quickstart.md)", stacklevel=2)
        masks_by = "SAM 2.1 and DINOv2, without a VLM"
        lmaps = label_pictures({vn: views[vn] for vn in vnames}, sees, base_gpu, [part_gpus[p] for p in part_order], ren, device)
        for i, pid in enumerate(part_order, 1):
            parts[pid].masks = {vn: lmaps[vn] == i for vn in vnames}
    else:
        raw = _cached_json(rp)
        tags = [f"PART_{i}" for i in range(1, len(part_order) + 1)]
        if raw.get("key") != key or not vlm.valid_parts(raw, tags, vnames):
            answer = _call_vlm(views, concepts, [part_gpus[p] for p in part_order], ren, asked)
            if not vlm.valid_parts(answer, tags, vnames):
                raise RuntimeError(f"{asked} returned invalid part descriptions or boxes for the requested views")
            raw = {"format": FORMAT, "key": key, "model": asked, "parts": answer["parts"]}
            if rp:
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        lmaps, regions = {vn: np.zeros((sz, sz), np.int32) for vn in vnames}, []
        boxes = {pid: {vn: box for vn, box in raw["parts"][f"PART_{i}"]["boxes"].items() if vn in views and len(box) == 4} for i, pid in enumerate(part_order, 1)}
        _one_place(boxes, {vn: views[vn].cam for vn in vnames})
        for i, pid in enumerate(part_order, 1):
            said = raw["parts"][f"PART_{i}"]
            parts[pid] = PartGrounding(pid, said["description"], boxes[pid], {vn: np.zeros((sz, sz), bool) for vn in vnames})
            for vn in vnames:
                y0, x0, y1, x1 = (min(max(c / 1000, 0.0), 1.0) for c in boxes[pid].get(vn) or (0, 0, 0, 0))
                if x1 > x0 and y1 > y0:
                    regions.append((i, pid, S.Region(vn, said["description"], (x0, y0, x1, y1))))
        masks, masks_by = S.segment(sees, [r for *_, r in regions], device)
        for (i, pid, r), m in zip(regions, masks):
            parts[pid].masks[r.view] = m = (np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((sz, sz), Image.Resampling.BOX)) > 127) & views[r.view].fg
            lmaps[r.view][m] = i
        claims = {vn: np.stack([parts[p].masks[vn] for p in part_order]) for vn in vnames}
        for vn, (several, labels) in settle({vn: views[vn] for vn in vnames}, sees, claims, [part_gpus[p] for p in part_order], ren, device).items():
            lmaps[vn][several] = labels
    if gp and mp:
        gp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(mp, key=mask_key, **{f"label__{vn}": lmaps[vn] for vn in vnames}, **{f"union__{p}__{vn}": g.masks[vn] for p, g in parts.items() for vn in vnames})
        gp.write_text(json.dumps({"format": FORMAT, "key": mask_key, "vlm_model": asked, "masks_by": masks_by, "part_order": part_order, "parts": {p: {"description": g.description, "boxes": g.boxes} for p, g in parts.items()}}, indent=2), encoding="utf-8")
    return SceneGrounding(parts, part_order, lmaps, asked == "none", asked, masks_by)
