"""The whole pipeline on a small scene: a diamond, and a smaller one that the pictures show over its tip."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from partfit import Asset, GltfCodec
from partfit.core.types import Mesh

torch = pytest.importorskip("torch")
pytest.importorskip("warp")

from partfit.pipeline import calibrate, grounding, solve_pose  # noqa: E402
from partfit.pipeline import common as C  # noqa: E402
from partfit.pipeline.crossings import audit_full_stack_crossings  # noqa: E402
from partfit.pipeline.pipeline import _detected, assemble_scene  # noqa: E402

SIZE = 400
RED = torch.tensor([0.8, 0.1, 0.1])


def test_missing_parts_are_excluded_and_labels_renumbered():
    labels = np.full((10, 10), 2, dtype=np.int32)
    labels[0] = 1
    scene = grounding.SceneGrounding({"boot": None, "hat": None}, ["boot", "hat"], {"front": labels})
    found = _detected(scene)
    assert found.part_order == ["hat"]
    np.testing.assert_array_equal(found.label_maps["front"], labels == 2)
    labels.fill(0)
    with pytest.raises(ValueError, match="No parts detected"):
        _detected(scene)


def test_assembly_refuses_in_place_output_before_loading(tmp_path):
    with pytest.raises(ValueError, match="overlaps"):
        assemble_scene(tmp_path, tmp_path, output_mode="parts")


def test_batch_continues_after_one_scene_fails(tmp_path, monkeypatch, capsys):
    from partfit.cli import main
    from partfit.pipeline import pipeline

    def assemble(scene, out, **kwargs):
        if scene.name == "bad":
            raise ValueError("bad input")
        return {"pair": scene.name, "output_mode": "assembled", "total_s": 0}

    monkeypatch.setattr(pipeline, "assemble_scene", assemble)
    monkeypatch.setattr(C, "Renderer", lambda device: None)
    assert main(["assemble", "bad", "good", "--out", str(tmp_path)]) == 1
    text = capsys.readouterr()
    assert "good" in text.out and "bad input" in text.err


def test_skin_is_mapped_by_joint_name_or_explicitly_dropped(humanoid, quadruped):
    from dataclasses import replace

    names = humanoid.skeleton.names[::-1]
    remapped = C._part_on_base(humanoid, replace(humanoid, skeleton=replace(humanoid.skeleton, names=names)), "coat")
    np.testing.assert_array_equal(remapped.skin.joints[:, 0], len(names) - 1 - humanoid.meshes[0].skin.joints[:, 0])
    with pytest.warns(UserWarning, match="exporting as static"):
        assert C._part_on_base(humanoid, quadruped, "coat").skin is None


def diamond(centre, size, name: str) -> Mesh:
    """All of its outline is aslant: the flat sides of a box, seen end-on, are nothing that could be fitted."""
    ends = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    faces = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    return Mesh(ends * np.array(size) / 2 + centre, np.array(faces), name)


def test_a_part_is_put_where_the_pictures_show_it(monkeypatch, tmp_path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        monkeypatch.setattr(calibrate, "patches", lambda x: torch.nn.functional.normalize(x - 0.7, dim=1))
    body, hat = diamond((0, 0, 0), (1.0, 0.6, 2.0), "base"), diamond((0, 0, 0.9), (0.6, 0.5, 0.5), "hat")  # over its tip; z is up
    scene, ren = tmp_path / "scene", C.Renderer(device=device)
    (scene / "views").mkdir(parents=True)
    (scene / "parts_raw").mkdir()
    (scene / "meta.json").write_text(json.dumps({"up_axis": "+Y", "forward_axis": "+Z"}))
    GltfCodec().write(scene / "base.glb", Asset((body,)))
    GltfCodec().write(scene / "parts_raw" / "hat.glb", Asset((diamond((3, 0, 0), (6.0, 5.0, 5.0), "hat"),)))  # elsewhere, and ten times too large
    *_, up, fwd = C.load_pair_scene(scene)
    axes = C.build_cardinal_axes(up, fwd)
    cams = [C.OrthoCamera(v, *axes[v], np.array([0.0, 0.0, 0.15], np.float32), 150.0, SIZE) for v in C.CARDINAL_VIEWS]
    seen = []
    for mesh in (body, hat):
        g = C.build_gpu_mesh(mesh, mesh.name, center=False, proxy_faces=100, device=device)
        colour = g.vcol_full if mesh is body else RED.to(device).expand_as(g.vcol_full)
        seen.append(ren.render_views_vcol(g.verts_full, g.faces_full, colour, g.norms_full, cams, resolution=SIZE, shade=True, antialias=False, bg_color=1.0))
    masks, found = {}, {}
    for i, view in enumerate(C.CARDINAL_VIEWS):
        masks[view] = (seen[1][1][i, ..., 0] > 0.5).cpu().numpy()
        picture = np.where(masks[view][..., None], seen[1][0][i].cpu().numpy(), seen[0][0][i].cpu().numpy())
        Image.fromarray((picture * 255).astype(np.uint8)).save(scene / "views" / f"{view}.png")
        ys, xs = np.nonzero(masks[view])
        found[view] = [int(c * 1000 / SIZE) for c in (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1)]
    answer = {"parts": {"PART_1": {"description": "red hat", "boxes": found}}}
    monkeypatch.setattr(grounding.vlm, "ask", lambda *_: answer)
    monkeypatch.setattr(grounding.S, "segment", lambda pictures, regions, device: ([masks[r.view] for r in regions], "nobody"))
    monkeypatch.setattr(solve_pose, "resemblance", lambda pictures, masks, scenes: torch.ones(len(scenes), device=scenes.device))  # its model is large
    report = assemble_scene(scene, tmp_path / "out", device=device, gemini_model="google:gemini-x", output_mode="parts", part_frame="world", contact=True)
    assert report["vlm_model"] == report["gemini_model"] == "google:gemini-x"
    assert report["masks_by"] == "nobody"
    fitted = GltfCodec().read(next((tmp_path / "out").rglob("hat.glb"))).meshes
    base = GltfCodec().read(tmp_path / "out" / "base.glb").meshes[0]
    assert report["crossings_after"] == audit_full_stack_crossings(base, list(fitted))[1]
    got = np.concatenate([m.vertices for m in fitted])
    assert np.allclose(got.min(0), hat.vertices.min(0), atol=0.08) and np.allclose(got.max(0), hat.vertices.max(0), atol=0.08)
