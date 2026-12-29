"""Where Stage 2 gets its answer from: Gemini, what it said before, or nobody."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("warp")

from types import SimpleNamespace  # noqa: E402

from partfit.pipeline import common as C  # noqa: E402
from partfit.pipeline import grounding as G  # noqa: E402


@pytest.fixture
def ask(monkeypatch, tmp_path):
    """Runs Stage 2 on one picture of one part; returns who was asked, and what came of it."""
    asked = []
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", *G.RESOLD):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(G.S, "provider", lambda: None)

    def gemini(views, concepts, parts, ren, model):
        asked.append(model)
        return {"parts": {"PART_1": {"description": "red hat", "boxes": {"front": [250, 250, 750, 750]}}}}

    def nobody(*_):
        asked.append("none")
        return {"front": mask.astype(np.int32)}

    monkeypatch.setattr(G, "_call_gemini", gemini)
    monkeypatch.setattr(G, "label_pictures", nobody)
    monkeypatch.setattr(G.S, "segment", lambda pictures, regions, device: ([mask] * len(regions), "SAM"))
    views = {"front": SimpleNamespace(rgb=np.zeros((40, 40, 3), np.uint8), fg=np.ones((40, 40), bool), cam=None)}

    def run(model=None, *, colour=0, name="hat", mesh=None):
        asked.clear()
        found = G.ground_parts_in_concepts(views, {"front": np.full((40, 40, 3), colour, np.uint8)}, {name: None}, {name: mesh}, None, None, tmp_path, model)
        assert np.array_equal(found.label_maps["front"] == 1, mask)
        return list(asked)

    return run


def test_gemini_is_asked_where_there_is_a_key_and_otherwise_nobody(ask, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-partfit-opt-in")
    with pytest.warns(UserWarning, match="GEMINI_API_KEY"):
        assert ask() == ["none"]
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert ask() == [G.GEMINI]
    assert ask() == []  # saved


def test_what_was_saved_for_another_model_is_not_used(ask, tmp_path) -> None:
    assert ask("gemini-a") == ["gemini-a"]
    assert ask("gemini-a") == []
    assert ask("gemini-b") == ["gemini-b"]
    assert ask("none") == ["none"]
    assert json.loads((tmp_path / "stage2_grounding.json").read_text())["gemini_model"] == "none"


def test_cache_tracks_inputs_and_recovers_from_interrupted_writes(ask, tmp_path, monkeypatch):
    assert ask("a") == ["a"]
    assert ask("a", colour=12) == ["a"]
    assert ask("a", colour=12, name="boot") == ["a"]
    (tmp_path / "stage2_masks.npz").write_bytes(b"partial")
    assert ask("a", colour=12, name="boot") == []  # boxes still usable
    monkeypatch.setattr(G.S, "provider", lambda: ("fal", "unused"))
    segment = G.S.segment
    calls = []
    monkeypatch.setattr(G.S, "segment", lambda *args: calls.append(args) or segment(*args))
    assert ask("a", colour=12, name="boot") == []
    assert len(calls) == 1


def test_bad_responses_are_not_cached(ask, tmp_path, monkeypatch):
    monkeypatch.setattr(G, "_call_gemini", lambda *_: {"parts": {}})
    with pytest.raises(RuntimeError, match="boxes"):
        ask("a")
    assert not (tmp_path / "stage2_gemini_raw.json").exists()
    with pytest.raises(RuntimeError, match="no usable JSON"):
        G._decode_answer({"promptFeedback": {"blockReason": "OTHER"}}, "a", gateway=False)


def test_changed_mesh_with_same_filename_invalidates_boxes(ask):
    mesh = SimpleNamespace(verts_full=torch.zeros(3, 3), faces_full=torch.tensor([[0, 1, 2]]),
                           norms_full=torch.ones(3, 3), vcol_full=torch.ones(3, 3))
    assert ask("a", mesh=mesh) == ["a"]
    assert ask("a", mesh=mesh) == []
    mesh.verts_full[0, 1] = 0.1
    assert ask("a", mesh=mesh) == ["a"]


@pytest.mark.parametrize(("key", "reply"), [
    ("GEMINI_API_KEY", lambda text: {"candidates": [{"content": {"parts": [{"text": text}]}}]}),
    ("AI_GATEWAY_API_KEY", lambda text: {"choices": [{"message": {"content": text}}]}),
    ("OPENROUTER_API_KEY", lambda text: {"choices": [{"message": {"content": text}}]}),
])
def test_gemini_can_be_asked_with_any_of_the_keys(monkeypatch, key, reply) -> None:
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", *G.RESOLD):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(key, "secret")
    sent = []
    monkeypatch.setattr(G, "post_json", lambda url, headers, body, who: sent.append((url, headers, body, who)) or reply('{"parts": {}}'))
    assert G._ask_gemini("gemini-x", ["where?", np.zeros((4, 4, 3), np.uint8)], G._answer_schema(["PART_1"], ["front"])) == {"parts": {}}
    url, headers, body, who = sent[0]
    assert "secret" in str(headers) and "secret" not in url + str(body) + who
    assert "gemini-x" in url + str(body)


def test_two_parts_named_the_wrong_way_in_the_back_are_exchanged() -> None:
    cams = {v: C.OrthoCamera(v, *axes, np.zeros(3), 100.0, 400) for v, axes in C.build_cardinal_axes(np.array([0.0, 0, 1]), np.array([0.0, -1, 0])).items()}
    left, right, hat = [800, 520, 950, 630], [800, 370, 950, 480], [50, 260, 400, 740]
    wrong = {"boot_l": {"front": left, "back": left}, "boot_r": {"front": right, "back": right}, "hat": {"front": hat, "back": hat}}
    G._one_place(wrong, cams)
    assert wrong == {"boot_l": {"front": left, "back": right}, "boot_r": {"front": right, "back": left}, "hat": {"front": hat, "back": hat}}
    kept = {p: dict(b) for p, b in wrong.items()}
    G._one_place(kept, cams)
    assert kept == wrong
