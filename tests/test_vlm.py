"""Provider routing, image ordering and structured responses without live API calls."""

import json

import numpy as np
import pytest

from partfit.pipeline import vlm

IMAGE = np.zeros((4, 4, 3), np.uint8)
QUESTION = ["front:", IMAGE, "PART_1:", 255 - IMAGE, "Find the hat."]
ANSWER = {"parts": {"PART_1": {"description": "hat", "boxes": {"front": [0, 50, 100, 200]}}}}


@pytest.fixture
def sent(monkeypatch):
    monkeypatch.delenv("PARTFIT_VLM_MODEL", raising=False)
    for keys in vlm.KEYS.values():
        for key in keys:
            monkeypatch.delenv(key, raising=False)
    calls = []

    def post(url, headers, body, who):
        calls.append((url, headers, body, who))
        text = json.dumps(ANSWER)
        if "fal.run" in url:
            return {"output": f"```json\n{text}\n```"}
        if "googleapis" in url:
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}
        if "api.anthropic" in url:
            return {"content": [{"type": "text", "text": text}]}
        return {"choices": [{"message": {"content": text}}]}

    monkeypatch.setattr(vlm, "post_json", post)
    return calls


@pytest.mark.parametrize("key", ["FAL_KEY", "FAL_API_KEY"])
def test_fal_one_call_keeps_image_order_and_overrides_google(sent, monkeypatch, key):
    monkeypatch.setenv(key, "secret")
    monkeypatch.setenv("GEMINI_API_KEY", "other")
    assert vlm.ask("fal:vendor/model", QUESTION, ["PART_1"], ["front"]) == ANSWER
    ((url, headers, body, who),) = sent
    assert url == "https://fal.run/openrouter/router/vision"
    assert headers == {"Authorization": "Key secret"}
    assert "secret" not in url + str(body) + who
    assert body["model"] == "vendor/model"
    assert body["image_urls"] == [
        "data:image/png;base64," + vlm._png(x) for x in (IMAGE, 255 - IMAGE)
    ]
    assert body["prompt"] == "front:\n[Image 1]\nPART_1:\n[Image 2]\nFind the hat."


@pytest.mark.parametrize(
    ("key", "model", "host", "expected"),
    [
        ("GEMINI_API_KEY", "gemini-x", "googleapis.com", "gemini-x"),
        ("OPENROUTER_API_KEY", "gemini-x", "openrouter.ai", "google/gemini-x"),
        ("OPENROUTER_API_KEY", "openai/gpt-4o", "openrouter.ai", "openai/gpt-4o"),
        (
            "AI_GATEWAY_API_KEY",
            "vercel:anthropic/claude-sonnet-4.6",
            "vercel.sh",
            "anthropic/claude-sonnet-4.6",
        ),
        ("OPENAI_API_KEY", "openai:gpt-4o", "api.openai.com", "gpt-4o"),
        (
            "ANTHROPIC_API_KEY",
            "anthropic:claude-sonnet-4-6",
            "api.anthropic.com",
            "claude-sonnet-4-6",
        ),
    ],
)
def test_provider_models(sent, monkeypatch, key, model, host, expected):
    monkeypatch.setenv(key, "secret")
    assert vlm.ask(model, QUESTION, ["PART_1"], ["front"]) == ANSWER
    ((url, headers, body, who),) = sent
    assert host in url and expected == body.get("model", url.split("/")[-1].split(":")[0])
    assert "secret" in str(headers) and "secret" not in url + str(body) + who


def test_no_silent_fallback_or_invalid_answer(sent, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "other")
    with pytest.raises(RuntimeError, match="FAL_KEY"):
        vlm.ask("fal:google/gemini-x", QUESTION, ["PART_1"], ["front"])
    assert not sent
    monkeypatch.setenv("FAL_KEY", "x")
    with pytest.raises(RuntimeError, match="invalid part JSON"):
        vlm.ask("fal:google/gemini-x", QUESTION, ["PART_1"], ["front", "back"])


def test_generic_google_key_is_explicit_only_and_blocked_response_is_clear(sent, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "other")
    assert vlm.resolve() is None
    assert vlm.resolve("gemini-x") == "google:gemini-x"
    monkeypatch.setattr(vlm, "post_json", lambda *_: {"promptFeedback": {"blockReason": "OTHER"}})
    with pytest.raises(RuntimeError, match="invalid part JSON"):
        vlm.ask("google:gemini-x", QUESTION, ["PART_1"], ["front"])


@pytest.mark.parametrize("box", [[0, 20, 30, 1001], [30, 0, 10, 20], [False, 0, 10, 20]])
def test_normalized_boxes_are_checked_even_without_structured_output(sent, monkeypatch, box):
    monkeypatch.setenv("FAL_KEY", "x")
    answer = {"parts": {"PART_1": {"description": "hat", "boxes": {"front": box}}}}
    monkeypatch.setattr(vlm, "post_json", lambda *_: {"output": json.dumps(answer)})
    with pytest.raises(RuntimeError, match="normalized boxes"):
        vlm.ask("fal:vendor/model", QUESTION, ["PART_1"], ["front"])


def test_custom_endpoint_uses_its_own_key_and_unmodified_model_id(sent, monkeypatch):
    monkeypatch.setenv("PARTFIT_VLM_BASE_URL", "https://example.org/v1/")
    monkeypatch.setenv("PARTFIT_VLM_API_KEY", "custom-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    assert vlm.ask("custom:future-vlm:latest", QUESTION, ["PART_1"], ["front"]) == ANSWER
    ((url, headers, body, _),) = sent
    assert url == "https://example.org/v1/chat/completions"
    assert headers == {"Authorization": "Bearer custom-key"}
    assert body["model"] == "future-vlm:latest"
