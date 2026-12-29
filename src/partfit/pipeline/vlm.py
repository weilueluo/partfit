"""One multi-image request for the boxes and descriptions of all parts in a scene."""

from __future__ import annotations

import base64
import io
import json
import os

import numpy as np
from PIL import Image

from partfit.pipeline.segment import PROVIDERS, post_json

DEFAULT_MODEL = "google/gemini-3.8-flash"
KEYS = {
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
    "vercel": ("AI_GATEWAY_API_KEY",),
    "fal": PROVIDERS["fal"],
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "custom": ("PARTFIT_VLM_API_KEY",),
}
CHAT = {
    "openrouter": "https://openrouter.ai/api/v1",
    "vercel": "https://ai-gateway.vercel.sh/v1",
    "openai": "https://api.openai.com/v1",
}


def _key(provider: str) -> str | None:
    return next((os.environ[k] for k in KEYS[provider] if os.environ.get(k)), None)


def resolve(model: str | None = None) -> str | None:
    """Explicit provider:model IDs are opaque. Only shorthand needs a provider and namespace."""
    model = model or os.environ.get("PARTFIT_VLM_MODEL") or None
    if model == "none" or (model and ":" in model.partition("/")[0]):
        return model
    vendor, _, default = DEFAULT_MODEL.partition("/")
    name = model or default
    if "/" not in name and (os.environ.get("GEMINI_API_KEY") or (model and _key(vendor))):
        return f"{vendor}:{name}"
    for provider in ("openrouter", "vercel", "fal"):
        if _key(provider):
            return f"{provider}:{name if '/' in name else vendor + '/' + name}"
    return model


def cache_identity(model: str) -> tuple[str, str]:
    base = os.environ.get("PARTFIT_VLM_BASE_URL", "") if model.startswith("custom:") else ""
    return model, base.rstrip("/")


def _png(picture: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _fal(model: str, key: str, said: list[str | np.ndarray], schema: dict) -> str:
    # fal takes a list of images separately from the prompt. Keep the label of each image.
    lines, images = [], []
    for item in said:
        if isinstance(item, str):
            lines.append(item)
        else:
            images.append("data:image/png;base64," + _png(item))
            lines.append(f"[Image {len(images)}]")
    answer = post_json(
        "https://fal.run/openrouter/router/vision",
        {"Authorization": f"Key {key}"},
        {
            "model": model,
            "image_urls": images,
            "prompt": "\n".join(lines),
            "temperature": 0.0,
            "system_prompt": "Return only JSON matching this schema, without markdown: "
            + json.dumps(schema),
        },
        f"{model} (fal)",
    )
    return answer["output"]


def _request(
    provider: str, model: str, key: str, said: list[str | np.ndarray], schema: dict
) -> str:
    who = f"{model} ({provider})"
    if provider == "google":
        parts = [
            {"text": s}
            if isinstance(s, str)
            else {"inline_data": {"mime_type": "image/png", "data": _png(s)}}
            for s in said
        ]
        answer = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"x-goog-api-key": key},
            {
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                    "temperature": 0.0,
                },
            },
            who,
        )
        return "".join(p.get("text", "") for p in answer["candidates"][0]["content"]["parts"])
    if provider == "anthropic":
        content = [
            {"type": "text", "text": s}
            if isinstance(s, str)
            else {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": _png(s)},
            }
            for s in said
        ]
        answer = post_json(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 8192,
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
            },
            who,
        )
        return "".join(p["text"] for p in answer["content"] if p["type"] == "text")
    if provider == "fal":
        return _fal(model, key, said, schema)
    base = CHAT.get(provider) or os.environ.get("PARTFIT_VLM_BASE_URL")
    if not base:
        raise RuntimeError("custom requires PARTFIT_VLM_BASE_URL (OpenAI-compatible API base)")
    content = [
        {"type": "text", "text": s}
        if isinstance(s, str)
        else {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _png(s)}}
        for s in said
    ]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "parts", "strict": True, "schema": schema},
        },
    }
    answer = post_json(
        f"{base.rstrip('/')}/chat/completions", {"Authorization": f"Bearer {key}"}, body, who
    )
    return answer["choices"][0]["message"]["content"]


def _answer_schema(tags: list[str], views: list[str]) -> dict:
    def obj(of: dict) -> dict:
        return {
            "type": "object",
            "properties": of,
            "required": list(of),
            "additionalProperties": False,
        }

    boxes = obj({v: {"type": "array", "items": {"type": "integer"}} for v in views})
    part = obj({"description": {"type": "string"}, "boxes": boxes})
    return obj({"parts": obj({tag: part for tag in tags})})


def valid_parts(answer: dict, tags: list[str], views: list[str]) -> bool:
    """Apply the same checks to provider responses and saved boxes."""
    if not isinstance(answer, dict):
        return False
    parts = answer.get("parts")
    if not isinstance(parts, dict) or set(parts) != set(tags):
        return False
    for part in parts.values():
        if not isinstance(part, dict) or not isinstance(part.get("description"), str):
            return False
        boxes = part.get("boxes")
        if not isinstance(boxes, dict) or set(boxes) != set(views):
            return False
        for box in boxes.values():
            if not isinstance(box, list) or len(box) not in (0, 4):
                return False
            if not all(type(c) is int and 0 <= c <= 1000 for c in box):
                return False
            if box and (box[2] <= box[0] or box[3] <= box[1]):
                return False
    return True


def ask(model: str, said: list[str | np.ndarray], tags: list[str], views: list[str]) -> dict:
    provider, sep, name = (resolve(model) or "").partition(":")
    if not sep or "/" in provider:
        raise RuntimeError(
            f"No VLM provider for {model}: set a provider key or specify provider:model"
        )
    if provider not in KEYS or not name:
        raise ValueError(
            f"Expected provider:model with provider one of {', '.join(KEYS)}, got {model!r}"
        )
    if not (key := _key(provider)):
        raise RuntimeError(f"{model} requires {' or '.join(KEYS[provider])}")
    try:
        text = _request(provider, name, key, said, _answer_schema(tags, views)).strip()
        if text.startswith("```") and text.endswith("```"):
            text = text[3:-3].removeprefix("json").strip()
        result = json.loads(text)
        if not valid_parts(result, tags, views):
            raise ValueError("expected descriptions and normalized boxes for each part and view")
        return {"parts": result["parts"]}
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{model} ({provider}) returned invalid part JSON: {exc}") from exc
