"""OpenAI ``image_url`` parts must render as images in the Qwen3-VL family.

The cord-receipts example stores images as OpenAI-style
``{"type": "image_url", "image_url": {"url": "data:..."}}`` parts. The Qwen3-VL
renderer family only recognized ``{"type": "image", ...}`` and silently skipped
every other part type, so a server-side render that did not run
``normalize_messages`` first trained on the text alone with no error.
"""

from __future__ import annotations

import base64
import io

import pytest
from fireworks.training import sdk
from PIL import Image

from training.renderer.errors import RendererError
from training.renderer.qwen3 import Qwen3VLInstructRenderer, Qwen3VLRenderer
from training.renderer.qwen3_5 import Qwen3_5Renderer


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


class _ImageProcessor:
    merge_size = 2
    patch_size = 14

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        return 16


def _image_data_uri() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (28, 28), (200, 10, 10)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_RENDERERS = [Qwen3VLRenderer, Qwen3VLInstructRenderer, Qwen3_5Renderer]
_RENDERER_IDS = [cls.__name__ for cls in _RENDERERS]


def _render(renderer, content):
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": "ok"},
    ]
    model_input, _ = renderer.build_supervised_example(messages)
    return model_input


def _expanded_tokens(model_input) -> list[int]:
    return [
        token
        for chunk in model_input.chunks
        for token in (chunk.tokens if isinstance(chunk, sdk.types.EncodedTextChunk) else [0] * chunk.length)
    ]


@pytest.mark.parametrize("renderer_cls", _RENDERERS, ids=_RENDERER_IDS)
@pytest.mark.parametrize(
    "openai_part",
    [
        {"type": "image_url", "image_url": {"url": "{uri}"}},
        {"type": "image_url", "image_url": "{uri}"},
    ],
    ids=["dict-url", "string-url"],
)
def test_image_url_renders_like_internal_image_part(renderer_cls, openai_part):
    uri = _image_data_uri()
    renderer = renderer_cls(_CharTokenizer(), image_processor=_ImageProcessor())
    text = {"type": "text", "text": "Read this receipt."}

    expected = _render(renderer, [{"type": "image", "image": uri}, text])
    part = dict(openai_part)
    if isinstance(part["image_url"], dict):
        part["image_url"] = {"url": uri}
    else:
        part["image_url"] = uri
    actual = _render(renderer, [part, text])

    expected_images = [c for c in expected.chunks if isinstance(c, sdk.types.ImageChunk)]
    actual_images = [c for c in actual.chunks if isinstance(c, sdk.types.ImageChunk)]
    assert len(expected_images) == 1
    assert len(actual_images) == 1
    assert actual_images[0].data == expected_images[0].data
    assert actual_images[0].expected_tokens == expected_images[0].expected_tokens
    assert _expanded_tokens(actual) == _expanded_tokens(expected)
    rendered_text = "".join(chr(t) for t in _expanded_tokens(actual) if t != 0)
    assert "<|vision_start|>" in rendered_text
    assert "<|vision_end|>" in rendered_text


@pytest.mark.parametrize("renderer_cls", _RENDERERS, ids=_RENDERER_IDS)
def test_image_typed_part_with_image_url_payload_renders(renderer_cls):
    uri = _image_data_uri()
    renderer = renderer_cls(_CharTokenizer(), image_processor=_ImageProcessor())
    text = {"type": "text", "text": "Read this receipt."}
    expected = _render(renderer, [{"type": "image", "image": uri}, text])
    actual = _render(renderer, [{"type": "image", "image_url": {"url": uri}}, text])
    assert len([c for c in actual.chunks if isinstance(c, sdk.types.ImageChunk)]) == 1
    assert _expanded_tokens(actual) == _expanded_tokens(expected)


@pytest.mark.parametrize("renderer_cls", _RENDERERS, ids=_RENDERER_IDS)
def test_image_url_in_tool_message_renders(renderer_cls):
    uri = _image_data_uri()
    renderer = renderer_cls(_CharTokenizer(), image_processor=_ImageProcessor())
    messages = [
        {"role": "user", "content": "Read the receipt."},
        {"role": "tool", "name": "read_receipt", "tool_call_id": "c1",
         "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "receipt"}]},
        {"role": "assistant", "content": "ok"},
    ]
    model_input, _ = renderer.build_supervised_example(messages)
    assert len([c for c in model_input.chunks if isinstance(c, sdk.types.ImageChunk)]) == 1


@pytest.mark.parametrize("renderer_cls", _RENDERERS, ids=_RENDERER_IDS)
def test_unknown_content_part_type_raises(renderer_cls):
    renderer = renderer_cls(_CharTokenizer(), image_processor=_ImageProcessor())
    with pytest.raises(RendererError, match="Unsupported content part type"):
        _render(renderer, [{"type": "video", "video": "clip.mp4"}, {"type": "text", "text": "hi"}])


@pytest.mark.parametrize("renderer_cls", _RENDERERS, ids=_RENDERER_IDS)
@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url"},
        {"type": "image_url", "image_url": {}},
        {"type": "image_url", "image_url": {"url": 123}},
    ],
    ids=["missing", "empty-dict", "non-string-url"],
)
def test_malformed_image_url_raises(renderer_cls, part):
    renderer = renderer_cls(_CharTokenizer(), image_processor=_ImageProcessor())
    with pytest.raises(RendererError, match="missing a URL"):
        _render(renderer, [part, {"type": "text", "text": "hi"}])
