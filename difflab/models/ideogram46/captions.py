"""Ideogram 4.6's JSON captions, written by the VLM under Ideogram's own magic-prompt system prompts.

The schemas hold the VLM to the shapes those prompts ask for, and each caption is rebuilt in the key order
Ideogram's `CaptionVerifier` checks, so nothing outside it reaches the model. What `magic_prompt.py` drops before the
pipeline sees a caption is dropped here too: a description's `aspect_ratio` and bboxes, an instruction's
`target_canvas`. Both are kept as the canvas the VLM chose.
"""

import json
import math
from collections.abc import Sequence
from typing import Any

from difflab.models.exl3vl import ANY_JSON
from difflab.models.ideogram46.prompts import TEXT_TO_IMAGE_USER

# `image_to_image_v1.txt`'s type tables, in its order.
CHANGES = (
    "object_reference:object_modify",
    "object_reference:object_move",
    "object_add",
    "object_remove",
    "character_reference:character_modify",
    "character_reference:character_move",
    "character_add",
    "character_remove",
    "text_reference:text_modify",
    "text_reference:text_move",
    "text_add",
    "text_remove",
    "style_reference",
    "perspective_shift",
    "spot_change",
    "background_variation",
    "color_palette",
    "layout_reference",
    "background_removal",
    "ui_change",
    "inpainting",
    "upscale",
    "resolution_changes",
    "aspect_ratio_changes",
    "general_edits",
)
KEPT = (
    "object_reference:object_same",
    "character_reference:character_same",
    "text_reference:text_same",
    "background_reference",
    "layout_reference",
    "style_reference",
)
RESTYLED = ("style_reference", "style_transfer", "color_palette")
KEPT_STYLE = ("style_reference", "color_palette")
# `caption_verifier.py`'s instruction_caption_key_order.
INSTRUCTION_KEYS = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)

_TEXT = {"type": "string", "minLength": 1}
_RATIO = {"type": "string", "pattern": r"^[1-9][0-9]{0,3}:[1-9][0-9]{0,3}$"}
_BBOX = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000}, "minItems": 4, "maxItems": 4}


def _object(**fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _entries(types: Sequence[str]) -> dict[str, Any]:
    return {"type": "array", "items": _object(type={"enum": list(types)}, desc=_TEXT)}


DESCRIPTION = {
    **ANY_JSON,
    **_object(
        aspect_ratio=_RATIO,
        high_level_description=_TEXT,
        compositional_deconstruction=_object(
            background=_TEXT,
            elements={
                "type": "array",
                "items": {
                    "anyOf": [
                        {**_object(type={"const": "obj"}, bbox=_BBOX, desc=_TEXT), "required": ["type", "desc"]},
                        {
                            **_object(type={"const": "text"}, bbox=_BBOX, text=_TEXT, desc=_TEXT),
                            "required": ["type", "text", "desc"],
                        },
                    ]
                },
            },
        ),
    ),
}


def instruction_schema(pictures: int) -> dict[str, Any]:
    """The prompt forbids every `_remove` type once there is more than one picture."""
    changes = CHANGES if pictures == 1 else tuple(kind for kind in CHANGES if not kind.endswith("_remove"))
    caption = _object(
        high_level_instruction=_TEXT,
        content_change_instructions=_entries(changes),
        content_that_stay_the_same=_entries(KEPT),
        style_change_instructions=_entries(RESTYLED),
        style_that_stay_the_same=_entries(KEPT_STYLE),
    )
    return {**ANY_JSON, **_object(target_canvas=_object(aspect_ratio=_RATIO), instruction_caption=caption)}


def ratio(width: int, height: int) -> str:
    divisor = math.gcd(width, height) or 1
    return f"{width // divisor}:{height // divisor}"


def description_request(idea: str, aspect: str) -> str:
    """`TEXT_TO_IMAGE_USER` filled in; an empty `aspect` is "auto", which the prompt has the VLM choose for."""
    return TEXT_TO_IMAGE_USER.replace("{{aspect_ratio}}", aspect or "auto").replace("{{original_prompt}}", idea)


def instruction_request(idea: str, sizes: Sequence[tuple[int, int]]) -> str:
    """The text `build_image_to_image_messages` puts after the pictures: their exact ratios, then the request."""
    ratios = "\n".join(f"  image {i}: {ratio(*size)}" for i, size in enumerate(sizes, start=1))
    return f"REFERENCE IMAGE ASPECT RATIOS:\n{ratios}\n\nUSER PROMPT:\n{idea}"


def _minified(caption: dict[str, Any]) -> str:
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def description(raw: str) -> tuple[str, str]:
    """A text-to-image answer -> the caption the model reads, and the aspect ratio it was composed for."""
    data = json.loads(raw)
    scene = data["compositional_deconstruction"]
    elements = [
        {"type": "obj", "desc": e["desc"]}
        if e["type"] == "obj"
        else {"type": "text", "text": e["text"], "desc": e["desc"]}
        for e in scene["elements"]
    ]
    caption = {
        "high_level_description": data["high_level_description"],
        "compositional_deconstruction": {"background": scene["background"], "elements": elements},
    }
    return _minified(caption), str(data["aspect_ratio"])


def instruction(raw: str) -> tuple[str, str]:
    """An image-to-image answer -> the instruction caption the model reads, and the canvas the VLM chose."""
    data = json.loads(raw)
    given = data["instruction_caption"]
    caption: dict[str, Any] = {"high_level_instruction": given["high_level_instruction"]}
    for key in INSTRUCTION_KEYS[1:]:
        caption[key] = [{"type": entry["type"], "desc": entry["desc"]} for entry in given[key]]
    return _minified({"instruction_caption": caption}), str(data["target_canvas"]["aspect_ratio"])
