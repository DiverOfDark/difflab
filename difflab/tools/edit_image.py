"""Qwen-Image-Edit block: a frame in, an edited frame out.

Cached by what went into it, which matters beyond not paying twice: a drawn reference must come
back bit for bit, or every chunk holding it keys differently and the take is rendered again.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from difflab import prompts
from difflab.core import models
from difflab.core.cache import cache as default_cache
from difflab.core.hub import Checkpoint, HubFile, parse_file
from difflab.core.imaging import megapixel_size, resize_to
from difflab.core.keys import key
from difflab.core.settings import EditSettings
from difflab.core.types import Frame
from difflab.models.ideogram46.editor import Editor46
from difflab.models.qwen_edit import Editor
from difflab.models.qwen_image21 import Editor21

VAE_REFERENCE_AREA = 1024 * 1024
"""The pixel area QwenImageEditPlus encodes every input at for its VAE reference latents. Not a knob:
a fact about the pipeline, which `vae_reference_size` exists only to agree with."""


_PICTURE = re.compile(r"\bPicture (\d+)\b")


def named(instruction: str, settings: EditSettings, pictures: int) -> str:
    """Pictures as `engine` was trained to read them: Edit-2511's "Picture 2" is Qwen-Image 2.1's
    `<image2>`, the tag its pipeline puts before each image, and a single image goes untagged. Ideogram 4.6's
    prompting guide calls them "image 1", "image 2" in the order they are passed."""
    if settings.engine == "ideogram-4.6":
        return _PICTURE.sub(lambda match: f"image {match[1]}", instruction)
    if settings.engine != "qwen-image-2.1":
        return instruction
    if pictures == 1:
        return _PICTURE.sub("the image", instruction)
    return _PICTURE.sub(lambda match: f"<image{match[1]}>", instruction)


def spec(settings: EditSettings) -> models.ModelSpec:
    """One registry entry per model file and LoRA stack, so two never share a slot."""
    if settings.engine == "ideogram-4.6":
        weights46 = (
            parse_file(settings.model_46)
            if settings.model_46.startswith("civitai:")
            else Checkpoint.parse(settings.model_46)
        )
        encoder = parse_file(settings.text_encoder_46)
        return models.ModelSpec(
            name=f"ideogram46:{settings.model_46}:{encoder.filename}",
            build=lambda: Editor46(weights46, encoder),
            checkpoints=(weights46.path, encoder.path),
            unload=lambda editor: editor.unload(),
        )
    if settings.engine == "qwen-image-2.1":
        weights, text_encoder, vae = (
            parse_file(settings.model_21),
            parse_file(settings.text_encoder_21),
            parse_file(settings.vae_21),
        )
        loras = [(parse_file(ref), strength) for ref, strength in settings.loras_21()]
        stack = ",".join(f"{lora.filename}*{strength:g}" for lora, strength in loras)
        return models.ModelSpec(
            name=f"qwen_image21:{weights.filename}:{text_encoder.filename}:{vae}:{stack}",
            build=lambda: Editor21(weights, text_encoder, vae, loras),
            checkpoints=(weights.path, text_encoder.path, vae.path),
            unload=lambda editor: editor.unload(),
        )
    aio = HubFile.parse(settings.checkpoint)
    return models.ModelSpec(
        name=f"qwen_edit:{aio.filename}",
        build=lambda: Editor(aio),
        checkpoints=(aio.path,),
        unload=lambda editor: editor.unload(),
    )


def edit(
    frame: Frame,
    instruction: str,
    settings: EditSettings | None = None,
    negative_prompt: str = prompts.NEGATIVE_PROMPT,
    size: tuple[int, int] | None = None,
    donors: Sequence[Frame] = (),
) -> Frame:
    """Apply `instruction` to `frame`, delivered at `size` (default: the settings' megapixels).

    The input is resized to the output size before it is handed over. `donors` are Picture 2 onward,
    passed as they are: the size stays explicit, since diffusers otherwise takes the output geometry
    from the LAST image passed, which for a donor is the wrong picture.
    """
    settings = (settings or EditSettings()).drawing()
    target = size or megapixel_size(frame.width, frame.height, settings.megapixels)

    def produce() -> Frame:
        model: Any = models.registry.acquire(spec(settings))
        resized = resize_to(frame.pil(), target)
        edited = model.edit(
            resized,
            named(instruction, settings, 1 + len(donors)),
            negative_prompt=negative_prompt,
            steps=settings.sampling[0],
            cfg=settings.sampling[1],
            seed=settings.seed,
            donors=[donor.pil() for donor in donors],
            **_engine_knobs(settings),
        )
        return Frame.from_pil(edited, origin=f"edited({frame.origin})" if frame.origin else "edited")

    made = key(
        "edit_image",
        1,
        frame=frame.pixels,
        instruction=instruction,
        settings=settings,
        negative=negative_prompt,
        size=size,
        **({"donors": [donor.pixels for donor in donors]} if donors else {}),
    )
    return default_cache.frame(made, produce)


def _engine_knobs(settings: EditSettings) -> dict[str, Any]:
    if settings.engine == "qwen-image-2.1":
        return {"turbo": settings.turbo}
    if settings.engine == "ideogram-4.6":
        return {"snapback": settings.snapback}
    return {}


def create(prompt: str, aspect: str, settings: EditSettings, references: Sequence[Frame] = ()) -> Frame:
    """A picture from words and `references` on a fresh canvas, on Qwen-Image 2.1 unless Ideogram 4.6 is chosen: the
    AIO and H3 need a picture to start from. `aspect` is "W:H"; the size is the settings' megapixels at it, on the
    /32 grid the pipelines would floor to."""
    settings = settings.creating()
    w, h = (int(part) for part in aspect.split(":"))
    size = tuple(max(32, round(side / 32) * 32) for side in megapixel_size(w, h, settings.megapixels))

    def produce() -> Frame:
        model: Any = models.registry.acquire(spec(settings))
        steps, cfg = settings.sampling
        made = model.create(
            named(prompt, settings, len(references)) if references else prompt,
            size,
            steps=steps,
            cfg=cfg,
            seed=settings.seed,
            references=[reference.pil() for reference in references],
            **({"turbo": settings.turbo} if settings.engine == "qwen-image-2.1" else {}),
        )
        return Frame.from_pil(made, origin="created")

    made = key(
        "create_image",
        1,
        prompt=prompt,
        settings=settings,
        size=size,
        **({"references": [reference.pixels for reference in references]} if references else {}),
    )
    return default_cache.frame(made, produce)


def vae_reference_size(frame: Frame, area: int = VAE_REFERENCE_AREA) -> tuple[int, int]:
    """The size diffusers encodes `frame` at as its VAE reference: `area`, on the /32 grid.

    Output at exactly this size and an in-place edit lands on the reference latent 1:1, so the model
    replaces around the subject instead of re-composing it; a mismatched size is where a plate's zoom
    and crop drift come from. Each axis rounds to /32 on its own, so the result can sit up to ~1.5%
    off the input's aspect.

    Not `minimax_h3.pipeline.reference_size`, which is H3's reference encoding and a different thing.
    """
    scale = math.sqrt(area / (frame.width * frame.height))
    align = 32
    return (
        max(align, round(frame.width * scale / align) * align),
        max(align, round(frame.height * scale / align) * align),
    )


def plate(frame: Frame, instruction: str, settings: EditSettings | None = None) -> Frame:
    """A reference photo with ONE subject on ONE flat backdrop, back at the photo's own size.

    A reference picture lends H3 everything in it - the face, and also the sofa and the hose in someone's
    hand, which come back as a cut to that room or as a second hose. `settings.megapixels` does not apply:
    the size is the reference size, so the seed is the only knob a plate turns.
    """
    return edit(frame, instruction, settings, size=vae_reference_size(frame)).resized(frame.width, frame.height)
