"""An edit rendered by MiniMax H3 as a short clip, its last frame kept."""

from __future__ import annotations

from collections.abc import Sequence

from difflab.core.cache import cache as default_cache
from difflab.core.keys import key
from difflab.core.settings import EditSettings
from difflab.core.types import Frame
from difflab.models.minimax_h3 import prompts as video_prompts
from difflab.models.minimax_h3.settings import VideoPromptSettings, VideoSettings
from difflab.tools import render_chunk, write_prompt


def edit(
    frame: Frame,
    said: str,
    editor: EditSettings,
    video: VideoSettings,
    writer: VideoPromptSettings,
    size: tuple[int, int] | None = None,
    donors: Sequence[Frame] = (),
) -> Frame:
    """`said` done to `frame`, delivered at `size` (default: the clip's canvas). Pinned, the clip opens on `frame`
    and `donors` are its references; free, `frame` is <Picture 1> and `donors` follow it."""
    chosen = video.with_(duration=editor.seconds_h3, megapixels=editor.megapixels_h3, seed=editor.seed)
    free = editor.opening_h3 == "free"

    def produce() -> Frame:
        if free:
            pictures = [frame, *donors]
            caption = write_prompt.write_reference_caption(pictures, said, writer)
            clip = render_chunk.render(None, caption, chosen, references=pictures)
        else:
            caption = write_prompt.write_video_prompt(frame, said, writer, video_prompts.VLM_SYSTEM_PROMPT_EDIT)
            clip = render_chunk.render(frame, caption, chosen, references=list(donors))
        last = clip.last_frame()
        return last.resized(*size) if size else last

    made = key(
        "edit_h3", 1, frame=frame.pixels, said=said, video=chosen, writer=writer, free=free, size=size,
        donors=[donor.pixels for donor in donors],
    )  # fmt: skip
    return default_cache.frame(made, produce)
