"""Each shot's caption, compiled from the folder and written beside it as `<n>.prompt.md`."""

from __future__ import annotations

from dataclasses import dataclass

from difflab.project import files, layout
from difflab.project.formats import Problem
from difflab.project.lint import Linted
from difflab.project.load import Loaded
from difflab.screenplay import compiler, looks

KEYFRAME_SAID = {
    "opening": "the shot's first frame",
    "handoff": "the shot before's last frame",
    "closing": "the next shot's keyframe, which this one ends on",
    "scene": "the chapter's opening still",
}


@dataclass(frozen=True)
class Caption:
    path: str  # the shot
    prompt: str
    pictures: list[str]  # the crops handed over, relative to output/, in label order
    labels: list[tuple[str, str]]  # (<Picture N>, what it is)
    written: bool  # by hand, in ## Prompt


def captions(loaded: Loaded, linted: Linted) -> dict[str, Caption]:
    """Every shot of every chapter that compiles, by its path; the prompt files rewritten where they moved."""
    project = loaded.project
    out: dict[str, Caption] = {}
    resolved = looks.resolve_rows(loaded.rows)
    handed = compiler.pictures_from(loaded.rows, resolved)
    for chapter in project.chapters:
        take = linted.takes.get(chapter.stem)
        if take is None:
            continue
        for index, shot in enumerate(chapter.shots):
            try:
                compiled = compiler.compile_shot(take, index)
            except (KeyError, StopIteration, ValueError, compiler.CastError):
                continue
            labels = [
                (
                    compiled.presentation.picture(key),
                    KEYFRAME_SAID.get(key) or _shown(project.slug, handed.get(key, key)),
                )
                for key in compiled.presentation.pictures
            ]
            caption = Caption(
                shot.path,
                shot.file.prompt or compiled.prompt,
                [handed[name] for name in compiled.references if name in handed],
                labels,
                bool(shot.file.prompt),
            )
            out[shot.path] = caption
            files.write_made(project.slug, f"{shot.base}.prompt.md", text(caption, linted.of(shot.path)))
    return out


def _shown(slug: str, path: str) -> str:
    prefix = f"projects/{slug}/"
    return path.removeprefix(prefix)


def text(caption: Caption, problems: list[Problem]) -> str:
    said = "written by hand in ## Prompt" if caption.written else "compiled from the shot"
    lines = [f"# Prompt, {said}", "", "```text", caption.prompt, "```", "", "## Pictures"]
    lines += [f"- {label}: {what}" for label, what in caption.labels] or ["- none"]
    lines += ["", "## Checks"]
    lines += [f"- {p.severity} · {p.code}: {p.message}" for p in problems] or ["- clean"]
    return "\n".join(lines) + "\n"


def prompt_path(shot_path: str) -> str:
    return shot_path.removesuffix(".shot.md") + ".prompt.md"


def stem(shot_path: str) -> str:
    return layout.stem_of(shot_path)
