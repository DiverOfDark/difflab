from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from difflab import config
from difflab.screenplay.production import MEMBER_ID

ROOT = config.OUTPUT_DIR / "projects"
HIDDEN = ".difflab"
SLUG = re.compile(r"[a-z][a-z0-9_-]*")
STEM = re.compile(r"[a-z0-9][a-z0-9_-]*")

PROJECT, NOTES, REPORT, IDEA = "project.md", "NOTES.md", "REPORT.md", "idea.md"
# Folder, the kind its members are, and the type suffix of the one text file each member folder holds.
FOLDERS = {"characters": "character", "props": "prop", "locations": "location", "style": "style"}
CAST_ORDER = (
    "characters",
    "props",
    "locations",
)  # fixes <Subject N> numbering: adding a member renumbers no shot it is not in
KIND_OF = {"props": "object", "locations": "environment", "style": "style"}  # characters say person or animal
# A reference picture's role is the start of its stem; the role a drawn one takes, by kind.
ROLES = {"person": ("face", "body"), "animal": ("face", "view"), "object": ("object",), "environment": ("environment",)}
DRAWN = {"person": "body", "animal": "view", "object": "object", "environment": "environment", "style": "style"}
PICTURE = (".png", ".jpg", ".jpeg", ".webp")
CLIP = (".mp4", ".webm", ".mov")
SOUND = (".wav", ".mp3", ".flac", ".ogg")

TYPES = ("plot", "character", "location", "prop", "style", "look", "shot", "prompt", "review")
MADE_TEXT = ("prompt", "review")  # written by the engine, refused from tools and the page
MADE_NAMES = ("conflicts.md", "index.md")


class OutsideProject(ValueError):  # noqa: N818 - said as what the path is
    """A path that leaves the project folder, or reaches into what only the engine writes."""


def root(slug: str) -> Path:
    if not SLUG.fullmatch(slug):
        raise OutsideProject(f"{slug!r} is not a project: a project is named in lower case, a-z, 0-9, - and _")
    return ROOT / slug


def resolve(slug: str, relative: str, hidden: bool = False) -> Path:
    """`relative` inside the project, refused when it leaves it or, unless `hidden`, reaches into `.difflab/`."""
    base = root(slug).resolve()
    clean = PurePosixPath(relative.strip().lstrip("/")) if relative.strip() else PurePosixPath(".")
    target = (base / clean).resolve()
    if not target.is_relative_to(base):
        raise OutsideProject(f"{relative!r} is outside the project")
    if not hidden and HIDDEN in target.relative_to(base).parts:
        raise OutsideProject(f"{relative!r} is the engine's own: read it through status and history")
    return target


def relative(slug: str, path: Path) -> str:
    return path.resolve().relative_to(root(slug).resolve()).as_posix()


def output_relative(slug: str, path: str) -> str:
    """A project file as the rest of difflab names files: relative to output/."""
    return f"projects/{slug}/{path}"


def type_of(path: str) -> str:
    """`shot` for `010.shot.md`; `project`, `notes`, `report` and `idea` for the named ones; "" for any other."""
    name = PurePosixPath(path).name
    named = {PROJECT: "project", NOTES: "notes", REPORT: "report", IDEA: "idea"}
    if name in named and "/" not in path.strip("/"):
        return named[name]
    parts = name.split(".")
    if len(parts) == 3 and parts[2] == "md" and parts[1] in TYPES:
        return parts[1]
    if name in MADE_NAMES:
        return "made"
    if name.lower().endswith(PICTURE):
        return "picture"
    if name.lower().endswith(CLIP):
        return "clip"
    if name.lower().endswith(SOUND):
        return "sound"
    if name.endswith((".md", ".txt", ".srt", ".vtt")):
        return "text"
    return "file"


def made_text(path: str) -> bool:
    return type_of(path) in (*MADE_TEXT, "made")


def stem_of(path: str) -> str:
    return PurePosixPath(path).name.split(".")[0]


def member_id_ok(slug: str) -> bool:
    return bool(MEMBER_ID.fullmatch(slug))
