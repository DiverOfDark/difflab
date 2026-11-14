"""The routes of the Projects page: a project is a folder under output/projects/, read and written here."""

from __future__ import annotations

import re
import shutil
from typing import Any

from fastapi import APIRouter, HTTPException

from difflab.project import draft as drafting
from difflab.project import files, formats, layout, load, status

router = APIRouter(prefix="/api/projects")


def _guarded(slug: str) -> None:
    try:
        if not (layout.root(slug) / layout.PROJECT).is_file():
            raise HTTPException(404, f"no project {slug!r}")
    except layout.OutsideProject as error:
        raise HTTPException(400, str(error)) from error


@router.get("")
def listing() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not layout.ROOT.is_dir():
        return out
    for folder in sorted(layout.ROOT.iterdir()):
        if not (folder / layout.PROJECT).is_file() or not layout.SLUG.fullmatch(folder.name):
            continue
        try:
            project = load.read(folder.name)
        except (LookupError, OSError, ValueError) as error:
            out.append({"slug": folder.name, "title": folder.name, "error": str(error)})
            continue
        out.append({
            "slug": project.slug, "title": project.meta.title or project.slug, "engine": project.meta.engine,
            "chapters": len(project.chapters), "shots": len(project.shots()), "members": len(project.cast),
            "updated": max((n.mtime for n in files.walk(project.slug)), default=0.0),
        })  # fmt: skip
    return sorted(out, key=lambda p: -float(p.get("updated") or 0.0))


def slug_for(title: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48] or "project"
    base = base if base[0].isalpha() else f"p-{base}"
    slug, count = base, 2
    while (layout.ROOT / slug).exists():
        slug, count = f"{base}-{count}", count + 1
    return slug


@router.post("")
def create(body: dict[str, Any]) -> dict[str, Any]:
    title = " ".join(str(body.get("title") or "").split())
    if not title:
        raise HTTPException(400, "a project needs a title")
    slug = slug_for(title)
    base = layout.ROOT / slug
    base.mkdir(parents=True)
    files.atomic(base / layout.PROJECT, formats.ProjectFile(title=title).text().encode())
    files.atomic(base / layout.NOTES, b"")
    idea = str(body.get("idea") or "").strip()
    if idea:
        files.atomic(base / layout.IDEA, (idea + "\n").encode())
    return {"slug": slug, "title": title}


@router.delete("/{slug}")
def remove(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    _guarded(slug)
    project = load.read(slug)
    if str(body.get("title") or "") != (project.meta.title or slug):
        raise HTTPException(400, "type the project's title to delete it")
    shutil.rmtree(layout.root(slug))
    return {"deleted": slug}


@router.get("/{slug}/version")
def version(slug: str) -> dict[str, str]:
    _guarded(slug)
    return {"version": files.version(slug)}


@router.get("/{slug}/tree")
def tree(slug: str) -> dict[str, Any]:
    _guarded(slug)
    counted = status.counts(slug)
    nodes = [
        {"path": n.path, "type": n.type, "size": n.size, "mtime": n.mtime, "problems": counted.get(n.path, 0)}
        for n in files.walk(slug)
    ]
    return {"version": files.version(slug), "nodes": nodes}


@router.get("/{slug}/file")
def read_file(slug: str, path: str) -> dict[str, Any]:
    _guarded(slug)
    try:
        target = layout.resolve(slug, path)
    except layout.OutsideProject as error:
        raise HTTPException(400, str(error)) from error
    if not target.is_file():
        raise HTTPException(404, f"no file {path!r}")
    kind = layout.type_of(path)
    if kind in ("picture", "clip", "sound", "file"):
        raise HTTPException(400, f"{path} is media: it is served at /output/projects/{slug}/{path}")
    text = target.read_text()
    _, linted, _ = status.checked(slug)
    return {
        "path": path, "type": kind, "text": text, "sha": files.text_sha(text),
        "problems": [p.data() for p in linted.of(path)], "made": layout.made_text(path),
    }  # fmt: skip


@router.get("/{slug}/model")
def model(slug: str) -> dict[str, Any]:
    _guarded(slug)
    project = load.read(slug)
    return {
        "slug": slug,
        "title": project.meta.title,
        "members": [
            {
                "id": m.id, "folder": m.folder, "kind": m.kind, "noun": m.file.noun, "path": m.path,
                "pictures": [{"path": p.path, "role": p.role, "plate": p.plate} for p in m.pictures],
                "looks": [{"stem": s, "name": look.file.name, "path": look.path, "picture": look.picture}
                          for s, look in m.looks.items()],
            }
            for m in project.members
        ],
        "chapters": [
            {
                "stem": c.stem, "title": c.file.title, "path": c.path,
                "shots": [{"stem": s.stem, "path": s.path, "seconds": s.file.seconds, "cast": s.file.cast,
                           "opening": s.file.opening, "cut": s.file.cut, "scene": s.file.scene,
                           "looks": s.file.looks} for s in c.shots],
            }
            for c in project.chapters
        ],
    }  # fmt: skip


@router.get("/{slug}/status")
def read_status(slug: str, path: str = "") -> dict[str, Any]:
    _guarded(slug)
    return {**status.status(slug, path), "runs": drafting.runs(slug)}


@router.post("/{slug}/draft")
def draft(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """`what` of idea, bible or shots; `chapter` a plot stem, or every chapter."""
    _guarded(slug)
    try:
        runs = drafting.draft(
            slug, str(body.get("what") or ""), body.get("chapter") or None, str(body.get("feedback") or ""),
            bool(body.get("fresh")),
        )  # fmt: skip
    except (LookupError, ValueError) as error:
        raise HTTPException(400, str(error)) from error
    return {"runs": runs}
