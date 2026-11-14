"""The routes of the Projects page: a project is a folder under output/projects/, read and written here."""

from __future__ import annotations

import re
import shutil
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from difflab.project import build, files, formats, layout, load, status
from difflab.project import draft as drafting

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
    states = {path: t["state"] for path, t in status.made(slug)["targets"].items()}
    nodes = [
        {"path": n.path, "type": n.type, "size": n.size, "mtime": n.mtime, "problems": counted.get(n.path, 0),
         "state": states.get(n.path, "")}
        for n in files.walk(slug)
    ]  # fmt: skip
    present = {n["path"] for n in nodes}
    missing = [{"path": p, "state": s} for p, s in states.items() if p not in present]
    return {"version": files.version(slug), "nodes": nodes, "missing": missing}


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
    return {**status.status(slug, path), "runs": drafting.runs(slug), "made": status.made(slug)}


def _refused(error: Exception) -> HTTPException:
    if isinstance(error, files.Changed):
        return HTTPException(409, str(error))
    if isinstance(error, LookupError | FileNotFoundError):
        return HTTPException(404, str(error))
    return HTTPException(400, str(error))


@router.put("/{slug}/file")
def write_file(slug: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
    """`text` as the Source view has it, `base` the sha it was read at: refused with 409 when the file moved since."""
    _guarded(slug)
    try:
        sha = files.write_text(slug, path, str(body.get("text") or ""), files.step_id("person"), "person",
                               body.get("base"))  # fmt: skip
    except (files.Changed, layout.OutsideProject, ValueError) as error:
        raise _refused(error) from error
    _, linted, _ = status.checked(slug)
    left = status.made(slug)
    stale = [t for t in left["left"] if t["state"] == "stale"]
    return {"sha": sha, "problems": [p.data() for p in linted.of(path)], "stale": stale}


@router.post("/{slug}/upload")
async def upload(slug: str, path: str, request: Request) -> dict[str, Any]:
    """Files dropped on a folder, into it."""
    _guarded(slug)
    form = await request.form()
    step = files.step_id("person")
    placed = []
    for item in form.getlist("files"):
        name = getattr(item, "filename", "") or ""
        if not name or "/" in name or name.startswith("."):
            raise HTTPException(400, f"{name!r} is not a file name")
        data = await item.read()  # type: ignore[union-attr]
        target = f"{path.strip('/')}/{name}" if path.strip("/") else name
        try:
            files.write_bytes(slug, target, data, step, "person")
        except layout.OutsideProject as error:
            raise _refused(error) from error
        placed.append(target)
    return {"placed": placed}


@router.post("/{slug}/move")
def move(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    _guarded(slug)
    try:
        files.move(slug, str(body.get("from") or ""), str(body.get("to") or ""), files.step_id("person"), "person")
    except (OSError, layout.OutsideProject) as error:
        raise _refused(error) from error
    return {"moved": body.get("to")}


@router.delete("/{slug}/file")
def delete_file(slug: str, path: str) -> dict[str, Any]:
    _guarded(slug)
    try:
        files.delete(slug, path, files.step_id("person"), "person")
    except (OSError, layout.OutsideProject) as error:
        raise _refused(error) from error
    return {"deleted": path}


@router.post("/{slug}/make")
def make(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """The page's own make is the person's: a stop is the button press."""
    _guarded(slug)
    try:
        made = build.make(slug, [str(p) for p in body.get("paths") or [""]], body.get("what") or None,
                          bool(body.get("fresh")), "person", allowed=True)  # fmt: skip
    except (LookupError, ValueError) as error:
        raise _refused(error) from error
    return made.data()


@router.post("/{slug}/run")
def run(slug: str) -> dict[str, Any]:
    """The person's Run: clips, joins and the film for every chapter that is ready; one that is not says why."""
    _guarded(slug)
    from difflab.project.book import FolderBook

    FolderBook(slug).notes(run=True)
    project = load.read(slug)
    runs: list[str] = []
    refused: dict[str, str] = {}
    for chapter in project.chapters:
        try:
            runs += build.make(slug, [chapter.path], "film", asked_by="person", allowed=True).runs
        except (LookupError, ValueError) as error:
            refused[chapter.stem] = str(error)
    return {"runs": runs, "refused": refused}


@router.post("/{slug}/describe")
def describe(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """What each unplaced photo shows and who it likely is, into inbox/index.md."""
    _guarded(slug)
    try:
        return {"run": build.describe(slug, str(body.get("path") or "inbox"))}
    except (ValueError, layout.OutsideProject) as error:
        raise _refused(error) from error


@router.post("/{slug}/approve")
def approve(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    _guarded(slug)
    try:
        return {"approved": build.approve(slug, [str(p) for p in body.get("paths") or []], "person")}
    except LookupError as error:
        raise _refused(error) from error


@router.get("/{slug}/history")
def history(slug: str, path: str = "") -> list[dict[str, Any]]:
    _guarded(slug)
    return files.history(slug, path)


@router.get("/{slug}/version-of")
def version_of(slug: str, step: str, path: str) -> dict[str, Any]:
    _guarded(slug)
    return {"text": files.version_of(slug, step, path)}


@router.post("/{slug}/undo")
def undo(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """`step`, and with `path` only that file as it was before the step."""
    _guarded(slug)
    try:
        return {"restored": files.undo(slug, str(body.get("step") or ""), str(body.get("path") or ""))}
    except LookupError as error:
        raise _refused(error) from error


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
