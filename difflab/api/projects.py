"""The routes of the Projects page: a project is a folder under output/projects/, read and written here."""

from __future__ import annotations

import re
import shutil
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from difflab import store
from difflab.project import build, bundle, files, formats, layout, load, status, views
from difflab.project import draft as drafting
from difflab.store import chats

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
            "live": len(drafting.live(project.slug)),
        })  # fmt: skip
    return sorted(out, key=lambda p: -float(p.get("updated") or 0.0))


def slug_for(title: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48] or "project"
    base = base if base[0].isalpha() else f"p-{base}"
    slug, count = base, 2
    while (layout.ROOT / slug).exists():
        slug, count = f"{base}-{count}", count + 1
    return slug


@router.post("/import")
async def import_project(request: Request) -> dict[str, Any]:
    """A zip an export made, as a new project under its title's name."""
    form = await request.form()
    item = form.get("file")
    if item is None or isinstance(item, str):
        raise HTTPException(400, "a zip, as the form's `file`")
    try:
        return {"slug": await run_in_threadpool(bundle.import_zip, item.file)}
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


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
    """Refused while a run or a reply of the project is live. Its chats go with it: the next project of the name
    would open on them."""
    _guarded(slug)
    try:
        title = load.read(slug).meta.title or slug
    except (LookupError, OSError, ValueError):
        title = slug
    if str(body.get("title") or "") != title:
        raise HTTPException(400, "type the project's title to delete it")
    live = len(drafting.live(slug))
    if live:
        raise HTTPException(409, f"{live} of its runs {'is' if live == 1 else 'are'} queued or running: cancel first")
    with store.connect() as connection, store.transaction(connection):
        mine = chats.chats(connection, slug)
        if any(m.state in chats.PENDING for one in mine for m in chats.messages(connection, one.id)):
            raise HTTPException(409, "its agent is still writing a reply: stop it first")
        for one in mine:
            chats.delete_chat(connection, one.id)
    shutil.rmtree(layout.root(slug))
    return {"deleted": slug}


@router.get("/{slug}/export")
def export(slug: str, media: str = "all", history: bool = False) -> StreamingResponse:
    """The folder as a zip: `media` all, pictures (no clips or film) or none (text and given photos); `history`
    carries every file's versions."""
    _guarded(slug)
    if media not in bundle.MEDIA:
        raise HTTPException(400, f"media is one of {', '.join(bundle.MEDIA)}")
    return StreamingResponse(
        bundle.export(slug, media, history), media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{slug}.zip"'},
    )  # fmt: skip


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
        "data": formats.data_of(kind, text, path),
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
        text = str(body.get("text") or "")
        if body.get("data") is not None:
            text = formats.text_of(layout.type_of(path), dict(body["data"]))
        sha = files.write_text(slug, path, text, files.step_id("person"), "person", body.get("base"))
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
    if not refused:
        try:
            runs += build.make(slug, ["film/film.mp4"], asked_by="person", allowed=True).runs
        except (LookupError, ValueError) as error:
            refused["film"] = str(error)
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


@router.post("/{slug}/settle")
def settle(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """`{member, says, keep}` with `keep` of picture, story or leave: `views.settle`."""
    _guarded(slug)
    try:
        return {"changed": views.settle(slug, str(body.get("member") or ""), str(body.get("says") or ""),
                                        str(body.get("keep") or ""))}  # fmt: skip
    except (LookupError, ValueError) as error:
        raise _refused(error) from error


@router.get("/{slug}/conflicts")
def conflicts(slug: str, member: str) -> dict[str, Any]:
    _guarded(slug)
    project = load.read(slug)
    found = project.member(member)
    if found is None:
        raise HTTPException(404, f"no member {member!r}")
    return dict((project.records.get(f"{found.folder}/{found.id}/conflicts.md") or {}).get("findings") or {})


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


@router.get("/{slug}/start")
def read_start(slug: str) -> dict[str, Any]:
    _guarded(slug)
    return views.start(slug)


@router.put("/{slug}/format")
def write_format(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """The start view's format block, into project.md: title, engine, aspect, target and shot lengths."""
    _guarded(slug)
    text = (layout.root(slug) / layout.PROJECT).read_text()
    meta, _ = formats.read_project(text)
    try:
        if "title" in body:
            meta.title = " ".join(str(body["title"]).split())
        if body.get("engine") in formats.ENGINES:
            meta.engine = str(body["engine"])
        if "aspect" in body:
            if formats.aspect_of(body["aspect"]) is None:
                raise ValueError(f"aspect is W:H or a number, not {body['aspect']!r}")
            meta.aspect_said, meta.aspect = str(body["aspect"]), float(formats.aspect_of(body["aspect"]) or 1.0)
        if "target_seconds" in body:
            meta.target_seconds = float(body["target_seconds"])
        if "shot_seconds" in body:
            low, high = (float(v) for v in body["shot_seconds"])
            if not 0 < low <= high:
                raise ValueError("shot_seconds is the shortest and the longest shot")
            meta.shot_seconds = (low, high)
        files.write_text(slug, layout.PROJECT, meta.text(), files.step_id("person"), "person")
    except (ValueError, TypeError) as error:
        raise _refused(error) from error
    return views.start(slug)


@router.post("/{slug}/label")
def label(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    _guarded(slug)
    try:
        views.label(slug, str(body.get("path") or ""), str(body.get("kind") or ""), str(body.get("name") or ""))
    except (LookupError, ValueError, layout.OutsideProject) as error:
        raise _refused(error) from error
    return views.start(slug)


@router.post("/{slug}/frames")
def frames(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """A video dropped into inbox/, as its sharp frames beside it."""
    _guarded(slug)
    try:
        return {"frames": views.frames(slug, str(body.get("path") or ""))}
    except (ValueError, layout.OutsideProject) as error:
        raise _refused(error) from error


@router.post("/{slug}/prepare")
def prepare(slug: str) -> dict[str, Any]:
    _guarded(slug)
    try:
        return views.prepare(slug)
    except (LookupError, ValueError, OSError) as error:
        raise _refused(error) from error


@router.get("/{slug}/ready")
def ready(slug: str) -> dict[str, Any]:
    _guarded(slug)
    return views.ready(slug)


@router.get("/{slug}/timeline")
def timeline(slug: str, chapter: str = "") -> dict[str, Any]:
    _guarded(slug)
    return views.timeline(slug, chapter)


@router.post("/{slug}/note")
def note(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """`{path, at, box, text}`: an Off here note on a clip, its frame attached, into the project's chat."""
    _guarded(slug)
    box = [float(v) for v in body["box"]] if body.get("box") else None
    try:
        return views.note(
            slug, str(body.get("path") or ""), float(body.get("at") or 0.0), box, str(body.get("text") or "")
        )
    except (LookupError, ValueError, layout.OutsideProject) as error:
        raise _refused(error) from error
