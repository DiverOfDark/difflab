"""What the page shows of a project as a whole: the start view, the readiness view, the timeline, and a note on a
moment of a clip."""

from __future__ import annotations

import io
import re
from typing import Any

import av

from difflab import config, store
from difflab.core.settings import IngestSettings
from difflab.project import build, files, formats, layout, ledger, load
from difflab.screenplay import ingest, looks
from difflab.screenplay import production as productions

LABELS = {"character": "characters", "location": "locations", "prop": "props", "style": "style"}


# --- the start view --------------------------------------------------------------------------------
def start(slug: str) -> dict[str, Any]:
    project = load.read(slug)
    records = project.records
    photos = []
    for node in files.walk(slug):
        if node.folder or not node.path.startswith("inbox/") or node.path.count("/") != 1:
            continue
        if layout.type_of(node.path) not in ("picture", "clip"):
            continue
        record = records.get(node.path) or {}
        photos.append({"path": node.path, "type": layout.type_of(node.path), **(record.get("label") or {}),
                       "guess": record.get("guess") or {}})  # fmt: skip
    placed = [{"path": p, "kind": LABELS_OF[m.folder], "name": m.id} for m in project.members for p in m.photos]
    idea = (layout.root(slug) / layout.IDEA).read_text() if (layout.root(slug) / layout.IDEA).is_file() else ""
    return {
        "format": {
            "title": project.meta.title, "engine": project.meta.engine, "aspect": project.meta.aspect_said,
            "target_seconds": project.meta.target_seconds, "shot_seconds": list(project.meta.shot_seconds),
        },
        "photos": photos,
        "placed": placed,
        "idea": idea,
        "rounds": rounds(slug),
        "estimate": estimate(slug, idea),
        "prepared": bool(project.chapters),
    }  # fmt: skip


LABELS_OF = {folder: kind for kind, folder in LABELS.items()}


def rounds(slug: str) -> list[dict[str, Any]]:
    """Each version of idea.md, newest first, with the feedback a round was asked with and what it changed."""
    said = (ledger.read(slug).get(layout.IDEA) or {}).get("rounds") or {}
    out = []
    for step in files.history(slug, layout.IDEA):
        meta = said.get(step["step"]) or {}
        out.append({"step": step["step"], "by": step["by"], "at": step["at"], **meta})
    return out


def estimate(slug: str, idea: str) -> dict[str, Any]:
    project = load.read(slug)
    chosen = load.settings(project, "ingest")
    assert isinstance(chosen, IngestSettings)
    parts = ingest.chapters_of(idea, chosen.heading_level) if idea.strip() else []
    longest = load.longest(project)
    shots = max(1, round(project.meta.target_seconds / ((project.meta.shot_seconds[0] + longest) / 2)))
    with store.connect() as connection:
        from difflab.screenplay import timings

        measured = timings.measured(connection)
    per_shot = float(measured.get("render_shot", {}).get("per_second") or 46.7)
    planning = len(parts) * float(measured.get("plan_shots", {}).get("seconds") or 114) + shots * 60
    return {
        "chapters": len(parts), "words": len(idea.split()), "shots": shots, "seconds": project.meta.target_seconds,
        "prepare_minutes": round(planning / 60), "run_minutes": round(per_shot * project.meta.target_seconds / 60),
    }  # fmt: skip


def label(slug: str, path: str, kind: str, name: str) -> dict[str, Any]:
    """What a photo in inbox/ shows, as the person says it, until Prepare files it."""
    if kind not in (*LABELS, ""):
        raise ValueError(f"kind is one of {', '.join(LABELS)}, not {kind!r}")
    member = re.sub(r"[^a-z_]+", "_", name.strip().lower()).strip("_")[:24]
    if name and not layout.member_id_ok(member):
        raise ValueError(f"{name!r} cannot name a member: letters and _")
    if not layout.resolve(slug, path).is_file():
        raise LookupError(f"no {path}")
    return ledger.put(slug, path, label={"kind": kind, "name": member})


def frames(slug: str, path: str) -> list[str]:
    """A dropped video's sharp frames, put in inbox/ beside it."""
    project = load.read(slug)
    chosen = load.settings(project, "ingest")
    assert isinstance(chosen, IngestSettings)
    found = ingest.frames_of(layout.output_relative(slug, path), chosen.frames, chosen.min_sharpness)
    stem = layout.stem_of(path)
    made = []
    for frame in found["frames"]:
        if not frame["kept"]:
            continue
        target = f"inbox/{stem}-{float(frame['at']):05.1f}s.png"
        files.write_bytes(slug, target, (config.OUTPUT_DIR / frame["path"]).read_bytes(), files.step_id("person"),
                          "person")  # fmt: skip
        made.append(target)
    return made


def prepare(slug: str) -> dict[str, Any]:
    """Each labelled photo filed into its member's photos/, idea.md split into plots, and the agent asked to prepare."""
    project = load.read(slug)
    if project.chapters:
        raise ValueError("the project is prepared already: its story is in plot/")
    idea_path = layout.root(slug) / layout.IDEA
    idea = idea_path.read_text() if idea_path.is_file() else ""
    if not idea.strip():
        raise ValueError("write the idea first")
    photos = [p for p in start(slug)["photos"] if p["type"] == "picture"]
    labelled = [p for p in photos if p.get("kind") and p.get("name")]
    if not labelled and not project.cast:
        raise ValueError("a draft needs a photograph: label at least one with its kind and who it shows")
    step = files.step_id("person")
    for photo in labelled:
        folder = f"{LABELS[photo['kind']]}/{photo['name']}/photos"
        files.move(slug, photo["path"], f"{folder}/{photo['path'].rsplit('/', 1)[-1]}", step, "person")
    chosen = load.settings(project, "ingest")
    assert isinstance(chosen, IngestSettings)
    for number, part in enumerate(ingest.chapters_of(idea, chosen.heading_level), 1):
        name = re.sub(r"[^a-z0-9]+", "-", part.title.lower()).strip("-")[:32] or f"chapter-{number}"
        files.write_text(slug, f"plot/{number:02d}-{name}.plot.md",
                         formats.PlotFile(title=part.title, story=part.story).text(), step, "person")  # fmt: skip
    from difflab.api import chats

    listed = chats.listing(slug)
    chat = listed[0]["id"] if listed else chats.start(slug)["id"]
    chats.say(chat, "Prepare it.", [])
    return {"chat": chat, "plots": len(load.read(slug).chapters)}


# --- the readiness view -------------------------------------------------------------------------------
def ready(slug: str) -> dict[str, Any]:
    plan = build.planned(slug)
    project = plan.loaded.project
    records = project.records

    def scored(path: str) -> dict[str, Any]:
        record = records.get(path) or {}
        verdict = record.get("verdict") or {}
        target = plan.targets.get(path)
        state = target.state if target is not None else ("given" if project.file(path).is_file() else "missing")
        return {"path": path, "state": state, "score": verdict.get("score"), "gate": verdict.get("gate"),
                "issues": verdict.get("issues") or [], "by": record.get("by", "")}  # fmt: skip

    bible = []
    for member in project.members:
        pictures = [scored(p.path) for p in member.pictures]
        pictures += [scored(p.plate) for p in member.pictures if p.plate]
        pictures += [scored(look.picture or f"{member.folder}/{member.id}/looks/{s}.png") | {"look": look.file.name}
                     for s, look in member.looks.items()]  # fmt: skip
        drawn = f"{member.folder}/{member.id}/{layout.DRAWN.get(member.kind, 'body')}.png"
        if drawn in plan.targets and not any(p["path"] == drawn for p in pictures):
            pictures.append(scored(drawn))
        conflicts = (records.get(f"{member.folder}/{member.id}/conflicts.md") or {}).get("findings") or {}
        bible.append({"id": member.id, "folder": member.folder, "noun": member.file.noun, "pictures": pictures,
                      "conflicts": len(conflicts.get("texts", [])) + len(conflicts.get("notes", []))})  # fmt: skip
    chapters = []
    for chapter in project.chapters:
        frames = []
        for shot in chapter.shots:
            path = f"{shot.base}.keyframe.png"
            if shot.file.opening == "keyframe" or project.file(path).is_file():
                frames.append(scored(path) | {"shot": shot.path})
        frames.sort(key=lambda f: (f["state"] != "flagged", False))
        checked = records.get(chapter.path) or {}
        stamp = {s.path: files.sha(project.file(s.path)) for s in chapter.shots}
        current = checked.get("checked") == stamp
        chapters.append({"stem": chapter.stem, "title": chapter.file.title, "keyframes": frames,
                         "rulings": len(checked.get("checks") or []) if current else None})  # fmt: skip
    assert plan.linted is not None
    clips = [t for t in plan.targets.values() if t.kind == "clip" and t.state not in ("made", "approved", "given")]
    report = layout.root(slug) / layout.REPORT
    return {
        "bible": bible,
        "chapters": chapters,
        "lint": {
            "errors": len(plan.linted.errors()),
            "warnings": sum(p.severity == "warning" for p in plan.linted.problems),
        },
        "unsure": unsure(report.read_text() if report.is_file() else ""),
        "report": report.is_file(),
        "run": {
            "clips": len(clips),
            "seconds": round(sum(t.seconds for t in clips), 1),
            "minutes": round(build.estimate(clips) / 60),
        },
        "stops": project.meta.stops,
        "ran": bool(project.notes.get("run")),
    }


def unsure(report: str) -> list[dict[str, str]]:
    """The agent's "unsure of" items in REPORT.md: each a path and a sentence."""
    section = re.search(r"^#+\s*[^\n]*unsure[^\n]*\n(.*?)(?=^#+\s|\Z)", report, re.I | re.M | re.S)
    out = []
    for line in (section.group(1) if section else "").splitlines():
        item = line.strip().lstrip("-*").strip()
        if not item:
            continue
        found = re.search(r"`?([\w./-]+\.(?:md|png|mp4))`?", item)
        out.append({"path": found.group(1) if found else "", "said": item})
    return out


# --- the timeline -----------------------------------------------------------------------------------
def timeline(slug: str, chapter: str = "") -> dict[str, Any]:
    """The old Shots stage's timeline, in its shape, so its component draws a project unchanged; each shot also
    carries its path."""
    plan = build.planned(slug)
    loaded = plan.loaded
    project = loaded.project
    resolved = looks.resolve_rows(loaded.rows)

    def dot(path: str, present: bool) -> str:
        target = plan.targets.get(path)
        state = target.state if target is not None else ("given" if present else "")
        if state in ("made", "approved", "given"):
            return "done"
        if state in ("flagged", "failed"):
            return "review"
        return "stale" if state == "stale" else "pending"

    shots: list[dict[str, Any]] = []
    for index, entry in enumerate(project.chapters):
        if chapter and entry.stem != chapter:
            continue
        for shot, row in zip(entry.shots, loaded.rows.shots_of(loaded.chapter_ids[entry.stem]), strict=True):
            keyframe = loaded.rows.keyframes[row.id]
            clip = f"{shot.base}.clip.mp4"
            still = f"{shot.base}.keyframe.png"
            prompt = f"{shot.base}.prompt.md"
            shots.append({
                "id": row.id, "chapter": index, "position": row.position, "scene": row.scene, "seconds": row.seconds,
                "opening": productions.opening_of(keyframe),
                "pipe": [
                    dot(still, project.file(still).is_file()),
                    "done" if project.file(prompt).is_file() else "pending",
                    dot(clip, project.file(clip).is_file()),
                ],
                "waiting": len(resolved.waiting(row.id)),
                "clip": layout.output_relative(slug, clip) if project.file(clip).is_file() else None,
                "still": layout.output_relative(slug, still) if project.file(still).is_file() else None,
                "action": row.action[: productions.TIMELINE_ACTION], "path": shot.path, "chapter_stem": entry.stem,
            })  # fmt: skip
    ids = [row_id for row_id in (s["id"] for s in shots) if isinstance(row_id, int)]
    tracks = [track for member in loaded.rows.cast if (track := productions._track(resolved, member, ids))]
    return {"shots": shots, "tracks": tracks}


# --- a note on a moment ---------------------------------------------------------------------------
def note(slug: str, path: str, at: float, box: list[float] | None, text: str) -> dict[str, Any]:
    """The person's "off here": the frame at `at` attached, the shot, time and box said, into the project's chat."""
    from difflab.api import assets, chats

    clip = layout.resolve(slug, path)
    if not clip.is_file():
        raise LookupError(f"no {path}")
    frame = _frame_at(clip, at)
    out = io.BytesIO()
    frame.save(out, "PNG")
    stored = assets.store(out.getvalue(), f"{layout.stem_of(path)}-{at:.1f}s.png")["path"]
    shot = re.sub(r"\.(clip\.mp4|keyframe\.png)$", ".shot.md", path) if path.startswith("shots/") else path
    where = f"Off here: {shot} at {at:.1f} s"
    where += f", in the box {[round(v, 3) for v in box]} (0-1: left, top, right, bottom)" if box else ""
    listed = chats.listing(slug)
    chat = listed[0]["id"] if listed else chats.start(slug)["id"]
    return chats.say(chat, f"{where}. {text.strip()}", [stored], queue=True, open_path=shot)


def _frame_at(path: Any, at: float) -> Any:
    with av.open(str(path)) as container:
        chosen = None
        for frame in container.decode(video=0):
            chosen = frame
            if frame.time is not None and frame.time >= at:
                break
        if chosen is None:
            raise ValueError(f"{path} has no frames")
        return chosen.to_image().convert("RGB")


# --- settling a conflict between the story and a picture ------------------------------------------------
def settle(slug: str, member_id: str, says: str, keep: str) -> list[str]:
    """Keep the picture: every plot's sentences rewritten. Keep the story: the card's trait replaced. Leave it: the
    quote under the card's ## Settled. One history step; the finding is dropped from conflicts.md."""
    from difflab.project.book import FolderBook

    project = load.read(slug)
    member = project.member(member_id)
    if member is None or not member.path:
        raise LookupError(f"no member {member_id!r}")
    record = project.records.get(f"{member.folder}/{member.id}/conflicts.md") or {}
    findings = dict(record.get("findings") or {})
    texts = list(findings.get("texts") or [])
    found = next((t for t in texts if str(t.get("novel_says")) == says), None)
    if found is None:
        raise LookupError(f"no conflict of {member_id} says {says!r}")
    step = files.step_id("person")
    changed: list[str] = []
    if keep == "picture":
        for chapter in project.chapters:
            text = (layout.root(slug) / chapter.path).read_text()
            rewritten = text
            for sentence, rewrite in found.get("lines") or []:
                rewritten = rewritten.replace(str(sentence), str(rewrite))
            if rewritten != text:
                files.write_text(slug, chapter.path, rewritten, step, "person")
                changed.append(chapter.path)
    elif keep == "story":
        trait = dict(found.get("novel_trait") or {})
        replaces = str(trait.pop("replaces", "") or "")
        rows = member.file.traits
        at = next((i for i, row in enumerate(rows) if row.get("phrase") == replaces), None)
        new = {k: str(trait.get(k, "")) for k in formats.TRAIT_COLUMNS}
        if at is None:
            rows.append(new)
        else:
            rows[at] = new
        files.write_text(slug, member.path, member.file.text(member.folder_kind), step, "person")
        changed.append(member.path)
    elif keep == "leave":
        member.file.settled.append(says)
        files.write_text(slug, member.path, member.file.text(member.folder_kind), step, "person")
        changed.append(member.path)
    else:
        raise ValueError("keep is picture, story or leave")
    findings["texts"] = [t for t in texts if t is not found]
    FolderBook(slug).conflicts(load.read(slug).member(member_id) or member, findings)
    return changed
