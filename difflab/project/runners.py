"""The jobs only a project runs."""

from __future__ import annotations

import dataclasses
import io
from typing import Any

from difflab import config
from difflab.project import files, layout, ledger
from difflab.project import lint as lint_module


def run_describe_inbox(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """What each unplaced photo shows and who it likely is, from the guesses and face rulings before it."""
    slug = str(inputs["project"])
    paths = [str(p) for p in inputs["paths"]]
    kinds, abouts = list(inputs.get("kinds") or []), list(inputs.get("abouts") or [])
    likely: dict[int, list[str]] = {}
    for ruled, (index, member) in zip(inputs.get("ruled") or [], inputs.get("pairs") or [], strict=False):
        if isinstance(ruled, dict) and ruled.get("same"):
            likely.setdefault(int(index), []).append(str(member))
    lines = ["# Photographs not placed yet", ""]
    found = []
    for index, path in enumerate(paths):
        shown = layout.relative(slug, config.OUTPUT_DIR / path)
        kind = str(kinds[index] if index < len(kinds) else "") or "?"
        about = " ".join(str(abouts[index] if index < len(abouts) else "").split())
        who = likely.get(index, [])
        ledger.put(slug, shown, guess={"kind": kind, "about": about, "likely": who})
        lines.append(f"- {shown} ({kind}): {about or 'not described'}" + (f" Likely {', '.join(who)}." if who else ""))
        found.append({"path": shown, "kind": kind, "about": about, "likely": who})
    files.write_made(slug, "inbox/index.md", "\n".join(lines) + "\n")
    return {"described": found}


def run_cut_reference(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """One member found in one photo and cut to a role's crop, saved as that member's reference picture."""
    from difflab.core import media
    from difflab.project import load
    from difflab.tools import cut_reference, direct

    slug, role = str(inputs["project"]), str(inputs["role"])
    project = load.read(slug)
    member = project.member(str(inputs["member"]))
    if member is None or member.style:
        raise LookupError(f"no member {inputs['member']!r}")
    photo = media.frame_from_image(config.OUTPUT_DIR / str(inputs["photo"]))
    asked = direct.Member(member.id, member.kind, member.file.noun, member.file.possessive, member.file.find)
    canvas = load.canvas(project)
    made = cut_reference.cut(photo, asked, role, int(canvas["width"]) * int(canvas["height"]))
    target = str(inputs.get("save_to") or "")
    if not target:
        taken = {p.path for p in member.pictures}
        number = 1
        while f"{member.folder}/{member.id}/{role}{'' if number == 1 else number}.png" in taken:
            number += 1
        target = f"{member.folder}/{member.id}/{role}{'' if number == 1 else number}.png"
    data = io.BytesIO()
    made.frame.pil().save(data, format="PNG")
    files.write_bytes(slug, target, data.getvalue(), str(inputs.get("step") or files.step_id("agent")), "agent")
    sha = files.sha(layout.resolve(slug, target))
    ledger.put(slug, target, tool="cut_reference", sha=sha, state="made", photo=str(inputs["photo"]), box=made.box,
               shows=[m for m in made.shows if m != "other"], role=role, member=member.id)  # fmt: skip
    crowded = "other" in made.shows
    said = f"cut {member.id}'s {role} into {target}"
    said += "; a bystander is in the crop: another photo would be cleaner" if crowded else ""
    return {"path": target, "shows": made.shows, "bystander": crowded, "said": said}


def run_check_project(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """The planner's meaning-level rulings, asked of the VLM: a chapter's plan, or a member against the story."""
    from difflab.project import status as status_module
    from difflab.project.book import FolderBook
    from difflab.screenplay import compiler
    from difflab.tools import ruling

    slug, path = str(inputs["project"]), str(inputs["path"]).strip("/")
    loaded, linted, _ = status_module.checked(slug)
    project = loaded.project
    chapter = next((c for c in project.chapters if path in (c.path, f"shots/{c.stem}")), None)
    found: list[dict[str, Any]] = []
    if chapter is not None:
        take = linted.takes.get(chapter.stem)
        if take is None:
            raise ValueError(f"{chapter.path}: the chapter does not compile; fix its lint first")
        problems = ruling.mouths(take) + ruling.leaving(take) + ruling.changed(take)
        for index, chunk in enumerate(take.chunks):
            prose = [b.prose or b.action for b in compiler.written(chunk)] + [chunk.summary]
            problems += [
                dataclasses.replace(p, message=f"clip {index + 1}: {p.message}")
                for p in ruling.voices(prose, chunk.sounds, chunk.mouths)
            ]
        paths = [s.path for s in chapter.shots]
        for problem in problems:
            placed = lint_module._placed(project, paths, problem)
            found.append(placed.data())
        stamp = {s.path: files.sha(project.file(s.path)) for s in chapter.shots}
        ledger.put(slug, chapter.path, checks=found, checked=stamp)
        return {"problems": found}
    book = FolderBook(slug)
    story = "\n\n".join(c.file.story for c in project.chapters)
    members = [m for m in project.cast if path in ("", m.folder, f"{m.folder}/{m.id}", m.path)]
    if not members:
        raise LookupError(f"nothing to check at {path!r}: a chapter, a member, or a member folder")
    cards = {m.slug: m for m in loaded.rows.cast}
    for member in members:
        if not any(not p.drawn for p in member.pictures):
            continue
        texts = ruling.novel(story, compiler.card_of(cards[member.id]), ", ".join(member.file.aliases))
        notes = (project.records.get(f"{member.folder}/{member.id}/conflicts.md") or {}).get("findings", {})
        book.conflicts(member, {"notes": list(notes.get("notes", [])), "texts": texts})
        found += [{"path": f"{member.folder}/{member.id}/conflicts.md", "member": member.id, **t} for t in texts]
    return {"conflicts": found}


PROJECT_RUNNERS = {
    "describe_inbox": run_describe_inbox,
    "cut_reference": run_cut_reference,
    "check_project": run_check_project,
}
