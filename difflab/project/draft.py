"""The `draft` tool: the existing planner run over a project folder, writing its first drafts as files."""

from __future__ import annotations

from typing import Any

from difflab import store
from difflab.project import layout, load
from difflab.project.book import FolderBook
from difflab.screenplay import config as knobs
from difflab.screenplay import ideas, planner
from difflab.screenplay import production as productions

WHAT = ("idea", "bible", "shots")


def live(slug: str) -> list[store.Run]:
    """The project's runs not yet ended, any kind."""
    with store.connect() as connection:
        return [
            run for run in store.runs(connection)
            if run.scope.startswith(f"project:{slug}:") and run.state in (store.QUEUED, store.RUNNING, store.PAUSED)
        ]  # fmt: skip


def draft(
    slug: str, what: str, chapter: str | None = None, feedback: str = "", fresh: bool = False, asked_by: str = "person"
) -> list[str]:
    """The run ids queued. `idea` rewrites idea.md; `bible` drafts the cast, references and cards; `shots` one
    chapter's shots, or every chapter's, the bible with them."""
    if what not in WHAT:
        raise ValueError(f"draft what: {', '.join(WHAT)}, not {what!r}")
    book = FolderBook(slug)
    project = book.project()
    busy = [run for run in live(slug) if ":plan:" in run.scope or run.scope.endswith(":idea")]
    if busy:
        raise ValueError(f"a draft is running already, in run {busy[0].id}: wait for it, or cancel it")
    photos, _ = book.photos()
    if what == "idea":
        return [_idea(book, project, photos, feedback, asked_by)]
    if not photos:
        raise ValueError("a draft needs a photograph: chapter 1 opens on one. Put one in a member's photos/ folder, "
                         "or draw the opening place with make_picture and file it under the location")  # fmt: skip
    if not project.chapters:
        raise ValueError("a draft needs the story in plot/*.plot.md: one file a chapter")
    production = book.production()
    rows = book.rows()
    chapters = rows.chapters
    stories = [c.story for c in chapters]
    longest = load.longest(project)
    totals = [
        float(entry.file.seconds)
        if entry.file.seconds
        else productions.take_seconds({"target_seconds": project.meta.target_seconds}, longest, stories, i)
        for i, entry in enumerate(project.chapters)
    ]
    if min(totals) < knobs.DIRECTOR_CLIP_MIN:
        raise ValueError(f"a chapter is planned at {min(totals):g} s: give it at least {knobs.DIRECTOR_CLIP_MIN:g}")
    if chapter is not None and chapter not in [c.stem for c in project.chapters]:
        raise LookupError(f"no chapter {chapter!r}: the chapters are {', '.join(c.stem for c in project.chapters)}")
    chosen = [c for c, entry in zip(chapters, project.chapters, strict=True) if chapter in (None, entry.stem)]
    with store.connect() as connection, store.transaction(connection):
        if what == "bible":
            return [
                planner._plan_chapter(
                    connection, book, production, chapters, chapters[0], asked_by, totals[0], fresh, shots=False
                )
            ]
        return [
            planner._plan_chapter(connection, book, production, chapters, one, asked_by, totals[one.position], fresh)
            for one in chosen
        ]


def _idea(book: FolderBook, project: load.Project, photos: list[str], feedback: str, asked_by: str) -> str:
    target = book.root / layout.IDEA
    idea = target.read_text().strip() if target.is_file() else ""
    rounds = int(project.notes.get("idea_rounds", 0)) + 1
    book.notes(idea_rounds=rounds)
    return ideas.draft(
        idea, photos, project.meta.target_seconds, load.longest(project), feedback, idea if feedback else "", rounds,
        asked_by, project=book.slug,
    )  # fmt: skip


def runs(slug: str) -> list[dict[str, Any]]:
    """The project's live runs, as the activity bar says them."""
    out = []
    with store.connect() as connection:
        for run in live(slug):
            jobs = store.jobs_of(connection, run.id)
            out.append({
                "id": run.id, "title": run.title, "state": run.state,
                "done": sum(1 for j in jobs if j.settled), "total": len(jobs),
                "now": next((j.label for j in jobs if j.state == store.RUNNING), ""),
            })  # fmt: skip
    return out
