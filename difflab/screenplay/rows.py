"""One film's rows as the pure halves of the compiler, the looks and the planner read them: fetched from
SQLite for a production, or built from a folder for a project."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from difflab import store
from difflab.core.settings import Continuity
from difflab.models.ltx25 import config as ltx_config


@dataclass(frozen=True)
class Rows:
    production: store.Production  # the manifest: engine, canvas, opening_arrangement, seconds, tail, budget, photos
    members: list[store.Member]  # style members included, in position order
    references: list[store.Reference]  # every member's, by id
    chapters: list[store.Chapter]
    shots: dict[int, list[store.Shot]]  # by chapter id, in position order
    keyframes: dict[int, store.Keyframe]  # by shot id
    castings: dict[int, list[store.Casting]]  # by shot id, in position order
    continuity: Continuity
    ltx_version: str

    @property
    def cast(self) -> list[store.Member]:
        return [m for m in self.members if m.kind != "style"]

    @property
    def styles(self) -> list[store.Member]:
        return [m for m in self.members if m.kind == "style"]

    @property
    def cast_references(self) -> list[store.Reference]:
        cast = {m.id for m in self.cast}
        return [r for r in self.references if r.member_id in cast]

    def refs_of(self, member_id: int) -> list[store.Reference]:
        return [r for r in self.references if r.member_id == member_id]

    def shots_of(self, chapter_id: int) -> list[store.Shot]:
        return self.shots.get(chapter_id, [])

    def chapter(self, chapter_id: int) -> store.Chapter:
        return next(c for c in self.chapters if c.id == chapter_id)

    def castings_in_order(self) -> list[store.Casting]:
        return [
            c for chapter in self.chapters for shot in self.shots_of(chapter.id) for c in self.castings.get(shot.id, [])
        ]


def member_card(member: store.Member) -> dict[str, Any]:
    """What a member's card and its drawn picture's key are made of, as a draw job carries it."""
    return {"id": member.slug, "kind": member.kind, "noun": member.noun, "possessive": member.possessive,
            "identity": member.identity, "appearance": member.appearance}  # fmt: skip


def rows_of(connection: Any, production: store.Production) -> Rows:
    from difflab.screenplay import settings  # here: it imports the tools, which import the compiler

    chapters = store.chapters_of(connection, production.id)
    shots = {chapter.id: store.shots_of(connection, chapter.id) for chapter in chapters}
    every = [shot for listed in shots.values() for shot in listed]
    castings: dict[int, list[store.Casting]] = {}
    for casting in store.castings_of_production(connection, production.id):
        castings.setdefault(casting.shot_id, []).append(casting)
    members = store.members_of(connection, production.id, style=True)
    continuity, _ = settings.effective("handoff", production.id)
    assert isinstance(continuity, Continuity)
    return Rows(
        production=production,
        members=members,
        references=sorted((r for m in members for r in store.refs_of(connection, m.id)), key=lambda r: r.id),
        chapters=chapters,
        shots=shots,
        keyframes={shot.id: store.keyframe_of(connection, shot.id) for shot in every},
        castings=castings,
        continuity=continuity,
        ltx_version=_ltx_version(production.id) if production.manifest.get("engine") == ltx_config.ENGINE else "",
    )


def _ltx_version(production_id: int) -> str:
    from difflab.models.ltx25.settings import LtxSettings
    from difflab.screenplay import settings

    chosen, _ = settings.effective("render_ltx", production_id)
    assert isinstance(chosen, LtxSettings)
    return chosen.version()
