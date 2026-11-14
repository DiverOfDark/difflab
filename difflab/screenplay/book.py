"""Where a plan's steps read the film from and write their answers to: a production's rows, or a project folder.

The steps themselves (`work/plan_runners.py`) and the tools they call are one code path for both; only these
reads and writes differ. A step keys itself by `scope`, which for a production is its id, as it always was."""

from __future__ import annotations

import dataclasses
from typing import Any, Protocol

from difflab import store
from difflab.core.settings import Settings
from difflab.models.minimax_h3.settings import VideoSettings
from difflab.screenplay import compiler, looks
from difflab.screenplay import production as production_module
from difflab.screenplay import settings as chosen
from difflab.screenplay.production import CUT_NOTE, LAND_NOTE, OPENING_NOTE
from difflab.screenplay.rows import Rows, rows_of
from difflab.tools import direct


class Book(Protocol):
    scope: Any  # the key part every step is cached under
    common: dict[str, Any]  # what every job of a plan run carries to name its film

    def production(self) -> store.Production: ...
    def rows(self) -> Rows: ...
    def chapter(self, given: Any) -> store.Chapter: ...
    def chapter_ref(self, chapter: store.Chapter) -> Any: ...
    def run_owner(self, chapter: store.Chapter) -> tuple[int | None, str]: ...
    def shot_key(self, chapter: store.Chapter, position: int) -> Any: ...
    def settings(self, tool: str) -> Settings: ...
    def for_job(self, tool: str) -> dict[str, Any]: ...
    def by_hand(self) -> tuple[list[store.Member], dict[str, Any]]: ...
    def style_words(self, path: str, look: str) -> None: ...
    def put_cast(
        self, members: dict[str, direct.Member], kept: set[str], last: bool, aliases: dict[str, str],
        unmatched: list[dict[str, Any]],
    ) -> None: ...  # fmt: skip
    def put_references(self, photos: list[str], cut: dict[str, Any], made: str) -> None: ...
    def plate_cut(self) -> None: ...
    def put_cards(
        self, identities: dict[str, dict[str, Any]], conflicts: dict[str, Any], texts: dict[str, Any], pinned: set[str]
    ) -> None: ...
    def put_opening(self, arrangement: str) -> None: ...
    def put_plan(
        self, chapter: store.Chapter, planned: compiler.Take, chunks: list[dict[str, Any]],
        changed: list[dict[str, Any]], video: VideoSettings, opening: str, idea: str,
    ) -> None: ...  # fmt: skip
    def replan(self, chapter: store.Chapter, outputs: dict[str, Any], opening: str, idea: str) -> None: ...
    def put_voices(self, voices: dict[str, str]) -> None: ...
    def put_prose(self, chapter: store.Chapter, position: int, plan: dict[str, Any]) -> None: ...
    def put_compiled(
        self, chapter: store.Chapter, position: int, compiled: compiler.Compiled, handed: list[str],
        problems: list[dict[str, Any]], made: str,
    ) -> None: ...  # fmt: skip
    def after_plan(self, chapter: store.Chapter) -> None: ...


def of(inputs: dict[str, Any]) -> Book:
    if inputs.get("project"):
        from difflab.project.book import FolderBook  # here: the project package reads the screenplay's

        book: Book = FolderBook(str(inputs["project"]))
        return book
    return RowsBook(int(inputs["production"]))


class RowsBook:
    """A production's rows, as the Production page keeps them."""

    def __init__(self, production_id: int) -> None:
        self.id = production_id
        self.scope = production_id
        self.common = {"production": production_id}

    def production(self) -> store.Production:
        with store.connect() as connection:
            found = store.production(connection, self.id)
        if found is None:
            raise LookupError(f"no production {self.id}")
        return found

    def rows(self) -> Rows:
        with store.connect() as connection:
            return rows_of(connection, self.production())

    def chapter(self, given: Any) -> store.Chapter:
        with store.connect() as connection:
            found = store.chapter(connection, int(given))
        if found is None:
            raise LookupError(f"no chapter {given}")
        return found

    def chapter_ref(self, chapter: store.Chapter) -> Any:
        return chapter.id

    def run_owner(self, chapter: store.Chapter) -> tuple[int | None, str]:
        """The run's production and scope."""
        return self.id, f"plan:{chapter.id}"

    def shot_key(self, chapter: store.Chapter, position: int) -> Any:
        with store.connect() as connection:
            return store.shots_of(connection, chapter.id)[position].id

    def settings(self, tool: str) -> Settings:
        return chosen.effective(tool, self.id)[0]

    def for_job(self, tool: str) -> dict[str, Any]:
        return chosen.for_job(tool, self.id)

    def by_hand(self) -> tuple[list[store.Member], dict[str, Any]]:
        """The members edited by hand, and the production's manifest: what was dropped or detached by hand."""
        with store.connect() as connection:
            production = store.production(connection, self.id)
            assert production is not None
            return [m for m in store.members_of(connection, self.id) if m.pinned], production.manifest

    def manifest(self, **fields: Any) -> None:
        with store.connect() as connection, store.transaction(connection):
            production = store.production(connection, self.id)
            assert production is not None
            store.update_production(connection, self.id, manifest={**production.manifest, **fields})

    def style_words(self, path: str, look: str) -> None:
        """A style member given no words at ingest takes its picture's look as the VLM saw it."""
        with store.connect() as connection, store.transaction(connection):
            for member in store.members_of(connection, self.id, style=True):
                pictured = any(r.photo == path for r in store.refs_of(connection, member.id))
                if member.kind == "style" and pictured and not member.appearance and look:
                    store.update_member(connection, member.id, appearance=look)

    def put_cast(
        self, members: dict[str, direct.Member], kept: set[str], last: bool, aliases: dict[str, str],
        unmatched: list[dict[str, Any]],
    ) -> None:  # fmt: skip
        with store.connect() as connection, store.transaction(connection):
            for position, member in enumerate(members.values()):
                if member.id not in kept:
                    store.put_member(
                        connection, self.id, member.id, member.kind, member.noun, member.possessive, member.find,
                        position,
                    )  # fmt: skip
            if last:
                store.drop_members_except(connection, self.id, list(members))
            for row in store.members_of(connection, self.id):
                if aliases.get(row.slug) and not row.aliases:
                    store.update_member(connection, row.id, aliases=aliases[row.slug])
        self.manifest(unmatched=unmatched)

    def put_references(self, photos: list[str], cut: dict[str, Any], made: str) -> None:
        """The cut's references and canvas, written again when the cut is reused by key: an aspect changed
        and changed back would otherwise leave the other aspect's crops and canvas in place."""
        canvas = dict(cut["canvas"])
        with store.connect() as connection, store.transaction(connection):
            production = store.production(connection, self.id)
            cut_refs = [
                r for r in store.refs_of_production(connection, self.id) if r.provided is None and not r.generated
            ]
            current = production is not None and production.manifest.get("canvas") == canvas
            if current and cut_refs and all(r.wanted_key == made for r in cut_refs):
                return
            rows = {member.slug: member.id for member in store.members_of(connection, self.id)}
            store.clear_refs(connection, self.id)
            for crop in cut["crops"]:
                if crop["member"] not in rows:
                    continue
                size = [int(v) for v in crop["size"]]
                store.add_ref(
                    connection, rows[crop["member"]], str(crop["role"]), photos[int(crop["photo"])],
                    [int(v) for v in crop["box"]], size, (size[0] // 32) * (size[1] // 32),
                    [str(m) for m in crop["shows"]], float(crop["quality"]), artifact=str(crop["path"]), key=made,
                )  # fmt: skip
        self.manifest(
            opening={"photo": photos[0], "box": list(cut["cut"]), "size": [canvas["width"], canvas["height"]]},
            canvas=canvas,
            seconds=float(cut["seconds"]),
            gaps=list(cut.get("gaps", [])),
        )

    def plate_cut(self) -> None:
        production_module.plate_cut(self.id)

    def put_cards(
        self, identities: dict[str, dict[str, Any]], conflicts: dict[str, Any], texts: dict[str, Any], pinned: set[str]
    ) -> None:
        with store.connect() as connection, store.transaction(connection):
            for member in store.members_of(connection, self.id):
                if member.slug in identities and member.slug not in pinned:
                    store.set_identity(connection, member.id, identities[member.slug])
                    store.set_conflicts(
                        connection, member.id, conflicts.get(member.slug, []), texts.get(member.slug, [])
                    )

    def put_opening(self, arrangement: str) -> None:
        self.manifest(opening_arrangement=arrangement)

    def put_plan(
        self, chapter: store.Chapter, planned: compiler.Take, chunks: list[dict[str, Any]],
        changed: list[dict[str, Any]], video: VideoSettings, opening: str, idea: str,
    ) -> None:  # fmt: skip
        from difflab.core import ui

        with store.connect() as connection, store.transaction(connection):
            now = store.production(connection, self.id)
            assert now is not None
            # Each chapter's own: one chapter planned after another would otherwise compile with its sound.
            own = {"ambience": planned.ambience, "story": [list(event) for event in planned.story]}
            plans = {**now.manifest.get("chapter_plans", {}), str(chapter.id): own}
            fields = {"chapter_plans": plans, "seconds": planned.seconds, "tail": planned.tail,
                      "budget": planned.budget}  # fmt: skip
            store.update_production(connection, self.id, manifest={**now.manifest, **fields})
        with store.connect() as connection, store.transaction(connection):
            store.set_cast_order(connection, self.id, list(planned.members))
            existing = store.shots_of(connection, chapter.id)
            for position, (chunk, plan) in enumerate(zip(planned.chunks, chunks, strict=True)):
                camera = f"{chunk.camera_move} → {chunk.camera_toward}"
                dialogue = " / ".join(f"{line.who}: {line.line}" for line in chunk.dialogue)
                if position < len(existing) and existing[position].pinned:
                    shot = existing[position]  # edited by hand: its plan stays as written
                elif position < len(existing):
                    shot = existing[position]
                    if bare(shot.plan) == bare(plan):
                        plan = shot.plan  # the same beats: the prose written for them stays
                    store.update_shot(
                        connection, shot.id, plan=plan, action=chunk.purpose, camera=camera, dialogue=dialogue,
                        seconds=chunk.seconds, scene=chunk.scene,
                    )  # fmt: skip
                else:
                    shot = store.add_shot(connection, chapter.id, chunk.seconds, action=chunk.purpose, camera=camera)
                    store.update_shot(connection, shot.id, plan=plan, dialogue=dialogue, scene=chunk.scene)
                    store.set_clip_seed(connection, shot.id, video.seed + shot.position)
                first = store.keyframe_of(connection, shot.id)
                by_hand = first.source != store.CHAINED and first.note not in (OPENING_NOTE, CUT_NOTE, LAND_NOTE)
                if not by_hand:
                    if position == 0 or chunk.cut == "back":
                        store.provide_keyframe(connection, shot.id, opening, note=OPENING_NOTE)
                    elif chunk.cut == "new":
                        store.compose_keyframe(connection, shot.id, note=CUT_NOTE)
                    # A clip pinned at both ends keeps its detail (Laplacian 1056 -> 1096 on one shot); one free
                    # at its end slides to H3's own level within seconds (the next: 1124 -> 443 in 6 s).
                    elif chunk.keyframe:
                        if first.note != LAND_NOTE:
                            store.compose_keyframe(connection, shot.id, note=LAND_NOTE)
                    elif first.source != store.CHAINED:
                        store.chain_keyframe(connection, shot.id)
                    # A cut's keyframe is where the clip starts, not where the clip before it ends.
                    store.land_keyframe(connection, shot.id, not chunk.cut)
            for extra in existing[len(chunks) :]:
                if extra.pinned:
                    ui.note(f"shot {extra.position + 1} is pinned, so it stays after the plan's {len(chunks)} shots")
                else:
                    store.delete_shot(connection, extra.id)

    def replan(self, chapter: store.Chapter, outputs: dict[str, Any], opening: str, idea: str) -> None:
        """Each unpinned shot's castings from its plan's cast and the planner's lasting changes, a plan reused
        by key included."""
        if "looks" not in outputs:  # a plan reused from before its looks were an output of their own
            return
        chunks, outputs_looks = outputs["chunks"], outputs["looks"]
        story = [(str(event), int(clip)) for event, clip in outputs.get("story", [])]
        with store.connect() as connection, store.transaction(connection):
            members = {m.slug: m.id for m in store.members_of(connection, self.id)}
            production = store.production(connection, self.id)
            assert production is not None
            before = looks.resolve(connection, production)
            shots = store.shots_of(connection, chapter.id)
            said: dict[str, tuple[str, str, str]] = {}
            made: dict[tuple[str, str], int] = {}  # (member, a look's name) -> its casting, for a later clip
            for shot, plan, changed in zip(shots, chunks, outputs_looks, strict=False):
                if shot.pinned:
                    continue
                existing = {c.member_id: c for c in store.castings_of(connection, shot.id)}
                cast = [str(m) for m in plan.get("cast", []) if str(m) in members]
                for position, slug in enumerate(cast):
                    amend = " ".join(str((changed.get(slug) or {}).get("amend") or "").split())
                    label = " ".join(str((changed.get(slug) or {}).get("label") or "").split())
                    form = " ".join(str((changed.get(slug) or {}).get("form") or "").split())
                    form_kind = str((changed.get(slug) or {}).get("form_kind") or "").strip() if form else ""
                    start = str((changed.get(slug) or {}).get("parent") or "")
                    if start.startswith("@"):
                        parent = str(made[slug, start[1:]]) if (slug, start[1:]) in made else None
                    else:
                        parent = start or None
                    # Said again word for word in a later clip, a change is that clip carrying it, not a new look.
                    if amend and (amend, form, form_kind) == said.get(slug):
                        amend, form, form_kind = "", "", ""
                    said[slug] = (amend, form, form_kind) if amend else said.get(slug, ("", "", ""))
                    where = paragraph(idea, story, shot.position + 1)
                    origin = f"from text · ch {chapter.position + 1}" + (f" ¶{where}" if where else "") if amend else ""
                    found = existing.pop(members[slug], None)
                    if found is None:
                        found = store.add_casting(
                            connection, shot.id, members[slug], parent=parent, amend=amend, origin=origin
                        )
                        store.update_casting(connection, found.id, form=form, form_kind=form_kind)
                    elif (found.amend, found.parent, found.form, found.form_kind) != (amend, parent, form, form_kind):
                        state = store.STALE if found.artifact else store.MISSING
                        store.set_made(connection, "casting", found.id, state)
                        store.update_casting(
                            connection, found.id, parent=parent, amend=amend, form=form, form_kind=form_kind
                        )
                    store.update_casting(
                        connection, found.id, position=position, origin=origin, label=label if amend else ""
                    )
                    if amend and label:
                        made[slug, label] = found.id
                for gone in existing.values():
                    production_module.restale_looks(connection, gone.id)
                    store.delete_casting(connection, gone.id)
            production_module.restage(connection, production, before, set(), skip=chapter.id)

    def put_voices(self, voices: dict[str, str]) -> None:
        """The planner's voice for each speaker the bible has none for: a voice once set is the member's."""
        with store.connect() as connection, store.transaction(connection):
            for member in store.members_of(connection, self.id):
                if not member.voice and voices.get(member.slug):
                    store.update_member(connection, member.id, voice=str(voices[member.slug]))

    def put_prose(self, chapter: store.Chapter, position: int, plan: dict[str, Any]) -> None:
        with store.connect() as connection, store.transaction(connection):
            store.update_shot(connection, store.shots_of(connection, chapter.id)[position].id, plan=plan)

    def put_compiled(
        self, chapter: store.Chapter, position: int, compiled: compiler.Compiled, handed: list[str],
        problems: list[dict[str, Any]], made: str,
    ) -> None:  # fmt: skip
        with store.connect() as connection, store.transaction(connection):
            shot = store.shots_of(connection, chapter.id)[position]
            prompt = store.prompt_of(connection, shot.id)
            if not prompt.pinned:
                store.set_compiled(connection, shot.id, compiled.prompt, handed, problems, made)

    def after_plan(self, chapter: store.Chapter) -> None:
        """The chapter's looks with no picture, and each undrawn look one starts from, drawn in a run of their own."""
        from difflab.core import ui

        with store.connect() as connection:
            production = store.production(connection, self.id)
            assert production is not None
            resolved = looks.resolve(connection, production)
        wanted = production_module.undrawn_looks_of(self.id, chapter.position)
        for casting_id in list(wanted):
            source = resolved.looks[casting_id].source
            while source is not None and (parent := resolved.looks[source].casting) is not None and not parent.artifact:
                wanted += [] if source in wanted else [source]
                source = resolved.looks[source].source
        if not wanted:
            return
        try:
            run_id = looks.draw(self.id, wanted, asked_by="planner")
        except (LookupError, ValueError) as error:
            ui.note(f"the chapter's looks are not drawn: {error}")
            return
        ui.note(f"drawing the chapter's {len(wanted)} looks in run {run_id}")


def bare(plan: dict[str, Any]) -> dict[str, Any]:
    """A plan without the writer's words: what decides whether the words still fit."""
    beats = [{k: v for k, v in beat.items() if k != "prose"} for beat in plan.get("beats", [])]
    return {**{k: v for k, v in plan.items() if k not in ("summary", "sounds", "beats")}, "beats": beats}


def paragraph(idea: str, story: list[tuple[str, int]], clip: int) -> int | None:
    """The idea's paragraph a clip's first event comes from: its number when the idea numbers its lines."""
    import re

    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", idea) if p.strip()]
    lines = [line.strip() for line in idea.splitlines()]
    numbered = {int(m[1]): m[2] for line in lines if (m := re.match(r"(\d+)[.)]\s+(.*)", line))}
    for event, at in story:
        wanted = event.lower().strip(" .")
        if at != clip or not wanted:
            continue
        for number, text in numbered.items():
            if wanted in text.lower():
                return number
        for number, text in enumerate(paragraphs, 1):
            if wanted in text.lower():
                return number
    return None


def identity(card: compiler.Card) -> dict[str, Any]:
    return {
        "traits": [dataclasses.asdict(trait) for trait in card.traits],
        "lights": list(card.lights),
        "photographed": card.photographed,
    }
