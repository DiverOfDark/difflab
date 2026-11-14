"""What each stage of a plan run does: the director's tools over the store's rows.

A stage job keys itself by everything it reads - the production, its inputs, the model, every
prompt's words and every knob - and a finished job under the same key is reused whole, rows included:
a plan run asked again with nothing changed writes nothing and asks the VLM nothing. The production
is part of every key on purpose: two productions planned from the same photos are two sets of rows.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from difflab import config, store
from difflab.core import context, media, protocol, ui
from difflab.core.cache import cache
from difflab.core.keys import Key, key
from difflab.core.types import Frame
from difflab.models.minimax_h3.settings import VideoSettings
from difflab.screenplay import book as books
from difflab.screenplay import checks, compiler, crops, looks, words
from difflab.screenplay import config as knobs
from difflab.screenplay import production as production_module
from difflab.screenplay.rows import Rows
from difflab.tools import (
    cards,
    cut_crops,
    direct,
    ground,
    guess,
    opening,
    plan_shots,
    refine_idea,
    ruling,
    survey,
    write_shot,
)  # fmt: skip
from difflab.work import Skipped


def _path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else config.OUTPUT_DIR / path


def _frame(value: Any) -> Frame:
    return media.frame_from_image(_path(value))


def _fingerprint() -> dict[str, Any]:
    """The model, every prompt's words and every knob: a change to any of them is a different plan."""
    # The judge's, the composer's and the idea editor's words are not the planner's: a change to them re-plans
    # nothing made from a story.
    others = ("JUDGE_", "COMPOSE_", "IDEA_")
    prompts = {name: value for name, value in vars(words).items() if name.isupper() and not name.startswith(others)}
    settings = {name: value for name, value in vars(knobs).items() if name.startswith("DIRECTOR_")}
    return {"model": direct.MODEL.get(), "prompts": prompts, "knobs": settings}


def _taken(inputs: dict[str, Any]) -> dict[str, int]:
    return {"take": int(inputs["take"])} if inputs.get("take") else {}


@contextlib.contextmanager
def _take(inputs: dict[str, Any]) -> Iterator[None]:
    token = direct.TAKE.set(int(inputs.get("take") or 0))
    try:
        yield
    finally:
        direct.TAKE.reset(token)


def _start(tool: str, made: Key) -> dict[str, Any] | None:
    """Record the running job's key, and hand back an earlier job's outputs under it if there is one."""
    ctx = context.current()
    with store.connect() as connection:
        if ctx.job_id is not None:
            store.set_job_key(connection, ctx.job_id, str(made))
        previous = store.last_done_job(connection, tool, str(made))
    if previous is None or previous.id == ctx.job_id:
        return None
    ui.note(f"{tool}: already done as {made}")
    return Skipped(previous.outputs)


def _members(listed: list[dict[str, Any]]) -> dict[str, direct.Member]:
    return {str(m["id"]): direct.Member(**{k: str(v) for k, v in m.items()}) for m in listed}


def _found(listed: list[dict[str, Any]]) -> list[crops.Found]:
    return [
        crops.Found(
            str(f["label"]),
            crops.Box(*(float(v) for v in f["box"])),
            crops.Box(*(float(v) for v in f["head"])) if f.get("head") else None,
            str(f.get("part", "")),
        )
        for f in listed
    ]


def _found_data(listed: list[crops.Found]) -> list[dict[str, Any]]:
    return [
        {
            "label": f.label,
            "box": list(f.box.pixels()),
            "head": list(f.head.pixels()) if f.head else None,
            "part": f.part,
        }
        for f in listed
    ]


def _shows(listed: list[list[str]]) -> list[tuple[str, ...]]:
    return [tuple(str(m) for m in shown) for shown in listed]


def _card(slug: str, member: direct.Member, identity: dict[str, Any]) -> compiler.Card:
    return compiler.Card(
        slug,
        member.kind,
        member.noun,
        member.possessive,
        tuple(
            compiler.Trait(str(t["part"]), str(t["phrase"]), str(t["short"]), str(t["name"]))
            for t in identity["traits"]
        ),
        tuple(str(light) for light in identity.get("lights", [])),
        bool(identity.get("photographed", True)),
    )


def _identity(card: compiler.Card) -> dict[str, Any]:
    return books.identity(card)


def _overlay(
    members: dict[str, direct.Member], shows: list[tuple[str, ...]], pinned: list[store.Member], dropped: list[str]
) -> tuple[dict[str, direct.Member], list[tuple[str, ...]]]:
    """The survey's cast with the hand's edits over it: a pinned member as written, a dropped one gone,
    and a member decided in words in no photo, so nothing is cut or read of it."""
    out = {slug: member for slug, member in members.items() if slug not in dropped}
    for member in pinned:
        out[member.slug] = direct.Member(member.slug, member.kind, member.noun, member.possessive, member.find)
    unseen = {m.slug for m in pinned if not m.identity.get("photographed", True)} | set(dropped)
    return out, [tuple(m for m in listed if m not in unseen) for listed in shows]


# --- the stages ----------------------------------------------------------------------------------
def run_guess_reference(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    frame = _frame(inputs["path"])
    made = key("guess_reference", 1, photo=frame.pixels, **_fingerprint())
    outputs = _start("guess_reference", made) or {"path": str(inputs["path"]), **guess.guess(frame)}
    if inputs.get("production") or inputs.get("project"):
        books.of(inputs).style_words(str(inputs["path"]), str(outputs.get("look") or ""))
    return outputs


def run_same_person(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    first, second = _frame(inputs["a"]), _frame(inputs["b"])
    made = key("same_person", 1, a=first.pixels, b=second.pixels, **_fingerprint())
    if (previous := _start("same_person", made)) is not None:
        return previous
    same, why = ruling.same_person(first, second)
    return {"ruled": {"pair": [int(i) for i in inputs["pair"]], "same": same, "why": why}}


def _labelled(inputs: dict[str, Any]) -> tuple[list[survey.Label], list[list[int]], list[dict[str, Any]]]:
    """Each photo's label with the face rulings applied: a photo ruled the same person as a labelled one
    takes its entity, and the others ruled alike are one group. Also each merge, for the page to say."""
    labels = [
        survey.Label(str(given.get("kind") or ""), str(given.get("entity") or ""))
        for given in inputs.get("labels") or []
    ]
    parent = list(range(len(labels)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for ruled in inputs.get("same") or []:
        if ruled and ruled.get("same"):
            a, b = (int(i) for i in ruled["pair"])
            parent[root(b)] = root(a)
    groups: dict[int, list[int]] = {}
    for i in range(len(labels)):
        groups.setdefault(root(i), []).append(i)
    merged = []
    for group in groups.values():
        entity = next((labels[i].entity for i in group if labels[i].entity), "")
        for i in group:
            if entity and not labels[i].entity:
                labels[i] = survey.Label("character", entity)
                merged.append({"photo": i, "entity": entity})
    return labels, [g for g in groups.values() if len(g) > 1], merged


def _known(given: Any) -> survey.Surveyed | None:
    if not given:
        return None
    return survey.Surveyed(
        {str(m["id"]): direct.Member(**{k: str(v) for k, v in m.items()}) for m in given["members"]},
        [tuple(str(m) for m in shown) for shown in given["shows"]],
        {str(k): str(v) for k, v in (given.get("aliases") or {}).items()},
    )


def run_survey(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """One chapter read for its cast, told what the chapters before it found; the last one drops the rest."""
    book, idea = books.of(inputs), str(inputs["idea"])
    frames = [_frame(p) for p in inputs["photos"]]
    pinned, manifest = book.by_hand()
    dropped = [str(m) for m in manifest.get("dropped", [])]
    labels, same, merged = _labelled(inputs)
    known = _known(inputs.get("known"))
    chapter = int(inputs.get("chapter_position") or 0)
    # Only a production edited by hand keys by the edits, so one never edited keeps the key it had.
    hand = [
        {**dataclasses.asdict(direct.Member(m.slug, m.kind, m.noun, m.possessive, m.find)),
         "photographed": m.identity.get("photographed", True)}
        for m in pinned
    ]  # fmt: skip
    edits = {"by_hand": hand, "dropped": dropped} if hand or dropped else {}
    told = {
        **(
            {"labels": [dataclasses.asdict(label) for label in labels]}
            if any(label.kind or label.entity for label in labels)
            else {}
        ),
        **({"same": same} if same else {}),
        **({"known": inputs["known"]} if known else {}),
    }
    made = key(
        "survey", 1, production=book.scope, idea=idea, photos=[f.pixels for f in frames], **edits, **told,
        **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("survey", made)) is not None:
        _announce(chapter, previous)
        return previous
    surveyed = survey.survey(idea, frames, known, labels, same)
    members, shows = _overlay(surveyed.members, surveyed.shows, pinned, dropped)
    kept = {m.slug for m in pinned}
    photos = [str(p) for p in inputs["photos"]]
    unmatched = [
        {"photo": photos[i], "about": about, "likely": likely} for i, (about, likely) in surveyed.unplaced.items() if i
    ]
    book.put_cast(members, kept, bool(inputs.get("last", True)), dict(surveyed.aliases), unmatched)
    listed = [dataclasses.asdict(m) for m in members.values()]
    cast = {"members": listed, "shows": [list(s) for s in shows], "aliases": surveyed.aliases}
    outputs = {
        **cast, "cast": cast, "unmatched": unmatched, "merged": merged,
        "new": [{**dataclasses.asdict(members[m]), "photos": sum(m in s for s in shows)} for m in surveyed.new
                if m in members],
    }  # fmt: skip
    _announce(chapter, outputs)
    return outputs


def _announce(chapter: int, outputs: dict[str, Any]) -> None:
    run = context.current().run
    if run is not None and outputs.get("new"):
        found = [
            {k: str(v) for k, v in m.items() if k in ("id", "kind", "noun", "find", "photos")} for m in outputs["new"]
        ]
        run.emit(protocol.Found(chapter=chapter, members=found))


def skip_survey(inputs: dict[str, Any]) -> dict[str, Any] | None:
    """A chapter not read: the cast as the chapters before it left it. The first one has nothing to pass on."""
    known = inputs.get("known")
    return None if not known else {**known, "cast": known, "unmatched": [], "merged": [], "new": []}


# Per tool, the outputs a job skipped by a person hands on, from its inputs; a tool absent here is not skipped.
SKIPS: dict[str, Callable[[dict[str, Any]], dict[str, Any] | None]] = {
    "survey": skip_survey,
    "guess_reference": lambda inputs: {"path": str(inputs["path"]), "kind": "", "about": "", "look": ""},
    "same_person": lambda inputs: {"ruled": {"pair": list(inputs["pair"]), "same": None, "why": "skipped"}},
}


def run_ground(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book, index = books.of(inputs), int(inputs["index"])
    members = _members(inputs["members"])
    listed = [members[m] for m in _shows(inputs["shows"])[index] if m in members]
    frame = _frame(inputs["photo"])
    made = key(
        "ground", 1, production=book.scope, photo=frame.pixels, members=[dataclasses.asdict(m) for m in listed],
        **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("ground", made)) is not None:
        return previous
    found = ground.ground(frame, listed) if listed else []
    return {"found": _found_data(found)}


def run_cut_crops(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book = books.of(inputs)
    photos = [str(p) for p in inputs["photos"]]
    frames = [_frame(p) for p in photos]
    members = _members(inputs["members"])
    shows = _shows(inputs["shows"])
    found = [_found(listed) for listed in inputs["found"]]
    kinds = {m.id: m.kind for m in members.values()}
    aspect = None if inputs.get("aspect") in (None, "") else float(inputs["aspect"])
    fit = str(inputs.get("fit") or "crop")
    video = VideoSettings(**settings["video"])
    _, manifest = book.by_hand()
    detached = [list(map(str, entry)) for entry in manifest.get("detached", [])]
    made = key(
        "cut_crops", 3, production=book.scope, photos=[f.pixels for f in frames], shows=inputs["shows"],
        found=inputs["found"], kinds=kinds, aspect=aspect, video=video,
        **({"detached": detached} if detached else {}),
        **({"fit": fit, "beyond": knobs.OPENING_EXTEND_BEYOND} if fit != "crop" else {}), **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("cut_crops", made)) is not None:
        book.put_references(photos, previous, str(made))
        book.plate_cut()
        return previous
    cut = cut_crops.opening_and_crops(frames, found, shows, kinds, aspect, video, fit)
    cut = dataclasses.replace(cut, crops=[c for c in cut.crops if [c.member, photos[c.photo], c.role] not in detached])
    lost = {(member, role) for member, _, role in detached}
    gaps = crops.gaps(cut.crops, cut.dropped, found, shows, kinds, lost)
    for gap in gaps:
        ui.note(f"{gap.member}: no {gap.role} reference, {gap.why}")
    first = cache.path(made, ".png")
    cut.frame.pil().save(first)
    folder = cache.directory / "crops"
    folder.mkdir(parents=True, exist_ok=True)
    listed = []
    for crop in cut.crops:
        path = folder / f"{made.token}_{crop.key}.png"
        crop.cut(frames[crop.photo]).pil().save(path)
        listed.append({**dataclasses.asdict(crop), "box": list(crop.box.pixels()), "path": store.relative(path)})
    outputs = {
        "opening": store.relative(first),
        "cut": list(cut.cut.pixels()),
        "canvas": {**dataclasses.asdict(cut.canvas), "seconds": cut.canvas.duration},
        "seconds": cut.canvas.duration,
        "crops": listed,
        "gaps": [dataclasses.asdict(gap) for gap in gaps],
        "extend": cut.extend,
    }
    book.put_references(photos, outputs, str(made))
    book.plate_cut()
    return outputs


def run_cards(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book, index = books.of(inputs), int(inputs["index"])
    members = _members(inputs["members"])
    listed = [members[m] for m in _shows(inputs["shows"])[index] if m in members]
    frame = _frame(inputs["photo"])
    made = key(
        "cards", 1, production=book.scope, photo=frame.pixels, members=[dataclasses.asdict(m) for m in listed],
        **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("cards", made)) is not None:
        return previous
    return {"card": cards.identify([frame], [listed])[0]}


def run_describe_opening(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book = books.of(inputs)
    members = _members(inputs["members"])
    shows = _shows(inputs["shows"])
    found = _found(inputs["found"])
    cut = crops.Box(*(float(v) for v in inputs["cut"]))
    card = dict(inputs["card"])
    frame = _frame(inputs["opening"])
    in_opening = [
        members[m]
        for m in shows[0]
        if m in members and members[m].kind != "environment" and cut_crops.inside(found, m, cut)
    ]
    layout = cut_crops.layout(found, in_opening, cut)
    made = key(
        "describe_opening", 1, production=book.scope, opening=frame.pixels,
        members=[dataclasses.asdict(m) for m in in_opening], card=card,
        layout=[(m.id, part, where) for m, part, where in layout],
        **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("describe_opening", made)) is not None:
        return previous
    seen = opening.describe_opening(frame, in_opening, card, layout)
    return {"seen": dataclasses.asdict(seen), "in_opening": [m.id for m in in_opening]}


def run_tidy(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book, idea = books.of(inputs), str(inputs["idea"])
    members = _members(inputs["members"])
    shows = _shows(inputs["shows"])
    seen = [dict(card) for card in inputs["cards"]]
    found = [_found(listed) for listed in inputs["found"]]
    pinned = {m.slug: m.identity for m in book.by_hand()[0] if m.slug in members}
    production = book.production()
    aliases = {m.slug: m.aliases for m in book.rows().cast if m.aliases}
    made = key(
        "tidy", 1, production=book.scope, idea=idea, members=inputs["members"], shows=inputs["shows"], cards=seen,
        found=inputs["found"], **({"by_hand": pinned} if pinned else {}), **({"aliases": aliases} if aliases else {}),
        **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("tidy", made)) is not None:
        return previous
    asked = {slug: member for slug, member in members.items() if slug not in pinned}
    merged, conflicts = cards.merge(idea, asked, seen, found, shows)
    identities = {slug: _identity(card) for slug, card in merged.items()}
    identities |= {
        slug: {"traits": [], "lights": [], "photographed": True, **identity} for slug, identity in pinned.items()
    }
    told = production.story_kind == "text"
    # A video's story is its captions' change, not a description: nothing in it argues with a photograph.
    texts = {
        slug: ruling.novel(idea, card, aliases.get(slug, ""))
        for slug, card in merged.items()
        if told and card.photographed
    }
    book.put_cards(identities, conflicts, texts, set(pinned))
    return {"cards": identities}


def run_describe_member(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """One member read again from each photograph it was cut from, tidied, and checked against the story."""
    production_id = int(inputs["production"])
    with store.connect() as connection:
        production = store.production(connection, production_id)
        member = store.member(connection, int(inputs["member"]))
        if production is None or member is None:
            raise LookupError(f"member {inputs['member']} was deleted before it was described")
        own = [r for r in store.refs_of(connection, member.id) if r.photo and not r.generated]
        story = next(
            (c.story for c in store.chapters_of(connection, production_id) if c.story.strip()), production.story
        )
    photos = [p for p in production.manifest.get("photos", []) if p in {r.photo for r in own}]
    frames = [_frame(p) for p in photos]
    asked = direct.Member(member.slug, member.kind, member.noun, member.possessive, member.find)
    largest = {photo: max((r for r in own if r.photo == photo), key=lambda r: r.quality) for photo in photos}
    found = [[crops.Found(member.slug, crops.Box(*map(float, largest[photo].box)))] for photo in photos]
    seen = cards.identify(frames, [[asked]] * len(frames))
    merged, conflicts = cards.merge(story, {member.slug: asked}, seen, found, [(member.slug,)] * len(frames))
    card = merged[member.slug]
    told = production.story_kind == "text" and card.photographed
    texts = ruling.novel(story, card, member.aliases) if told else []
    with store.connect() as connection, store.transaction(connection):
        store.update_member(connection, member.id, identity=_identity(card), appearance="", pinned=False)
        store.set_conflicts(connection, member.id, conflicts.get(member.slug, []), texts)
        moved = production_module.stale_casting(connection, member.id)
    return {"card": _identity(card), "conflicts": len(conflicts.get(member.slug, [])) + len(texts), "stale": moved}


def run_arrange(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book = books.of(inputs)
    members = _members(inputs["members"])
    identities = {str(k): dict(v) for k, v in inputs["cards"].items()}
    in_opening = [str(m) for m in inputs["in_opening"]]
    seen_data = dict(inputs["seen"])
    seen = direct.Seen(
        description=str(seen_data["description"]),
        layout=str(seen_data["layout"]),
        hands=str(seen_data["hands"]),
        sided=tuple(str(s) for s in seen_data["sided"]),
        mouths=str(seen_data["mouths"]),
    )
    hand = str(book.by_hand()[1].get("opening_words") or "")
    made = key(
        "arrange", 1, production=book.scope, seen=seen_data, in_opening=in_opening,
        cards={m: identities[m] for m in in_opening if m in identities},
        **({"by_hand": hand} if hand else {}), **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("arrange", made)) is not None:
        return previous
    listed = [_card(m, members[m], identities[m]) for m in in_opening if m in members and m in identities]
    arrangement = hand or opening.arrange_opening(seen, listed)
    book.put_opening(arrangement)
    return {"arrangement": arrangement}


def run_plan_shots(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book = books.of(inputs)
    outputs = _plan_shots(book, inputs, settings)
    book.replan(book.chapter(inputs["chapter"]), outputs, str(inputs["opening"]), str(inputs["idea"]))
    book.put_voices(dict(outputs.get("voices") or {}))
    _write_and_compile(book, inputs, len(outputs["chunks"]))
    book.after_plan(book.chapter(inputs["chapter"]))
    return outputs


def _write_and_compile(book: books.Book, inputs: dict[str, Any], count: int) -> None:
    """The run's write and compile jobs, one each per shot the plan chose: the run could not know how
    many when it was queued. A plan job reused by key still adds them, since its run has none."""
    ctx = context.current()
    with store.connect() as connection, store.transaction(connection):
        if ctx.run_id is None or ctx.job_id is None:
            return
        if any(job.tool == "write_shot" for job in store.jobs_of(connection, ctx.run_id)):
            return
        common = {**book.common, "chapter": inputs["chapter"]}
        written = [
            store.add_job(
                connection, ctx.run_id, "write_shot",
                {**common, "position": i, "planned": {"from_job": ctx.job_id, "output": "chunks"}, **_taken(inputs)},
                label=f"write shot {i + 1}", settings=book.for_job("write_shot"),
            ).id
            for i in range(count)
        ]  # fmt: skip
        for i in range(count):
            store.add_job(
                connection, ctx.run_id, "compile_shot",
                {**common, "position": i, "written": [{"from_job": job, "output": "summary"} for job in written]},
                label=f"compile shot {i + 1}", settings=book.for_job("compile_shot"),
            )  # fmt: skip


def _plan_shots(book: books.Book, inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    chapter = book.chapter(inputs["chapter"])
    idea, total = str(inputs["idea"]), float(inputs["take_seconds"])
    members = _members(inputs["members"])
    identities = {str(k): dict(v) for k, v in inputs["cards"].items()}
    arrangement = str(inputs["arrangement"])
    seconds, tail, budget = float(inputs["seconds"]), bool(inputs["tail"]), int(inputs["budget"])
    shortest = float(inputs.get("shortest") or knobs.DIRECTOR_CLIP_MIN)
    video = VideoSettings(**settings["video"])
    rows = book.rows()
    production = rows.production
    catalogue, entered = _versions_before(rows, chapter, members)
    photos = [str(p) for p in production.manifest.get("photos", [])]
    refs = compiler.refs_of(rows.cast_references, rows.cast, photos)
    aliases = {m.slug: m.aliases for m in rows.cast if m.aliases.strip() and m.slug in members}
    wardrobe = {m.slug: [g["name"] for g in m.wardrobe] for m in rows.cast if m.wardrobe and m.slug in members}
    made = key(
        "plan_shots", 3, production=book.scope, chapter=inputs["chapter"], idea=idea, take_seconds=total,
        members=inputs["members"],
        cards=identities, refs={k: dataclasses.asdict(r) for k, r in refs.items()}, arrangement=arrangement,
        seconds=seconds, tail=tail, budget=budget, **({"aliases": aliases} if aliases else {}), **_taken(inputs),
        **({"wardrobe": wardrobe} if wardrobe else {}), versions=catalogue, now=entered,
        opening=str(inputs["opening"]),
        **({"shortest": shortest} if shortest != knobs.DIRECTOR_CLIP_MIN else {}),
        **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("plan_shots", made)) is not None:
        return previous
    base = compiler.Take(
        title=production.title,
        members=tuple(members),
        cards={slug: _card(slug, member, identities[slug]) for slug, member in members.items() if slug in identities},
        refs=refs,
        opening=arrangement,
        ambience="",
        seconds=seconds,
        tail=tail,
        budget=budget,
    )
    with _take(inputs):
        planned = plan_shots.plan(
            base, idea, total, aliases, shortest, wardrobe,
            versions={m: [plan_shots.Version(v["name"], v["words"], _small(v["picture"])) for v in vs]
                      for m, vs in catalogue.items()},
            now=entered, opening=_small(inputs["opening"]),
        )  # fmt: skip
    chunks = [compiler.plan_of(chunk) for chunk in planned.chunks]
    ids = {(m, v["name"]): v["id"] for m, vs in catalogue.items() for v in vs if v["id"] is not None}

    def parent(member: str, start: str) -> str:
        """A version a clip starts from: "base", an earlier chapter's look by id, or "@" and this plan's name."""
        if not start or start == store.BASE:
            return start
        return str(ids[member, start]) if (member, start) in ids else f"@{start}"

    changed = [
        {m: {"amend": chunk.looks.get(m, ""), "label": chunk.look_names.get(m, ""),
             "parent": parent(m, chunk.look_from.get(m, "")),
             **({"form": form[0], "form_kind": form[1]} if (form := chunk.look_forms.get(m)) else {})}
         for m in {**chunk.looks, **chunk.look_from}}
        for chunk in planned.chunks
    ]  # fmt: skip
    kept = dataclasses.replace(planned, seconds=seconds, tail=tail, budget=budget)
    book.put_plan(chapter, kept, chunks, changed, video, str(inputs["opening"]), idea)
    return {
        "chunks": chunks,
        "ambience": planned.ambience,
        "story": [list(e) for e in planned.story],
        "order": list(planned.members),
        "looks": changed,
        "voices": dict(planned.voices),
    }


def _small(path: Any) -> Any:
    return None if not path else direct.shrink(_frame(path), knobs.DIRECTOR_SURVEY_PIXELS)


def _versions_before(
    rows: Rows, chapter: store.Chapter, members: dict[str, Any]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Each member's looks made before this chapter, base first, and the name of the one it enters it with.

    A look of this chapter or a later one is left out: `looks.resolve` drops a parent not yet made in film
    order, and the chapter's own looks are what this plan decides again."""
    earlier = {s.id for c in rows.chapters if c.position < chapter.position for s in rows.shots_of(c.id)}
    catalogue: dict[str, list[dict[str, Any]]] = {}
    for member in rows.cast:
        if member.slug in members:
            base = looks.base_of(rows.refs_of(member.id))
            picture = member.picture(base) if base is not None else None
            catalogue[member.slug] = [{"name": store.BASE, "words": "", "picture": picture, "id": None}]
    resolved = looks.resolve_rows(rows)
    for look in resolved.looks.values():
        assert look.casting is not None
        if look.casting.shot_id not in earlier or look.member not in catalogue:
            continue
        taken, name, count = {v["name"] for v in catalogue[look.member]}, look.label, 2
        while name in taken:
            name, count = f"{look.label} {count}", count + 1
        picture = look.casting.artifact if look.approved else None
        catalogue[look.member].append({"name": name, "words": look.said, "picture": picture, "id": look.id})
    last: dict[str, int | None] = {}
    for shot_id in resolved.order:
        if shot_id in earlier:
            last |= {member: placed.look for member, placed in resolved.placed[shot_id].items()}
    names = {m: {v["id"]: v["name"] for v in vs} for m, vs in catalogue.items()}
    return catalogue, {m: names[m].get(last.get(m), store.BASE) for m in catalogue}


def run_write_shot(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book = books.of(inputs)
    chapter = book.chapter(inputs["chapter"])
    position = int(inputs["position"])
    rows = book.rows()
    shot = rows.shots_of(chapter.id)[position]
    take = compiler.take_from(rows, chapter)
    made = key(
        "write_shot", 1, production=book.scope, shot=book.shot_key(chapter, position), plan=books.bare(shot.plan),
        cards=take.cards, refs=take.refs, opening=take.opening, ambience=take.ambience,
        closing_before=take.chunks[position - 1].closing if position else "",
        **_taken(inputs), **_fingerprint(),
    )  # fmt: skip
    if (previous := _start("write_shot", made)) is not None and shot.plan.get("summary"):
        return previous
    with _take(inputs):
        written = write_shot.write_one(take, position)
    chunk = written.chunks[position]
    book.put_prose(chapter, position, compiler.plan_of(chunk))
    return {"summary": chunk.summary, "sounds": chunk.sounds, "beats": [beat.prose for beat in chunk.beats]}


def run_compile_shot(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    book = books.of(inputs)
    chapter = book.chapter(inputs["chapter"])
    position = int(inputs["position"])
    rows = book.rows()
    shots = rows.shots_of(chapter.id)
    take = compiler.take_from(rows, chapter)
    pictures = compiler.pictures_from(rows)
    compiled = compiler.compile_shot(take, position)
    problems = write_shot.chunk_problems(take, position)
    if position == len(shots) - 1:
        everything = [compiler.compile_chunk(take, index).prompt for index in range(len(shots))]
        problems += checks.cross_chunk_rules(take, everything) + checks.plan_rules(take)
    found = [dataclasses.asdict(problem) for problem in problems]
    made = key(
        "compile_shot", 1, production=book.scope, shot=book.shot_key(chapter, position), prompt=compiled.prompt,
        pictures=compiled.references,
    )  # fmt: skip
    handed = [pictures[name] for name in compiled.references if name in pictures]
    book.put_compiled(chapter, position, compiled, handed, found, str(made))
    if problems:
        ui.panel(
            f"shot {position + 1}: the gate",
            {f"{p.severity} · {p.code} {i}": p.message for i, p in enumerate(problems)},
            color="red" if any(p.severity == "error" for p in problems) else "yellow",
        )
    return {"text": compiled.prompt, "pictures": handed, "problems": len(problems), "key": str(made)}


def run_refine_idea(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    round_ = int(inputs["round"])
    frames = [_frame(p) for p in inputs["photos"]]
    with _take({"take": round_}):  # every round samples anew; the same round asked again is cached
        draft = refine_idea.refine(
            str(inputs["idea"]), frames, float(inputs["take_seconds"]), float(inputs["seconds"]),
            str(inputs.get("previous") or ""), str(inputs.get("feedback") or ""),
        )  # fmt: skip
    story = draft.story()
    if inputs.get("project"):
        from difflab.project.book import FolderBook

        FolderBook(str(inputs["project"])).put_idea(
            story, list(draft.changes), list(draft.questions), str(inputs.get("feedback") or "")
        )
    if "production" in inputs:  # a story not yet begun keeps its rounds in the page (`ideas.draft`)
        with store.connect() as connection, store.transaction(connection):
            store.write_idea(
                connection, int(inputs["production"]), round_, story, list(draft.changes), list(draft.questions)
            )
    return {"story": story, "changes": list(draft.changes), "questions": list(draft.questions)}


PLAN_RUNNERS = {
    "guess_reference": run_guess_reference,
    "same_person": run_same_person,
    "survey": run_survey,
    "ground": run_ground,
    "cut_crops": run_cut_crops,
    "cards": run_cards,
    "describe_opening": run_describe_opening,
    "tidy": run_tidy,
    "describe_member": run_describe_member,
    "arrange": run_arrange,
    "plan_shots": run_plan_shots,
    "write_shot": run_write_shot,
    "compile_shot": run_compile_shot,
    "refine_idea": run_refine_idea,
}
