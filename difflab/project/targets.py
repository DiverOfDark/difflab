"""Everything a project can make, the job that makes it, and its state, worked out from the folder and the ledger.

Job inputs keep the names `planner._queue_chapter`, `looks.draw`, `production._plates` and `assembling` give them:
the runners read inputs by name and their cache keys are made of them. A project's jobs also carry `"project"`,
which no key hashes."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from difflab import config, store
from difflab.core.settings import AssembleSettings, Continuity, EditSettings, JudgeSettings
from difflab.models.ltx25 import config as ltx_config
from difflab.project import files, layout
from difflab.project.compile import Caption
from difflab.project.lint import Linted
from difflab.project.load import Loaded
from difflab.screenplay import assembling, compiler, drawn, looks, planner, words
from difflab.screenplay import production as productions
from difflab.screenplay import settings as job_settings
from difflab.screenplay.rows import member_card

MISSING, GIVEN, STALE, MADE, FLAGGED, APPROVED, FAILED, QUEUED, RUNNING = (
    "missing", "given", "stale", "made", "flagged", "approved", "failed", "queued", "running",
)  # fmt: skip
CURRENT = (MADE, APPROVED, GIVEN, FLAGGED)
KINDS = ("reference", "plate", "look", "keyframe", "clip", "chapter", "film", "final")


@dataclass(frozen=True)
class From:
    """Another target's output: a `from_job` once both are in one run, its job's outputs once it is made.
    `step` is which of the target's jobs: its first by default, -1 for the one that delivers it."""

    target: str
    output: str
    step: int = 0


@dataclass
class Job:
    tool: str
    inputs: dict[str, Any]
    settings: dict[str, Any]
    label: str


@dataclass
class Target:
    path: str
    kind: str
    jobs: list[Job]  # in order; a judge job last when there is one
    chapter: str = ""
    shot: str = ""
    member: str = ""
    reads: list[str] = field(default_factory=list)  # other targets it is made from
    seconds: float = 0.0  # of film, for a clip's estimate
    blocked: str = ""  # why it cannot be made now
    compiled: str = ""  # a clip's caption before any rewrite of the judge's: what its state is worked out from
    state: str = MISSING
    fingerprint: str = ""

    def data(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "state": self.state, "chapter": self.chapter,
                "shot": self.shot, "member": self.member, "blocked": self.blocked}  # fmt: skip


@dataclass
class Plan:
    loaded: Loaded
    targets: dict[str, Target]
    linted: Linted | None = None

    def of(self, kind: str) -> list[Target]:
        return [t for t in self.targets.values() if t.kind == kind]


def plan(loaded: Loaded, linted: Linted, captions: dict[str, Caption]) -> Plan:
    project = loaded.project
    rows = loaded.rows
    slug = project.slug
    common = {"project": slug, "production": 0}
    resolved = looks.resolve_rows(rows)
    from difflab.project.load import settings as chosen

    editor = chosen(project, "edit_image")
    assert isinstance(editor, EditSettings)
    verdicts = chosen(project, "judge")
    assert isinstance(verdicts, JudgeSettings)
    judging = project.meta.judge

    def editing(given: EditSettings) -> dict[str, Any]:
        return job_settings.editing(given, lambda tool: chosen(project, tool))

    out: dict[str, Target] = {}

    def record(path: str) -> dict[str, Any]:
        return dict(project.records.get(path) or {})

    def out_path(path: str) -> str:
        return layout.output_relative(slug, path)

    def judge(inputs: dict[str, Any], label: str) -> list[Job]:
        return [Job("judge", {**common, **inputs}, verdicts.data(), label)] if judging else []

    # --- drawn references: a member no picture shows -------------------------------------------
    sketch = editor.drawing().with_(megapixels=drawn.MEGAPIXELS)
    by_slug = {m.slug: m for m in rows.cast}
    for member in project.cast:
        if not member.path or any(not p.drawn for p in member.pictures):
            continue
        row = by_slug[member.id]
        path = f"{member.folder}/{member.id}/{layout.DRAWN[member.kind]}.png"
        seed = int(record(path).get("seed") or editor.seed)
        size = drawn.size_for(member.kind, rows.production.manifest)
        place = member.kind == "environment"
        out[path] = Target(path, "reference", [
            Job("draw_reference", {**common, "card": member_card(row), "seed": seed, "size": size},
                sketch.with_(seed=seed).data(), f"draw {member.id}"),
            *judge({"kind": "reference picture", "path": From(path, "frame"),
                    "purpose": f"a reference picture of the {row.noun} alone, whole and sharp, matching every "
                               "listed trait",
                    "arrangement": f"{{{member.id}}}, empty of people and animals" if place
                    else f"{{{member.id}}} alone on a plain backdrop",
                    "cast": [member.id], **compiler.judged_cast([row], [member.id], "reference picture")},
                   f"judge {member.id}"),
        ], member=member.id)  # fmt: skip

    # --- plates ----------------------------------------------------------------------------------
    for member in project.cast:
        if not member.file.plate:
            continue
        row = by_slug[member.id]
        place = member.kind == "environment"
        for picture in member.pictures:
            if picture.drawn:
                continue
            path = picture.path.rsplit(".", 1)[0] + ".plate.png"
            alone = words.PLATE_ALONE[picture.role == "face"]
            reference = next(r for r in rows.references if loaded.reference_paths[r.id] == picture.path)
            out[path] = Target(path, "plate", [
                Job("plate_ref", {**common, "picture": reference.artifact, "noun": row.noun,
                                  "traits": compiler.card_of(row).short(), "kind": row.kind, "seed": editor.seed},
                    editing(editor), f"plate {member.id} · {picture.role}"),
                *judge({"kind": "reference picture", "path": From(path, "frame"),
                        "purpose": f"a reference picture of the {row.noun}, "
                                   + ("every person and animal gone from it" if place else alone)
                                   + ", matching every listed trait",
                        "arrangement": f"{{{member.id}}}, empty of people and animals" if place
                        else f"{{{member.id}}} alone on a plain backdrop",
                        "cast": [member.id], **compiler.judged_cast([row], [member.id], "reference picture"),
                        **({} if place else {"pictures": {member.id: reference.artifact}})},
                       f"judge {member.id} · {picture.role} plate"),
            ], member=member.id, reads=[picture.path])  # fmt: skip

    # --- looks -----------------------------------------------------------------------------------
    look_paths: dict[int, str] = {}
    folders = {m.id: m.folder for m in project.cast}
    for casting_id, (member_id, stem) in loaded.casting_looks.items():
        look_paths[casting_id] = f"{folders[member_id]}/{member_id}/looks/{stem}.png"
    for casting_id, look in resolved.looks.items():
        if casting_id not in look_paths:
            continue
        path = look_paths[casting_id]
        wearer = project.member(look.member)
        assert wearer is not None and look.casting is not None
        row = by_slug[look.member]
        refs = rows.refs_of(row.id)
        reads: list[str] = []
        blocked = ""
        if look.source is None:
            base = looks.base_of(refs)
            source: Any = row.picture(base) if base is not None else None
            size = base.size if base is not None else []
            if base is None:
                blocked = f"{look.member} has no picture to draw “{look.label}” from: give or draw one"
            else:
                reads.append(loaded.reference_paths[base.id])
                # Queued beside its plate a look was drawn from the crop, bystander and room included, and went
                # stale when the plate passed: 138 s of minimax-h3 drawn twice.
                plate = reads[0].rsplit(".", 1)[0] + ".plate.png"
                settled = project.given(plate) or record(plate).get("state") in (APPROVED, FLAGGED)
                if judging and plate in out and not settled:
                    blocked = f"it is drawn from {plate}, not judged yet: make that first, or approve it"
        else:
            parent = look_paths.get(look.source, "")
            maker = resolved.looks[look.source].casting
            source, size = From(parent, "frame"), list(maker.size) if maker is not None else []
            reads.append(parent)
        form = look.form
        turned = bool(look.casting.form.strip())
        before = resolved.look(row.slug, look.source).form
        was = before.noun if before is not None else row.noun
        kind, noun = (form.kind, form.noun) if form is not None and not turned else (row.kind, row.noun)
        face = looks.face_in(row, refs) if form is None else None
        garment_name = wearer.looks[loaded.casting_looks[casting_id][1]].file.garment
        garment = None if turned or not garment_name else wearer.wardrobe.get(garment_name)
        seed = int(record(path).get("seed") or editor.seed)
        if not size and look.source is not None:
            size = [int(v) for v in record(look_paths.get(look.source, "")).get("size") or []]
        if not size:  # drawn from a look not made yet, in the same make: the size it will be drawn at
            origin = looks.base_of(refs)
            size = list(origin.size) if origin is not None else []
        base_ref = looks.base_of(refs)
        pictured = row.picture(base_ref) if base_ref is not None else None
        bible: dict[str, str] = {row.slug: pictured} if pictured else {}
        drawn_before: dict[str, Any] = {row.slug: source} if isinstance(source, str) else {}
        if form is None:
            purpose = (f"a reference picture of the {row.noun} as in its own reference photo, changed only "
                       f"in this: {look.text}")  # fmt: skip
            shown = bible
        elif turned:
            purpose = f"a reference picture of the {form.noun} that the {was} in its reference photo has become"
            shown = drawn_before or bible
            was = was if drawn_before or before is None else row.noun
        else:
            purpose = f"a reference picture of the {form.noun} as in its reference photo, changed only in this: "
            purpose += look.text
            shown = drawn_before
        out[path] = Target(path, "look", [
            Job("draw_look", {**common, "casting": 0, "source": source,
                              "face": row.picture(face) if face else None, "kind": kind, "noun": noun,
                              "amend": " ".join(look.casting.amend.split()), "size": list(size), "seed": seed,
                              **({"form": form.noun, "was": was} if form is not None and turned else {}),
                              **({"allowed": row.allowed} if row.allowed.strip() and not turned else {}),
                              **({"garment": out_path(garment), "garment_name": garment_name} if garment else {})},
                editing(editor.with_(seed=seed)), f"draw {look.member} · {look.label}"),
            *judge({"kind": "look picture", "path": From(path, "frame"), "purpose": purpose,
                    "arrangement": f"{{{row.slug}}} alone", "cast": [row.slug],
                    **compiler.judged_cast([row], [row.slug], "look picture"), "pictures": shown,
                    "looks": {row.slug: look.text},
                    **({"forms": {row.slug: {**dataclasses.asdict(form), **({"was": was} if turned else {})}}}
                       if form is not None else {})},
                   f"judge {look.member} · {look.label}"),
        ], member=look.member, reads=reads, blocked=blocked)  # fmt: skip

    for _ in out:  # a look drawn from a waiting look waits with it
        held = [t for t in out.values() if t.kind == "look" and not t.blocked and t.reads and t.reads[0] in out
                and out[t.reads[0]].kind == "look" and out[t.reads[0]].blocked]  # fmt: skip
        if not held:
            break
        for target in held:
            target.blocked = f"it is drawn from {target.reads[0]}, which waits"

    # --- shots: keyframes and clips --------------------------------------------------------------
    video = chosen(project, "render_chunk")
    continuity = chosen(project, "handoff")
    assert isinstance(continuity, Continuity)
    assembled = chosen(project, "assemble")
    assert isinstance(assembled, AssembleSettings)
    ltx = project.meta.engine == "ltx-2.5"
    engine = {"engine": ltx_config.ENGINE, "ltx": chosen(project, "render_ltx").data()} if ltx else {}
    cards = {m.slug: dataclasses.asdict(compiler.card_of(m)) for m in rows.cast}
    canvas = planner._canvas(rows.production)
    for chapter in project.chapters:
        take = linted.takes.get(chapter.stem)
        chapter_id = loaded.chapter_ids[chapter.stem]
        shots = rows.shots_of(chapter_id)
        if take is None or not shots:
            continue
        keyframes = [rows.keyframes[s.id] for s in shots]
        carries = continuity.tail_frames > 0 and not ltx
        tails, lands = compiler.joins(keyframes, shots, carries)
        latent = [tails[i] and compiler.latent(take, i) for i in range(len(shots))]
        first = keyframes[0]
        anchor: Any = first.provided if continuity.color_anchor else None
        frames: list[Any] = []
        for shot, keyframe, entry in zip(shots, keyframes, chapter.shots, strict=True):
            arrangement, where = planner.opening_in(take, shot.position)
            started, _ = planner._looks(resolved, shot)
            dressed = planner._worn(resolved, shot, end=False)
            forms = planner._forms(resolved, shot, end=False)
            path = f"{entry.base}.keyframe.png"
            cast = [str(m) for m in shot.plan.get("cast", [])]
            if keyframe.source == store.COMPOSED:
                seed = int(record(path).get("seed") or (int(video.data()["seed"]) + 1000 + shot.position))
                waiting = [look_paths.get(look.casting.id, "") for look in resolved.waiting(shot.id) if look.casting]
                under = planner.base_from(rows, arrangement, where, set(forms)) or {}
                handed = planner.pictures_from(rows, arrangement, under.get("keep"), dressed, set(forms))
                inputs = {
                    **common, "shot": 0, "arrangement": arrangement, "cards": cards, **under, "pictures": handed,
                    **planner.styled_from(rows, len(handed)), "note": keyframe.note, "looks": started,
                    **({"forms": forms} if forms else {}), "size": canvas, "seed": seed,
                    **({"anchor": anchor, "anchor_strength": continuity.color_anchor}
                       if shot.position and anchor is not None and continuity.color_anchor else {}),
                }  # fmt: skip
                out[path] = Target(path, "keyframe", [
                    Job("compose_keyframe", inputs, editor.with_(seed=seed).data(),
                        f"{layout.stem_of(entry.path)}: compose the keyframe"),
                    *(judge({"kind": "keyframe", "path": From(path, "frame"),
                             "purpose": f"the shot's first frame, as the arrangement says, before its action starts "
                                        f"({shot.action})",
                             "arrangement": arrangement, "cast": cast,
                             **compiler.judged_cast(rows.cast, cast, "keyframe"),
                             "pictures": planner.pictures_from(rows, arrangement, worn=dressed, formed=set(forms)),
                             "looks": started, **({"forms": forms} if forms else {})},
                            f"{layout.stem_of(entry.path)}: judge the keyframe") if cast or shot.action else []),
                ], chapter=chapter.stem, shot=entry.path, reads=[p for p in waiting if p],
                    blocked="; ".join(f"it shows {p}, not approved yet" for p in waiting if p))  # fmt: skip
                frames.append(From(path, "frame"))
                if shot.position == 0:
                    anchor = From(path, "frame") if continuity.color_anchor else None
            elif keyframe.source == store.PROVIDED:
                frames.append(keyframe.provided)
            else:
                frames.append(None)
        previous = ""
        for shot, keyframe, entry in zip(shots, keyframes, chapter.shots, strict=True):
            caption = captions.get(entry.path)
            path = f"{entry.base}.clip.mp4"
            cast = [str(m) for m in shot.plan.get("cast", [])]
            if keyframe.source == store.REFS:
                opening = None
            elif frames[shot.position] is not None:
                opening = frames[shot.position]
            else:
                opening = From(previous, "frame") if previous else None
            carry = From(previous, "latents") if latent[shot.position] and previous else None
            tail = From(previous, "tail") if tails[shot.position] and carry is None and previous else None
            seed = (
                entry.file.seed
                if entry.file.seed is not None
                else int(record(path).get("seed") or int(video.data()["seed"]) + shot.position)
            )
            compiled = caption.prompt if caption is not None else ""
            text = productions.revised(json.dumps(record(path).get("verdict") or {}), compiled)
            scene = words.SENTENCES["scene_frame"].split(":")[0].removeprefix("{picture} ")
            inputs = {
                **common, "opening": opening, "canvas": canvas,
                "closing": frames[shot.position + 1] if lands[shot.position] else None,
                "prompt": text, "tail": tail,
                **({"carry": carry, "carry_late": From(previous, "audio_late")} if carry else {}),
                **({"carried_on": True} if shot.position + 1 < len(shots) and latent[shot.position + 1] else {}),
                "anchor": anchor, "seed": seed, "seconds": shot.seconds, "position": shot.position,
                "count": len(shots),
                "references": [
                    *([frames[0]] if scene in text and frames[0] is not None and not ltx else []),
                    *(caption.pictures if caption is not None else []),
                ],
                "source": None,
            }  # fmt: skip
            reads = [p.target for p in (opening, carry, tail) if isinstance(p, From)]
            reads += [f"{chapter.shots[shot.position + 1].base}.keyframe.png"] if lands[shot.position] else []
            ended = planner._forms(resolved, shot, end=True)
            changed = planner._looks(resolved, shot)
            out[path] = Target(path, "clip", [
                Job("render_shot", inputs, {"video": video.data(), "continuity": continuity.data(), **engine},
                    f"{layout.stem_of(entry.path)}: {shot.action or text[:48]}"),
                *(judge({"kind": "clip", "path": From(path, "chunk"), "prompt": From(path, "prompt"),
                         "caption": compiled, "purpose": shot.action,
                         "arrangement": str(shot.plan.get("closing", "")), "cast": cast,
                         **compiler.judged_cast(rows.cast, cast, "clip"),
                         "pictures": planner.pictures_from(rows, " ".join(f"{{{m}}}" for m in cast),
                                                           worn=planner._worn(resolved, shot, end=True),
                                                           formed=set(ended)),
                         "looks": changed[0], "becomes": changed[1], **({"forms": ended} if ended else {}),
                         **({"said": [str(d["line"]) for d in shot.plan.get("dialogue", [])]}
                            if shot.plan.get("dialogue") else {})},
                        f"{layout.stem_of(entry.path)}: judge the clip") if cast or shot.action else []),
            ], chapter=chapter.stem, shot=entry.path, reads=reads, seconds=shot.seconds, compiled=compiled,
                blocked="no caption: the shot does not compile" if caption is None else "")  # fmt: skip
            previous = path
        clips = [f"{e.base}.clip.mp4" for e in chapter.shots]
        sources = [k.source for k in keyframes]
        parts = {
            "chunks": [From(c, "chunk") for c in clips], "audios": [From(c, "audio") for c in clips],
            "cuts": [From(c, "cut") for c in clips], "keys": [From(c, "key") for c in clips],
            **assembling.joins_of(continuity, assembled, sources, shots),
        }  # fmt: skip
        said = [assembling.lines(shot) for shot in shots]
        film_path = f"film/{chapter.stem}.mp4"
        out[film_path] = Target(film_path, "chapter", [
            Job("assemble", {**parts, "name": f"{slug}_{chapter.stem}"}, assembled.data(), "join the chapter"),
            Job("master", {"video": From(film_path, "video"), "chunks": parts["chunks"], "cuts": parts["cuts"],
                           "fades": parts["fades"], "chained": parts["chained"], "lines": said, "chapter": chapter.stem,
                           "finished": False, "name": f"{slug}_{chapter.stem}"},
                assembled.data(), "level and subtitle"),
        ], chapter=chapter.stem, reads=clips)  # fmt: skip
    chapters = [f"film/{c.stem}.mp4" for c in project.chapters]
    if chapters and all(c in out for c in chapters):
        out["film/film.mp4"] = Target("film/film.mp4", "film", [
            Job("film", {"videos": [From(c, "video", -1) for c in chapters],
                         "cues": [From(c, "cues", -1) for c in chapters],
                         "titles": [f"Chapter {i + 1}" + (f" · {c.file.title}" if c.file.title else "")
                                    for i, c in enumerate(project.chapters)],
                         "title": project.meta.title or slug, "name": slug},
                assembled.data(), "the film"),
        ], reads=chapters)  # fmt: skip
    return Plan(loaded, out, linted)


# --- state -----------------------------------------------------------------------------------------
def fingerprint(target: Target, plan_: Plan, memo: dict[str, str] | None = None) -> str:
    """A hash of what the target would be made from: every file by its bytes, every other target by its own
    fingerprint. Not by its key: a chained clip is queued before the clip it continues has one, and a key taken
    then would never match again."""
    project = plan_.loaded.project
    memo = {} if memo is None else memo
    if target.path in memo:
        return memo[target.path]

    def value(item: Any) -> Any:
        if isinstance(item, From) and item.target == target.path:
            return {"own": item.output}
        if isinstance(item, From) and item.target in plan_.targets:
            upstream = fingerprint(plan_.targets[item.target], plan_, memo)
            return {"made": upstream, "output": item.output, "step": item.step}
        if isinstance(item, From):
            made = project.records.get(item.target) or {}
            return {"made": made.get("key") or f"unmade:{item.target}", "output": item.output, "step": item.step}
        if isinstance(item, dict):
            return {k: value(v) for k, v in item.items() if k not in ("project", "production", "seed_note")}
        if isinstance(item, list | tuple):
            return [value(v) for v in item]
        if (
            isinstance(item, str)
            and "/" in item
            and item.lower().endswith((*layout.PICTURE, *layout.CLIP, *layout.SOUND))
        ):
            found = config.OUTPUT_DIR / item
            return files.sha(found) if found.is_file() else f"absent:{item}"
        return item

    def inputs(job: Job) -> dict[str, Any]:
        return {**job.inputs, "prompt": target.compiled} if job.tool == "render_shot" else job.inputs

    shape = [[job.tool, value(inputs(job)), job.settings] for job in target.jobs]
    memo[target.path] = hashlib.sha256(json.dumps(shape, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return memo[target.path]


def _waiting(record: dict[str, Any]) -> bool:
    """Whether the job a queued record names will still run: one cancelled with its run never settles its target."""
    if not record.get("job"):
        return True
    with store.connect() as connection:
        job = store.job(connection, int(record["job"]))
    return job is not None and not job.settled


def states(plan_: Plan) -> None:
    """Each target's state, a target read by another first: a stale, missing or flagged input makes it stale."""
    project = plan_.loaded.project
    done: dict[str, str] = {}
    prints: dict[str, str] = {}
    # With one stop a flagged picture is the person's to judge on the readiness view and is used as it is meanwhile,
    # so what is made from it is current; with every stop it holds what reads it until approved.
    unusable = (STALE, MISSING, FAILED) if project.meta.stops == "run" else (STALE, MISSING, FLAGGED, FAILED)

    def state_of(path: str, seen: tuple[str, ...] = ()) -> str:
        if path in done:
            return done[path]
        target = plan_.targets.get(path)
        record = project.records.get(path) or {}
        exists = project.file(path).is_file()
        if target is None:
            return GIVEN if exists else MISSING
        target.fingerprint = fingerprint(target, plan_, prints)
        if record.get("state") in (QUEUED, RUNNING) and _waiting(record):
            found = str(record["state"])
        elif exists and (not record or record.get("sha") != files.sha(project.file(path))):
            found = GIVEN
        elif not exists:
            found = FAILED if record.get("state") == FAILED else MISSING
        elif record.get("fingerprint") != target.fingerprint and record.get("by") != "person":
            found = STALE
        else:
            found = str(record.get("state") or MADE)
        if found not in (GIVEN, QUEUED, RUNNING) and found != MISSING:
            for read in target.reads:
                if read and read not in seen and state_of(read, (*seen, path)) in unusable:
                    found = STALE
                    break
        done[path] = found
        target.state = found
        return found

    for path in plan_.targets:
        state_of(path)
