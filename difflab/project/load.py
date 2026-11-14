"""A project folder as the rows the old engine's pure halves read (`screenplay.rows.Rows`).

Ids are numbered here, per load, in film and cast order; they never leave the process."""

from __future__ import annotations

import dataclasses
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from difflab import store
from difflab.core.cache import cache
from difflab.core.keys import key
from difflab.core.settings import Continuity, Settings
from difflab.models.ltx25 import config as ltx_config
from difflab.models.minimax_h3 import pipeline
from difflab.project import files, formats, layout, ledger
from difflab.screenplay import config as knobs
from difflab.screenplay import crops
from difflab.screenplay.rows import Rows
from difflab.tools.plan_shots import on_grid

STATES = {
    "approved": store.APPROVED, "flagged": store.NEEDS_REVIEW, "made": store.MADE, "queued": store.QUEUED,
    "running": store.RUNNING, "failed": store.FAILED,
}  # fmt: skip
# The most a picture of each role is handed over at; a larger one goes as a resized copy on the 32 grid.
# A 12 MP photo dropped in whole costs 11,000 rows of a chunk's 3,000.
BUDGET = {
    "face": knobs.DIRECTOR_FACE_SIZE[0] * knobs.DIRECTOR_FACE_SIZE[1], "body": knobs.DIRECTOR_VIEW_PIXELS,
    "view": knobs.DIRECTOR_VIEW_PIXELS, "object": knobs.DIRECTOR_VIEW_PIXELS,
    "environment": knobs.DIRECTOR_ENVIRONMENT_PIXELS, "style": knobs.DIRECTOR_ENVIRONMENT_PIXELS,
}  # fmt: skip
PLAN = "plan.json"


@dataclass
class Picture:
    path: str
    role: str
    drawn: bool  # made by `draw_reference` from the card: a member's only picture
    plate: str | None = None  # its `.plate.png`, when there is one


@dataclass
class Look:
    stem: str
    path: str
    file: formats.LookFile
    picture: str | None


@dataclass
class Member:
    id: str
    folder: str
    path: str
    file: formats.MemberFile
    pictures: list[Picture] = field(default_factory=list)
    looks: dict[str, Look] = field(default_factory=dict)
    wardrobe: dict[str, str] = field(default_factory=dict)
    voice: str | None = None
    photos: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return self.file.kind

    @property
    def style(self) -> bool:
        return self.folder == "style"

    @property
    def folder_kind(self) -> str:
        return layout.FOLDERS[self.folder]


@dataclass
class Shot:
    stem: str
    path: str
    chapter: str
    file: formats.ShotFile

    @property
    def base(self) -> str:
        return self.path.removesuffix(".shot.md")


@dataclass
class Chapter:
    stem: str
    path: str
    file: formats.PlotFile
    shots: list[Shot] = field(default_factory=list)


@dataclass
class Project:
    slug: str
    meta: formats.ProjectFile
    chapters: list[Chapter]
    members: list[Member]
    records: dict[str, dict[str, Any]]
    notes: dict[str, Any]
    problems: list[formats.Problem]
    version: str

    @property
    def root(self) -> Path:
        return layout.root(self.slug)

    @property
    def cast(self) -> list[Member]:
        return [m for m in self.members if not m.style]

    def member(self, member_id: str) -> Member | None:
        return next((m for m in self.members if m.id == member_id), None)

    def shots(self) -> list[Shot]:
        return [shot for chapter in self.chapters for shot in chapter.shots]

    def file(self, path: str) -> Path:
        return layout.resolve(self.slug, path, hidden=True)

    def record(self, path: str) -> dict[str, Any] | None:
        """The engine's record of the file at `path`, while the file is the bytes it made; None for one given."""
        found = self.records.get(path)
        target = self.file(path)
        if not target.is_file():
            return found if found is not None and found.get("state") in ("queued", "running", "failed") else None
        if found is None or found.get("sha") != files.sha(target):
            return None
        return found

    def given(self, path: str) -> bool:
        return self.file(path).is_file() and self.record(path) is None


_cache: dict[str, Project] = {}
_guard = threading.Lock()


def read(slug: str) -> Project:
    """The project as it is on disk now, parsed once per version."""
    version = files.version(slug)
    with _guard:
        held = _cache.get(slug)
    if held is not None and held.version == version:
        return held
    project = _read(slug, version)
    with _guard:
        _cache[slug] = project
    return project


def _read(slug: str, version: str) -> Project:
    base = layout.root(slug)
    if not (base / layout.PROJECT).is_file():
        raise LookupError(f"no project {slug!r}")
    problems: list[formats.Problem] = []
    meta, found = formats.read_project((base / layout.PROJECT).read_text(), layout.PROJECT)
    problems += found
    chapters: list[Chapter] = []
    for path in sorted((base / "plot").glob("*.plot.md")):
        relative = f"plot/{path.name}"
        plot, found = formats.read_plot(path.read_text(), relative)
        problems += found
        chapter = Chapter(layout.stem_of(path.name), relative, plot)
        for shot_path in sorted((base / "shots" / chapter.stem).glob("*.shot.md")):
            shot_relative = f"shots/{chapter.stem}/{shot_path.name}"
            shot, found = formats.read_shot(shot_path.read_text(), shot_relative)
            problems += found
            chapter.shots.append(Shot(layout.stem_of(shot_path.name), shot_relative, chapter.stem, shot))
        chapters.append(chapter)
    for orphan in sorted((base / "shots").glob("*")) if (base / "shots").is_dir() else []:
        if orphan.is_dir() and not (base / "plot" / f"{orphan.name}.plot.md").is_file():
            problems.append(formats.Problem(formats.ERROR, "chapter", f"shots/{orphan.name} has no plot: name it as "
                                            f"a plot/*.plot.md stem, or add plot/{orphan.name}.plot.md",
                                            f"shots/{orphan.name}", 0))  # fmt: skip
    members: list[Member] = []
    for folder in (*layout.CAST_ORDER, "style"):
        for directory in sorted((base / folder).iterdir()) if (base / folder).is_dir() else []:
            if directory.is_dir():
                member, found = _member(base, folder, directory)
                problems += found
                members.append(member)
    records = ledger.read(slug)
    notes_path = base / layout.HIDDEN / PLAN
    notes = json.loads(notes_path.read_text()) if notes_path.is_file() else {}
    return Project(slug, meta, chapters, members, records, notes, problems, version)


def _member(base: Path, folder: str, directory: Path) -> tuple[Member, list[formats.Problem]]:
    kind_folder = layout.FOLDERS[folder]
    relative = f"{folder}/{directory.name}"
    problems: list[formats.Problem] = []
    texts = sorted(directory.glob(f"*.{kind_folder}.md"))
    if len(texts) > 1:
        problems.append(formats.Problem(formats.ERROR, "member", f"{relative} holds one *.{kind_folder}.md, "
                                        f"not {len(texts)}", relative, 0))  # fmt: skip
    elif not texts:
        said = f"{relative} has no {directory.name}.{kind_folder}.md yet: a draft writes it from its photos"
        problems.append(formats.Problem(formats.WARNING, "member", said, relative, 0))
    if texts:
        path = f"{relative}/{texts[0].name}"
        parsed, found = formats.read_member(texts[0].read_text(), path, kind_folder)
        problems += found
    else:
        path, parsed = "", formats.MemberFile(kind={"location": "environment", "prop": "object", "style": "style",
                                                    "character": "person"}[kind_folder])  # fmt: skip
    member = Member(directory.name, folder, path, parsed)
    roles = layout.ROLES.get(parsed.kind, ("style",))
    for picture in sorted(directory.iterdir()):
        name = picture.name
        if not picture.is_file() or not name.lower().endswith(layout.PICTURE) or ".plate." in name:
            continue
        stem = name.split(".")[0]
        role = next((r for r in roles if stem == r or (stem.startswith(r) and stem[len(r) :].isdigit())), None)
        if role is None:
            if parsed.kind != "style" or stem != "style":
                problems.append(formats.Problem(formats.WARNING, "picture", f"{relative}/{name} is not named for a "
                                                f"role ({', '.join(roles)}), so it is not handed over",
                                                f"{relative}/{name}", 0))  # fmt: skip
                continue
            role = "style"
        plated = directory / f"{stem}.plate.png"
        member.pictures.append(Picture(f"{relative}/{name}", role, False,
                                       f"{relative}/{plated.name}" if plated.is_file() else None))  # fmt: skip
    for look_path in sorted((directory / "looks").glob("*.look.md")):
        look_relative = f"{relative}/looks/{look_path.name}"
        parsed_look, found = formats.read_look(look_path.read_text(), look_relative)
        problems += found
        stem = layout.stem_of(look_path.name)
        drawn_look = [p for p in (directory / "looks").glob(f"{stem}.*") if p.suffix in layout.PICTURE]
        look_picture = f"{relative}/looks/{drawn_look[0].name}" if drawn_look else None
        member.looks[stem] = Look(stem, look_relative, parsed_look, look_picture)
    for garment in sorted((directory / "wardrobe").glob("*")):
        if garment.suffix.lower() in layout.PICTURE:
            member.wardrobe[garment.stem] = f"{relative}/wardrobe/{garment.name}"
    voice = next((p for p in directory.glob("voice.*") if p.suffix.lower() in layout.SOUND), None)
    member.voice = f"{relative}/{voice.name}" if voice else None
    member.photos = [f"{relative}/photos/{p.name}" for p in sorted((directory / "photos").glob("*")) if p.is_file()]
    return member, problems


# --- settings ------------------------------------------------------------------------------------
def settings(project: Project, tool: str) -> Settings:
    """The tool's settings as a job of this project runs with: code defaults, this machine's, the project's."""
    from difflab.screenplay import settings as chosen  # here: it imports the tools

    with store.connect() as connection:
        machine = store.overrides(connection, chosen.MACHINE, "", tool)
    resolved, _ = chosen.settings_class(tool).resolve(machine, project.meta.settings.get(tool) or {})
    return resolved


def longest(project: Project) -> float:
    return on_grid(project.meta.shot_seconds[1], math.inf)


def canvas(project: Project) -> dict[str, Any]:
    """The canvas the film renders at: the one the draft's cut left, or the aspect at the video's megapixels."""
    if project.notes.get("canvas"):
        return dict(project.notes["canvas"])
    video = settings(project, "render_chunk")
    megapixels = float(getattr(video, "megapixels", 0.4))
    width = round(1000 * project.meta.aspect)
    geometry = pipeline.settling_canvas(width, 1000, longest(project), megapixels)
    return {**dataclasses.asdict(geometry), "seconds": longest(project)}


# --- rows ----------------------------------------------------------------------------------------
@dataclass
class Loaded:
    project: Project
    rows: Rows
    shot_paths: dict[int, str]  # shot id -> its .shot.md
    shot_ids: dict[str, int]
    chapter_ids: dict[str, int]  # plot stem -> chapter id
    member_ids: dict[str, int]
    reference_paths: dict[int, str]  # reference id -> its picture in the folder
    casting_looks: dict[int, tuple[str, str]]  # casting id -> (member, look stem) it first makes


def rows(project: Project) -> Loaded:
    cast_area = (lambda c: int(c["width"]) * int(c["height"]))(canvas(project))
    member_ids: dict[str, int] = {}
    members: list[store.Member] = []
    references: list[store.Reference] = []
    reference_paths: dict[int, str] = {}
    photos: list[str] = []
    for position, member in enumerate(project.members):
        number = position + 1
        member_ids[member.id] = number
        pictured = False
        for picture in member.pictures:
            target = project.file(picture.path)
            record = project.record(picture.path)
            drawn = record is not None and record.get("tool") == "draw_reference"
            picture.drawn = drawn
            pictured = pictured or not drawn
            cut = record is not None  # the cut or the drawing sized it already
            artifact, size, quality = _handed(project, picture.path, picture.role, 0 if cut else cast_area)
            width, height = files.picture_size(target)
            photo = str((record or {}).get("photo") or layout.output_relative(project.slug, picture.path))
            photos += [] if photo in photos else [photo]
            plate = None
            approved = (project.record(picture.plate) or {}).get("state") == "approved" if picture.plate else False
            if picture.plate is not None and (project.given(picture.plate) or approved):
                plate = _handed(project, picture.plate, picture.role, 0 if cut else cast_area)[0]
            reference = store.Reference(
                id=len(references) + 1, state=STATES.get(str((record or {}).get("state")), store.PINNED),
                wanted_key=(record or {}).get("key"), artifact=artifact, current_job=None, review="",
                reviewed_by=str((record or {}).get("by") or ""), reviewed_at=None, pinned=record is None,
                member_id=number, role=store.GENERATED if drawn else picture.role, photo=photo,
                box=[int(v) for v in (record or {}).get("box") or [0, 0, width, height]], size=list(size),
                rows=(size[0] // 32) * (size[1] // 32),
                shows=[str(m) for m in (record or {}).get("shows") or [member.id]],
                quality=float((record or {}).get("quality") or quality),
                provided=None if record is not None else layout.output_relative(project.slug, picture.path),
                seed=(record or {}).get("seed"), plate=plate,
            )  # fmt: skip
            references.append(reference)
            reference_paths[reference.id] = picture.path
        file = member.file
        members.append(
            store.Member(
                id=number,
                production_id=0,
                slug=member.id,
                kind=file.kind,
                noun=file.noun,
                possessive=file.possessive,
                find=file.find,
                identity={
                    "traits": [dict(t) for t in file.traits],
                    "lights": list(file.lights),
                    "photographed": pictured,
                },
                position=position,
                pinned=False,
                aliases=", ".join(file.aliases),
                appearance=file.appearance,
                allowed=file.allowed,
                voice=file.voice,
                delivery=file.delivery,
                reference_audio=layout.output_relative(project.slug, member.voice) if member.voice else "",
                plate=file.plate,
                wardrobe=[
                    {"name": name, "path": layout.output_relative(project.slug, path)}
                    for name, path in member.wardrobe.items()
                ],
            )
        )
    chapters: list[store.Chapter] = []
    shots: dict[int, list[store.Shot]] = {}
    keyframes: dict[int, store.Keyframe] = {}
    castings: dict[int, list[store.Casting]] = {}
    shot_paths: dict[int, str] = {}
    chapter_ids: dict[str, int] = {}
    casting_looks: dict[int, tuple[str, str]] = {}
    first_made: dict[tuple[str, str], int] = {}
    plans: dict[str, dict[str, Any]] = {}
    most = longest(project)
    for position, chapter in enumerate(project.chapters):
        chapter_id = position + 1
        chapter_ids[chapter.stem] = chapter_id
        chapters.append(store.Chapter(id=chapter_id, production_id=0, position=position, title=chapter.file.title,
                                      status="", story=chapter.file.story))  # fmt: skip
        listed: list[store.Shot] = []
        first_keyframe: str | None = None
        for index, entry in enumerate(chapter.shots):
            shot_id = len(shot_paths) + 1
            shot_paths[shot_id] = entry.path
            shot_file = entry.file
            place = next((m for m in shot_file.cast if (one := project.member(m)) and one.kind == "environment"), "")
            toward = shot_file.toward or place
            seconds = on_grid(shot_file.seconds, most) if shot_file.seconds > 0 else 0.0
            plan = {
                "purpose": shot_file.purpose, "cast": list(shot_file.cast),
                "beats": [{"start": b.start, "end": b.end, "phase": b.phase, "who": list(b.who), "action": b.text,
                           "prose": ""} for b in shot_file.beats],
                "camera_move": shot_file.camera, "camera_toward": toward, "mouths": list(shot_file.mouths),
                "closing": shot_file.closing, "irreversible_change": shot_file.change,
                "dialogue": [{"who": d.who, "start": d.start, "language": d.language, "line": d.line}
                             for d in shot_file.dialogue],
                "summary": shot_file.summary, "sounds": shot_file.sound, "seconds": seconds, "cut": shot_file.cut,
                "opening": shot_file.opening_words if shot_file.cut == "new" else "",
                "keyframe": index > 0 and shot_file.opening == "keyframe" and not shot_file.cut,
                "scene": shot_file.scene,
            }  # fmt: skip
            listed.append(store.Shot(
                id=shot_id, chapter_id=chapter_id, position=index, scene=shot_file.scene, action=shot_file.purpose,
                camera=f"{shot_file.camera} → {toward}",
                dialogue=" / ".join(f"{d.who}: {d.line}" for d in shot_file.dialogue), seconds=seconds, chained=True,
                created_at=0.0, updated_at=0.0, plan=plan, pinned=False,
            ))  # fmt: skip
            keyframe = _keyframe(project, entry, shot_id, index, first_keyframe)
            if index == 0 and keyframe.source == store.PROVIDED:
                first_keyframe = keyframe.provided
            keyframes[shot_id] = keyframe
            castings[shot_id] = _castings(project, entry, shot_id, member_ids, first_made, casting_looks,
                                          sum(len(c) for c in castings.values()))  # fmt: skip
        shots[chapter_id] = listed
        opening = chapter.shots[0].file.opening_words if chapter.shots else ""
        events = project.notes.get("story", {}).get(chapter.stem, [])
        plans[str(chapter_id)] = {"ambience": chapter.file.ambience, "story": events, "opening_arrangement": opening}
    engine = ltx_config.ENGINE if project.meta.engine == "ltx-2.5" else ""
    canvas_now = canvas(project)
    noted = [str(p) for p in project.notes.get("photos", [])]
    manifest = {
        "engine": engine, "canvas": canvas_now, "seconds": most, "tail": True,
        "budget": knobs.DIRECTOR_REFERENCE_ROWS,
        "photos": [*noted, *(p for p in photos if p not in noted)], "aspect": project.meta.aspect,
        "opening_arrangement": plans.get("1", {}).get("opening_arrangement", ""), "chapter_plans": plans,
    }  # fmt: skip
    production = store.Production(
        id=0, slug=project.slug, title=project.meta.title or project.slug, story_kind="text",
        story="\n\n".join(c.file.story for c in project.chapters), manifest=manifest, created_at=0.0,
        updated_at=0.0, keep=False,
    )  # fmt: skip
    continuity = settings(project, "handoff")
    assert isinstance(continuity, Continuity)
    version = ""
    if engine:
        from difflab.models.ltx25.settings import LtxSettings

        chosen = settings(project, "render_ltx")
        assert isinstance(chosen, LtxSettings)
        version = chosen.version()
    # The cut's own order: it is the order a chunk presents the crops it holds.
    ranked = sorted(references, key=lambda r: (_order(project, reference_paths[r.id]), r.id))
    built = Rows(production, members, ranked, chapters, shots, keyframes, castings, continuity, version)
    return Loaded(project, built, shot_paths, {p: i for i, p in shot_paths.items()}, chapter_ids, member_ids,
                  reference_paths, casting_looks)  # fmt: skip


def _order(project: Project, path: str) -> int:
    record = project.records.get(path) or {}
    return int(record["order"]) if "order" in record else 1_000_000


def _made(record: dict[str, Any] | None, artifact: str | None, given: bool) -> dict[str, Any]:
    state = store.PINNED if given else STATES.get(str((record or {}).get("state")), store.MISSING)
    return {
        "state": state, "wanted_key": (record or {}).get("key"), "artifact": artifact, "current_job": None,
        "review": "", "reviewed_by": str((record or {}).get("by") or ""), "reviewed_at": None, "pinned": given,
    }  # fmt: skip


def _keyframe(project: Project, entry: Shot, shot_id: int, index: int, first: str | None) -> store.Keyframe:
    path = f"{entry.base}.keyframe.png"
    file = entry.file
    record = project.record(path)
    present = project.file(path).is_file()
    given = present and record is None
    artifact = layout.output_relative(project.slug, path) if present else None
    if file.cut == "back" and index and first is not None:
        source, provided = store.PROVIDED, first
    elif file.opening == "chain" and index:
        source, provided = store.CHAINED, None
    elif file.opening == "refs":
        source, provided = store.REFS, None
    elif given:
        source, provided = store.PROVIDED, artifact
    else:
        source, provided = store.COMPOSED, None
    made = _made(record, artifact if source in (store.COMPOSED, store.PROVIDED) else None, given)
    return store.Keyframe(**made, id=shot_id, shot_id=shot_id, source=source, note=file.note,
                          seed=(record or {}).get("seed"), provided=provided, landed=file.landed)  # fmt: skip


def _castings(
    project: Project,
    entry: Shot,
    shot_id: int,
    member_ids: dict[str, int],
    first_made: dict[tuple[str, str], int],
    casting_looks: dict[int, tuple[str, str]],
    before: int,
) -> list[store.Casting]:
    out: list[store.Casting] = []
    for position, slug in enumerate(m for m in entry.file.cast if m in member_ids):
        casting_id = before + len(out) + 1
        member = project.member(slug)
        assert member is not None
        named = entry.file.looks.get(slug, "")
        fields: dict[str, Any] = {"parent": None, "amend": "", "label": "", "form": "", "form_kind": ""}
        made = _made(None, None, False)
        size: list[int] = []
        seed = None
        if named == store.BASE:
            fields["parent"] = store.BASE
        elif named and (slug, named) in first_made:
            fields["parent"] = str(first_made[slug, named])
        elif named and named in member.looks:
            look = member.looks[named]
            source = look.file.source
            parent = (
                store.BASE
                if source == store.BASE
                else str(first_made[slug, source])
                if (slug, source) in first_made
                else None
            )
            fields = {"parent": parent, "amend": look.file.words or look.file.name, "label": look.file.name,
                      "form": look.file.becomes, "form_kind": look.file.kind if look.file.becomes else ""}  # fmt: skip
            first_made[slug, named] = casting_id
            casting_looks[casting_id] = (slug, named)
            if look.picture is not None:
                record = project.record(look.picture)
                given = record is None
                made = _made(record, layout.output_relative(project.slug, look.picture), given)
                # With one stop, a picture the judge flagged is the person's to judge on the readiness view: what
                # shows the look goes ahead with it rather than waiting.
                if given or (made["state"] == store.NEEDS_REVIEW and project.meta.stops == "run"):
                    made["state"] = store.APPROVED
                size = list(files.picture_size(project.file(look.picture)))
                seed = (record or {}).get("seed")
        out.append(store.Casting(**made, id=casting_id, shot_id=shot_id, member_id=member_ids[slug], position=position,
                                 origin="", size=size, seed=seed, pictured=None, **fields))  # fmt: skip
    return out


def _handed(project: Project, path: str, role: str, canvas_area: int) -> tuple[str, tuple[int, int], float]:
    """The file a picture is handed over as, relative to output/, its size and its quality (its own pixels)."""
    target = project.file(path)
    width, height = files.picture_size(target)
    budget = min(BUDGET.get(role, knobs.DIRECTOR_VIEW_PIXELS), canvas_area)
    if not canvas_area or width * height <= budget:
        return layout.output_relative(project.slug, path), (width, height), float(width * height)
    box, size = crops.fitted(crops.Box(0, 0, width, height), budget, (width, height), canvas_area)
    made = key("project_reference", 1, sha=files.sha(target), box=list(box.pixels()), size=list(size))
    copy = cache.path(made, ".png")
    if not copy.is_file():
        with Image.open(target) as image:
            cut = image.convert("RGB").crop(box.pixels()).resize(size, Image.Resampling.LANCZOS)
            files.atomic(copy, _png(cut))
    return store.relative(copy), size, float(width * height)


def _png(image: Image.Image) -> bytes:
    import io

    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()
