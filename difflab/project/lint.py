"""Every rule a project's text must keep, code only, so it runs on every write and never waits for the card.

The plan, writer and caption layers are the old planner's own checks (`checks.plan_rules`, `writer_rules`,
`write_shot.chunk_problems`), run on the take the folder compiles to."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

from difflab.models.minimax_h3 import caption
from difflab.project import formats, layout
from difflab.project.formats import ERROR, WARNING, Problem
from difflab.project.load import Loaded, Look, Member, Project
from difflab.screenplay import checks, compiler, words
from difflab.screenplay import config as knobs
from difflab.tools import write_shot

CLIP = re.compile(r"\b(?:clip|chunk) (\d+)\b")
# Where in a shot file each of the old checks' codes points.
SECTION_OF = {
    "beats": "beats", "coverage": "beats", "carry": "beats", "settle": "beats", "airlock": "beats",
    "main_beat": "beats", "handoff": "beats", "phase": "beats", "entrance": "beats", "build": "beats",
    "reaction": "beats", "possessive": "beats", "sides": "beats", "placeholder": "beats", "actor": "beats",
    "labels": "beats", "timing": "beats", "say": "beats", "closing": "closing", "dialogue": "dialogue",
    "change": "change", "drift": "beats",
}  # fmt: skip
KEY_OF = {"camera": "camera", "cast": "cast", "place": "cast", "crowd": "cast", "join": "cast", "reference": "cast",
          "cut": "cut", "looks": "looks"}  # fmt: skip


@dataclass
class Linted:
    problems: list[Problem]
    takes: dict[str, compiler.Take]  # by chapter stem, for each chapter whose references hold

    def of(self, path: str) -> list[Problem]:
        return [p for p in self.problems if p.path == path]

    def errors(self, paths: list[str] | None = None) -> list[Problem]:
        return [p for p in self.problems if p.severity == ERROR and (paths is None or p.path in paths)]


def lint(loaded: Loaded) -> Linted:
    project = loaded.project
    out = list(project.problems)
    out += _members(project)
    takes: dict[str, compiler.Take] = {}
    for chapter in project.chapters:
        found = _references(project, chapter.stem)
        out += found
        if any(p.severity == ERROR for p in found) or not chapter.shots:
            continue
        chapter_row = loaded.rows.chapter(loaded.chapter_ids[chapter.stem])
        try:
            take = compiler.take_from(loaded.rows, chapter_row)
        except (KeyError, StopIteration, ValueError) as error:
            out.append(Problem(ERROR, "take", f"the chapter does not compile: {error}", chapter.path, 1))
            continue
        take = _with_looks(loaded, chapter.stem, take)
        takes[chapter.stem] = take
        paths = [shot.path for shot in chapter.shots]
        out += [_placed(project, paths, p) for p in checks.plan_rules(take)]
        out += _writer(project, chapter.stem, take)
        for index, shot in enumerate(chapter.shots):
            if shot.file.prompt:
                continue
            try:
                found_caption = write_shot.chunk_problems(take, index)
            except (KeyError, StopIteration, ValueError, compiler.CastError) as error:
                found_caption = [caption.Problem(ERROR, "compile", f"chunk {index + 1}: {error}")]
            out += [_placed(project, paths, p) for p in found_caption]
    return Linted(_unique(out), takes)


def _unique(found: list[Problem]) -> list[Problem]:
    return list(dict.fromkeys(found))


def _placed(project: Project, paths: list[str], problem: caption.Problem) -> Problem:
    """An old check's problem said where it is: the shot's file and the line of what it names."""
    found = CLIP.search(problem.message)
    index = int(found.group(1)) - 1 if found else -1
    path = paths[index] if 0 <= index < len(paths) else paths[0] if paths else ""
    message = CLIP.sub(lambda m: _name(paths, int(m.group(1)) - 1), problem.message)
    message = re.sub(r"^chunk \d+: ", "", message) if found else message
    severity = problem.severity if problem.severity in (ERROR, WARNING) else ERROR
    return Problem(severity, problem.code, message, path, _line(project, path, problem.code))


def _name(paths: list[str], index: int) -> str:
    return layout.stem_of(paths[index]) if 0 <= index < len(paths) else f"shot {index + 1}"


def _line(project: Project, path: str, code: str) -> int:
    shot = next((s for s in project.shots() if s.path == path), None)
    if shot is None:
        return 1
    text = formats.split(project.file(path).read_text())
    if code in SECTION_OF:
        return text.lines.get(SECTION_OF[code], 1)
    if code in KEY_OF:
        return text.keys.get(KEY_OF[code], 1)
    return 1


def _with_looks(loaded: Loaded, chapter: str, take: compiler.Take) -> compiler.Take:
    """The planner's own look fields, which `chunk_of` never fills, from the look files a shot starts."""
    project = loaded.project
    chapter_entry = next(c for c in project.chapters if c.stem == chapter)
    chunks = list(take.chunks)
    for index, shot in enumerate(chapter_entry.shots):
        shot_id = loaded.shot_ids[shot.path]
        started = {
            loaded.casting_looks[c.id] for c in loaded.rows.castings.get(shot_id, []) if c.id in loaded.casting_looks
        }
        changes, names, forms = {}, {}, {}
        for member_id, stem in started:
            member = project.member(member_id)
            assert member is not None
            look = member.looks[stem].file
            changes[member_id] = look.words
            names[member_id] = look.name
            if look.becomes:
                forms[member_id] = (look.becomes, look.kind)
        chunks[index] = dataclasses.replace(chunks[index], looks=changes, look_names=names, look_forms=forms)
    return dataclasses.replace(take, chunks=tuple(chunks))


def _members(project: Project) -> list[Problem]:
    out: list[Problem] = []
    seen: dict[str, str] = {}
    for member in project.members:
        where = member.path or f"{member.folder}/{member.id}"
        if not layout.member_id_ok(member.id):
            most = knobs.DIRECTOR_ID_LENGTH
            out.append(Problem(ERROR, "id", f"{member.id!r} is not a member id: lower case letters and _, at most "
                               f"{most}, as it is written {{{member.id}}} in a beat", where, 1))  # fmt: skip
        if member.id in seen:
            out.append(Problem(ERROR, "id", f"{member.id} is also {seen[member.id]}: a member id is one across "
                               "characters, props, locations and style", where, 1))  # fmt: skip
        seen.setdefault(member.id, where)
        file = member.file
        for row in file.traits:
            if row["part"] not in knobs.DIRECTOR_TRAIT_ORDER:
                parts = ", ".join(knobs.DIRECTOR_TRAIT_ORDER)
                line = _section(project, member.path, "traits")
                out.append(
                    Problem(ERROR, "trait", f"a trait's part is one of {parts}, not {row['part']!r}", where, line)
                )
        if not member.style and member.path and not file.traits and not file.appearance:
            out.append(Problem(WARNING, "trait", "no traits and no appearance: the caption says nothing of how it "
                               "looks", where, _section(project, member.path, "traits")))  # fmt: skip
        for look in member.looks.values():
            out += _look(project, member, look)
    return out


def _look(project: Project, member: Member, look: Look) -> list[Problem]:
    out: list[Problem] = []
    file = look.file
    text = formats.split(project.file(look.path).read_text())
    body = text.body_line + 1
    most = knobs.DIRECTOR_FORM_WORDS if file.becomes else knobs.DIRECTOR_LOOK_WORDS
    if len(file.words.split()) > most:
        out.append(Problem(ERROR, "looks", f"the look is {len(file.words.split())} words; at most {most}", look.path,
                           body))  # fmt: skip
    if not file.words.strip():
        out.append(Problem(ERROR, "looks", "say in words what the look has beyond the one it comes from", look.path,
                           body))  # fmt: skip
    fewest, longest = knobs.DIRECTOR_LOOK_NAME_WORDS
    if not fewest <= len(file.name.split()) <= longest:
        out.append(Problem(ERROR, "looks", f'name is {fewest} to {longest} words: "soaked coat", not {file.name!r}',
                           look.path, text.keys.get("name", 1)))  # fmt: skip
    if file.source not in ("", "base") and file.source not in member.looks:
        listed = ", ".join(member.looks) or "it has none"
        out.append(Problem(ERROR, "looks", f"from names {file.source!r}, which is no look of {member.id}: {listed}",
                           look.path, text.keys.get("from", 1)))  # fmt: skip
    if file.garment and file.garment not in member.wardrobe:
        out.append(Problem(ERROR, "looks", f"garment {file.garment!r} is not in {member.folder}/{member.id}/wardrobe/",
                           look.path, text.keys.get("garment", 1)))  # fmt: skip
    return out


def _section(project: Project, path: str, name: str) -> int:
    if not path:
        return 1
    return formats.split(project.file(path).read_text()).lines.get(name, 1)


def _references(project: Project, chapter: str) -> list[Problem]:
    """Every id a chapter's shots name exists: without this the chapter does not compile at all."""
    out: list[Problem] = []
    entry = next(c for c in project.chapters if c.stem == chapter)
    ids = {m.id: m for m in project.cast}
    for index, shot in enumerate(entry.shots):
        file, path = shot.file, shot.path
        text = formats.split(project.file(path).read_text())

        def fail(message: str, line: int, code: str = "reference") -> None:
            out.append(Problem(ERROR, code, message, path, line))  # noqa: B023 - called inside this iteration only

        for member in file.cast:
            if member not in ids:
                fail(f"cast names {member!r}, who is no member: {_listed(ids)}", text.keys.get("cast", 1))
        if file.toward and file.toward not in file.cast:
            fail(f"toward names {file.toward!r}, who is not in its cast", text.keys.get("toward", 1))
        if file.camera not in words.CAMERA_MOVES:
            fail(f"camera is one of {', '.join(words.CAMERA_MOVES)}, not {file.camera!r}", text.keys.get("camera", 1),
                 "camera")  # fmt: skip
        for name, said in (("beats", " ".join(b.text for b in file.beats)), ("closing", file.closing),
                           ("opening", file.opening_words), ("summary", file.summary)):  # fmt: skip
            for member in sorted(set(compiler.PLACEHOLDER.findall(said)) - set(ids)):
                fail(f"{{{member}}} is no member: {_listed(ids)}", text.lines.get(name, 1))
        for beat in file.beats:
            for member in beat.who:
                if member not in ids:
                    fail(f"a beat's who names {member!r}, who is no member", beat.line)
        for line in file.dialogue:
            if line.who not in file.cast:
                fail(f"{line.who} speaks and is not in the cast", line.at, "dialogue")
        for member, stem in file.looks.items():
            if member not in file.cast:
                fail(f"looks changes {member}, who is not in the cast", text.keys.get("looks", 1), "looks")
            elif member in ids and stem != "base" and stem not in ids[member].looks:
                missing = f"{ids[member].folder}/{member}/looks/{stem}.look.md"
                fail(
                    f"looks names {member}'s {stem!r}, and {missing} does not exist", text.keys.get("looks", 1), "looks"
                )
        if index == 0 and file.opening == "chain":
            fail("a chapter's first shot opens on a keyframe or on its references, not on a shot before it",
                 text.keys.get("opening", 1), "opening")  # fmt: skip
        if index == 0 and file.cut:
            fail("a chapter's first shot does not cut", text.keys.get("cut", 1), "cut")
        if file.cut == "new" and not file.opening_words:
            fail('a "new" cut writes its ## Opening: the first frame, naming everyone in it',
                 text.lines.get("opening", 1), "cut")  # fmt: skip
        if index == 0 and not file.opening_words and file.opening != "refs":
            fail("a chapter's first shot writes its ## Opening: the first frame, naming everyone in it",
                 text.lines.get("opening", 1), "opening")  # fmt: skip
    return out


def _listed(ids: dict[str, Member]) -> str:
    return "the cast is " + ", ".join(sorted(ids)) if ids else "the project has no members yet"


def _writer(project: Project, chapter: str, take: compiler.Take) -> list[Problem]:
    """The writer's rules on each beat's text as it will be compiled."""
    out: list[Problem] = []
    entry = next(c for c in project.chapters if c.stem == chapter)
    living = {m for m in take.members if take.cards[m].kind in compiler.LIVING}
    for shot, chunk in zip(entry.shots, take.chunks, strict=True):
        if shot.file.prompt:
            continue
        written = compiler.written(chunk)
        lines = {id(b): b.line for b in shot.file.beats}
        for beat, said in zip(chunk.beats, shot.file.beats, strict=False):
            if beat not in written:
                continue
            line = lines.get(id(said), 1)
            for problem in checks.writer_rules(beat.action, set(chunk.cast), set(beat.who) & living):
                out.append(Problem(ERROR, problem.code, problem.message, shot.path, line))
            spoken = sum(beat.start <= d.start < beat.end for d in chunk.dialogue)
            if beat.action.count("{say}") != spoken:
                out.append(Problem(WARNING, "say", f"this beat has {spoken} line(s) of dialogue and {{say}} "
                                   f"{beat.action.count('{say}')} time(s): a line with no {{say}} is said after the "
                                   "beats, where its speaker is not acting", shot.path, line))  # fmt: skip
    return out
