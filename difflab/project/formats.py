"""Text to data and back for each typed file. Parsing forgives section order and blank sections; an unknown
key or section is kept and said as a warning. Serialising is the one way data becomes text, the page's
forms included, so a form never writes a format of its own."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

ERROR, WARNING = "error", "warning"


@dataclass(frozen=True)
class Problem:
    severity: str
    code: str
    message: str
    path: str = ""
    line: int = 0

    def data(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class Text:
    """A typed file split: front matter, the body before the first `##`, each section and the line it starts on."""

    meta: dict[str, Any]
    lead: str
    sections: dict[str, str]
    lines: dict[str, int]
    body_line: int
    problems: list[Problem] = field(default_factory=list)
    keys: dict[str, int] = field(default_factory=dict)


SECTION = re.compile(r"^##\s+(.+?)\s*$")


def split(text: str) -> Text:
    meta: dict[str, Any] = {}
    keys: dict[str, int] = {}
    problems: list[Problem] = []
    lines = text.splitlines()
    body_start = 0
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
        if end is None:
            problems.append(Problem(ERROR, "shape", "the front matter opens with --- and is never closed", line=1))
        else:
            try:
                loaded = yaml.safe_load("\n".join(lines[1:end])) or {}
            except yaml.YAMLError as error:
                mark = getattr(error, "problem_mark", None)
                where = (mark.line + 2) if mark is not None else 1
                problems.append(Problem(ERROR, "shape", f"the front matter is not YAML: {_said(error)}", line=where))
                loaded = {}
            if not isinstance(loaded, dict):
                problems.append(Problem(ERROR, "shape", "the front matter is key: value lines", line=2))
                loaded = {}
            meta = {str(k): v for k, v in loaded.items()}
            for number in range(1, end):
                if found := re.match(r"([A-Za-z_][\w-]*)\s*:", lines[number]):
                    keys.setdefault(found.group(1), number + 1)
            body_start = end + 1
    lead: list[str] = []
    sections: dict[str, list[str]] = {}
    starts: dict[str, int] = {}
    current: list[str] = lead
    for number, line in enumerate(lines[body_start:], body_start + 1):
        found = SECTION.match(line)
        if found:
            name = found.group(1).strip().lower()
            current = sections.setdefault(name, [])
            starts.setdefault(name, number)
            continue
        current.append(line)
    return Text(
        meta,
        "\n".join(lead).strip(),
        {name: "\n".join(body).strip() for name, body in sections.items()},
        starts,
        body_start + 1,
        problems,
        keys,
    )


def _said(error: Exception) -> str:
    return " ".join(str(error).split())[:200]


def front(meta: dict[str, Any]) -> str:
    """Front matter, keys in the order given, leaf lists and maps in flow style: `cast: [keeper, dog]`."""
    if not meta:
        return ""
    dumped = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, default_flow_style=None, width=100_000)
    return f"---\n{dumped}---\n"


def joined(meta: dict[str, Any], lead: str = "", sections: list[tuple[str, str]] | None = None) -> str:
    parts = [front(meta).rstrip("\n")] if meta else []
    if lead.strip():
        parts.append(lead.strip())
    for name, body in sections or []:
        if body.strip():
            parts.append(f"## {name}\n{body.strip()}")
    return "\n\n".join(parts) + "\n"


# --- checking a value's type, as the shape lint says it ------------------------------------------
class Shape:
    def __init__(self, path: str, text: Text) -> None:
        self.path, self.text = path, text
        self.problems: list[Problem] = [dataclasses.replace(p, path=path) for p in text.problems]

    def fail(self, message: str, line: int = 0, code: str = "shape") -> None:
        self.problems.append(Problem(ERROR, code, message, self.path, line or 1))

    def warn(self, message: str, line: int = 0, code: str = "unknown") -> None:
        self.problems.append(Problem(WARNING, code, message, self.path, line or 1))

    def line_of(self, key: str) -> int:
        return _key_line(self.text, key)

    def section_line(self, name: str) -> int:
        return self.text.lines.get(name, self.text.body_line)

    def text_of(self, key: str, default: str = "") -> str:
        value = self.text.meta.get(key, default)
        if value is None:
            return default
        if isinstance(value, (dict, list)):
            self.fail(f"{key} is one line of text", self.line_of(key))
            return default
        return str(value)

    def number(self, key: str, default: float | None = None) -> float | None:
        value = self.text.meta.get(key, default)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.fail(f"{key} is a number, not {value!r}", self.line_of(key))
            return default
        return float(value)

    def flag(self, key: str, default: bool = False) -> bool:
        value = self.text.meta.get(key, default)
        if not isinstance(value, bool):
            self.fail(f"{key} is true or false, not {value!r}", self.line_of(key))
            return default
        return value

    def words(self, key: str) -> list[str]:
        value = self.text.meta.get(key) or []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if not isinstance(value, list):
            self.fail(f"{key} is a list: [a, b]", self.line_of(key))
            return []
        return [str(v).strip() for v in value if str(v).strip()]

    def mapping(self, key: str) -> dict[str, Any]:
        value = self.text.meta.get(key) or {}
        if not isinstance(value, dict):
            self.fail(f"{key} is a map: {{a: b}}", self.line_of(key))
            return {}
        return {str(k): v for k, v in value.items()}

    def one_of(self, key: str, allowed: tuple[str, ...], default: str) -> str:
        value = self.text_of(key, default)
        if value not in allowed:
            self.fail(f"{key} is one of {', '.join(repr(a) for a in allowed)}, not {value!r}", self.line_of(key))
            return default
        return value

    def known(self, keys: tuple[str, ...], sections: tuple[str, ...]) -> None:
        for key in self.text.meta:
            if key not in keys:
                self.warn(f"{key} is not a field of this file; it is kept and does nothing", self.line_of(key))
        for name in self.text.sections:
            if name not in sections:
                self.warn(f"## {name} is not a section of this file; it is kept and does nothing",
                          self.section_line(name))  # fmt: skip


def _key_line(text: Text, key: str) -> int:
    return text.keys.get(key, 1)


# --- project.md ----------------------------------------------------------------------------------
ENGINES = ("minimax-h3", "ltx-2.5")
STOPS = ("run", "all")
PROJECT_KEYS = ("title", "engine", "aspect", "target_seconds", "shot_seconds", "stops", "gpu_minutes", "judge",
                "settings")  # fmt: skip


@dataclass
class ProjectFile:
    title: str = ""
    engine: str = "minimax-h3"
    aspect: float = 16 / 9
    aspect_said: str = "16:9"
    target_seconds: float = 60.0
    shot_seconds: tuple[float, float] = (6.0, 10.0)
    stops: str = "run"
    gpu_minutes: float = 20.0
    judge: bool = True
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        meta: dict[str, Any] = {
            "title": self.title, "engine": self.engine, "aspect": self.aspect_said,
            "target_seconds": _plain(self.target_seconds), "shot_seconds": [_plain(s) for s in self.shot_seconds],
            "stops": self.stops, "gpu_minutes": _plain(self.gpu_minutes), "judge": self.judge,
        }  # fmt: skip
        if self.settings:
            meta["settings"] = self.settings
        return joined({**meta, **self.extra}, self.notes)


def aspect_of(said: Any) -> float | None:
    if isinstance(said, (int, float)) and not isinstance(said, bool) and said > 0:
        return float(said)
    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*", str(said)) and float(said) > 0:
        return float(said)
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[:x/]\s*(\d+(?:\.\d+)?)\s*", str(said))
    if found and float(found.group(2)) > 0:
        return float(found.group(1)) / float(found.group(2))
    return None


def read_project(text: str, path: str = "project.md") -> tuple[ProjectFile, list[Problem]]:
    parsed = split(text)
    shape = Shape(path, parsed)
    out = ProjectFile(notes=parsed.lead)
    out.title = shape.text_of("title")
    out.engine = shape.one_of("engine", ENGINES, "minimax-h3")
    said = parsed.meta.get("aspect", "16:9")
    ratio = aspect_of(said)
    if ratio is None:
        shape.fail(f"aspect is W:H (16:9) or a number, not {said!r}", shape.line_of("aspect"))
    else:
        out.aspect, out.aspect_said = ratio, str(said)
    out.target_seconds = shape.number("target_seconds", 60.0) or 60.0
    pair = parsed.meta.get("shot_seconds", [6, 10])
    if (
        isinstance(pair, list)
        and len(pair) == 2
        and all(isinstance(v, (int, float)) for v in pair)
        and 0 < pair[0] <= pair[1]
    ):
        out.shot_seconds = (float(pair[0]), float(pair[1]))
    else:
        shape.fail("shot_seconds is the shortest and the longest shot: [6, 10]", shape.line_of("shot_seconds"))
    out.stops = shape.one_of("stops", STOPS, "run")
    out.gpu_minutes = shape.number("gpu_minutes", 20.0) or 0.0
    out.judge = shape.flag("judge", True)
    settings = shape.mapping("settings")
    for tool, values in settings.items():
        if not isinstance(values, dict):
            shape.fail(f"settings.{tool} is a map of that tool's fields", shape.line_of("settings"))
    out.settings = {tool: dict(values) for tool, values in settings.items() if isinstance(values, dict)}
    out.extra = {k: v for k, v in parsed.meta.items() if k not in PROJECT_KEYS}
    shape.known(PROJECT_KEYS, ())
    return out, shape.problems


# --- *.plot.md -----------------------------------------------------------------------------------
PLOT_KEYS = ("title", "ambience", "seconds")


@dataclass
class PlotFile:
    title: str = ""
    ambience: str = ""
    seconds: float | None = None
    story: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        meta: dict[str, Any] = {"title": self.title, "ambience": self.ambience}
        if self.seconds is not None:
            meta["seconds"] = _plain(self.seconds)
        return joined({**meta, **self.extra}, self.story)


def read_plot(text: str, path: str) -> tuple[PlotFile, list[Problem]]:
    parsed = split(text)
    shape = Shape(path, parsed)
    story = parsed.lead
    for name, body in parsed.sections.items():  # a heading inside a story is part of it
        story += f"\n\n## {name}\n{body}"
    out = PlotFile(shape.text_of("title"), shape.text_of("ambience"), shape.number("seconds"), story.strip())
    out.extra = {k: v for k, v in parsed.meta.items() if k not in PLOT_KEYS}
    shape.known(PLOT_KEYS, tuple(parsed.sections))
    return out, shape.problems


# --- members -------------------------------------------------------------------------------------
MEMBER_KEYS = ("kind", "noun", "possessive", "find", "aliases", "voice", "delivery", "plate", "lights")
MEMBER_SECTIONS = ("traits", "appearance", "may change", "settled")
POSSESSIVES = ("his", "her", "its", "their")
TRAIT_COLUMNS = ("part", "phrase", "short", "name")


@dataclass
class MemberFile:
    kind: str = ""
    noun: str = ""
    possessive: str = "its"
    find: str = ""
    aliases: list[str] = field(default_factory=list)
    voice: str = ""
    delivery: str = ""
    plate: bool = False
    lights: list[str] = field(default_factory=list)
    traits: list[dict[str, str]] = field(default_factory=list)
    appearance: str = ""
    allowed: str = ""
    settled: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    extra_sections: list[tuple[str, str]] = field(default_factory=list)

    def text(self, folder_kind: str) -> str:
        meta: dict[str, Any] = {}
        if folder_kind == "character":
            meta["kind"] = self.kind or "person"
        if folder_kind != "style":
            meta |= {"noun": self.noun, "possessive": self.possessive, "find": self.find}
            if self.aliases:
                meta["aliases"] = list(self.aliases)
            if folder_kind == "character":
                meta |= {"voice": self.voice, "delivery": self.delivery}
            if folder_kind == "location" and self.lights:
                meta["lights"] = list(self.lights)
            meta["plate"] = self.plate
        if folder_kind == "style":
            return joined({**meta, **self.extra}, self.appearance, self.extra_sections)
        rows = ["| part | phrase | short | name |", "|---|---|---|---|"]
        rows += [f"| {' | '.join(_cell(t.get(c, '')) for c in TRAIT_COLUMNS)} |" for t in self.traits]
        sections = [
            ("Traits", "\n".join(rows) if self.traits else ""),
            ("Appearance", self.appearance),
            ("May change", self.allowed),
            ("Settled", "\n".join(f'- "{line}"' for line in self.settled)),
            *self.extra_sections,
        ]
        return joined({**meta, **self.extra}, "", sections)


def _cell(value: str) -> str:
    return " ".join(str(value).replace("|", "/").split())


def read_member(text: str, path: str, folder_kind: str) -> tuple[MemberFile, list[Problem]]:
    parsed = split(text)
    shape = Shape(path, parsed)
    out = MemberFile()
    if folder_kind == "character":
        out.kind = shape.one_of("kind", ("person", "animal"), "person")
    else:
        out.kind = {"location": "environment", "prop": "object", "style": "style"}[folder_kind]
    out.noun = shape.text_of("noun")
    out.possessive = shape.one_of("possessive", POSSESSIVES, "its" if out.kind != "person" else "his")
    out.find = shape.text_of("find")
    out.aliases = shape.words("aliases")
    out.voice, out.delivery = shape.text_of("voice"), shape.text_of("delivery")
    out.plate = shape.flag("plate", False)
    out.lights = shape.words("lights")
    out.extra = {k: v for k, v in parsed.meta.items() if k not in MEMBER_KEYS}
    if folder_kind == "style":
        out.appearance = parsed.lead
        for name, body in parsed.sections.items():
            out.appearance += f"\n\n## {name}\n{body}"
        out.appearance = out.appearance.strip()
        shape.known(MEMBER_KEYS, tuple(parsed.sections))
        return out, shape.problems
    if not out.noun:
        shape.fail("noun names what it is: lighthouse keeper, sheepdog, brass lamp", shape.line_of("noun"))
    traits = parsed.sections.get("traits", "")
    first = shape.section_line("traits")
    for offset, line in enumerate(traits.splitlines(), 1):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if (
            not line.strip().startswith("|")
            or set("".join(cells)) <= set("-: ")
            or [c.lower() for c in cells] == list(TRAIT_COLUMNS)
        ):
            continue
        if len(cells) != 4:
            shape.fail("a trait row is | part | phrase | short | name |", first + offset)
            continue
        out.traits.append(dict(zip(TRAIT_COLUMNS, cells, strict=True)))
    out.appearance = " ".join(parsed.sections.get("appearance", "").split())
    if out.appearance.startswith("(optional)"):
        out.appearance = ""
    out.allowed = parsed.sections.get("may change", "")
    for line in parsed.sections.get("settled", "").splitlines():
        found = re.match(r'\s*-\s*"(.*)"\s*$', line)
        if found:
            out.settled.append(found.group(1))
    out.extra_sections = [(n, b) for n, b in parsed.sections.items() if n not in MEMBER_SECTIONS]
    shape.known(MEMBER_KEYS, MEMBER_SECTIONS)
    return out, shape.problems


# --- looks ---------------------------------------------------------------------------------------
LOOK_KEYS = ("name", "from", "becomes", "kind", "garment")


@dataclass
class LookFile:
    name: str = ""
    source: str = ""  # "" the look the member has when this one starts | base | another look's stem
    becomes: str = ""
    kind: str = ""
    garment: str = ""
    words: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        meta = {"name": self.name, "from": self.source, "becomes": self.becomes, "kind": self.kind,
                "garment": self.garment}  # fmt: skip
        return joined({**meta, **self.extra}, self.words)


def read_look(text: str, path: str) -> tuple[LookFile, list[Problem]]:
    parsed = split(text)
    shape = Shape(path, parsed)
    out = LookFile(
        shape.text_of("name"), shape.text_of("from"), shape.text_of("becomes"), shape.text_of("kind"),
        shape.text_of("garment"), " ".join(parsed.lead.split()),
    )  # fmt: skip
    out.extra = {k: v for k, v in parsed.meta.items() if k not in LOOK_KEYS}
    if out.becomes and out.kind not in ("person", "animal", "object"):
        shape.fail(f"kind is person, animal or object when the look becomes something, not {out.kind!r}",
                   shape.line_of("kind"))  # fmt: skip
    shape.known(LOOK_KEYS, ())
    return out, shape.problems


# --- *.shot.md -----------------------------------------------------------------------------------
SHOT_KEYS = ("seconds", "cast", "camera", "toward", "opening", "cut", "scene", "landed", "looks", "seed")
SHOT_SECTIONS = ("purpose", "opening", "beats", "dialogue", "mouths", "summary", "sound", "closing", "change",
                 "note", "prompt")  # fmt: skip
OPENINGS = ("keyframe", "chain", "refs")
CUTS = ("", "back", "new")
BEAT = re.compile(r"^\s*(\d+)[.)]\s+(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s+([a-z]+)\s+\[([^\]]*)\]\s*:\s*(.*)$")
LINE = re.compile(r'^\s*-\s*([a-z][a-z_]*)\s+@\s*(\d+(?:\.\d+)?)\s+([^:]+?)\s*:\s*"(.*)"\s*$')


@dataclass
class BeatLine:
    start: float
    end: float
    phase: str
    who: list[str]
    text: str
    line: int = 0


@dataclass
class DialogueLine:
    who: str
    start: float
    language: str
    line: str
    at: int = 0


@dataclass
class ShotFile:
    seconds: float = 0.0
    cast: list[str] = field(default_factory=list)
    camera: str = "hold"
    toward: str = ""
    opening: str = "chain"
    cut: str = ""
    scene: str = ""
    landed: bool = True
    looks: dict[str, str] = field(default_factory=dict)
    seed: int | None = None
    purpose: str = ""
    opening_words: str = ""
    beats: list[BeatLine] = field(default_factory=list)
    dialogue: list[DialogueLine] = field(default_factory=list)
    mouths: list[str] = field(default_factory=list)
    summary: str = ""
    sound: str = ""
    closing: str = ""
    change: str = ""
    note: str = ""
    prompt: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    extra_sections: list[tuple[str, str]] = field(default_factory=list)

    def text(self) -> str:
        meta: dict[str, Any] = {
            "seconds": _plain(self.seconds), "cast": list(self.cast), "camera": self.camera, "toward": self.toward,
            "opening": self.opening, "cut": self.cut, "scene": self.scene, "landed": self.landed,
            "looks": dict(self.looks), "seed": self.seed,
        }  # fmt: skip
        beats = "\n".join(
            f"{i}. {_plain(b.start)}-{_plain(b.end)} {b.phase} [{', '.join(b.who)}]: {' '.join(b.text.split())}"
            for i, b in enumerate(self.beats, 1)
        )
        dialogue = "\n".join(f'- {d.who} @{_plain(d.start)} {d.language}: "{d.line}"' for d in self.dialogue)
        sections = [
            ("Purpose", self.purpose), ("Opening", self.opening_words), ("Beats", beats), ("Dialogue", dialogue),
            ("Mouths", "\n".join(f"- {m}" for m in self.mouths)), ("Summary", self.summary), ("Sound", self.sound),
            ("Closing", self.closing), ("Change", self.change), ("Note", self.note), ("Prompt", self.prompt),
            *self.extra_sections,
        ]  # fmt: skip
        return joined({**meta, **self.extra}, "", sections)


def read_shot(text: str, path: str) -> tuple[ShotFile, list[Problem]]:
    parsed = split(text)
    shape = Shape(path, parsed)
    out = ShotFile()
    out.seconds = shape.number("seconds", 0.0) or 0.0
    if out.seconds <= 0:
        shape.fail("seconds is how long the shot lasts, above 0", shape.line_of("seconds"))
    out.cast = shape.words("cast")
    out.camera = shape.text_of("camera", "hold")
    out.toward = shape.text_of("toward")
    out.opening = shape.one_of("opening", OPENINGS, "chain")
    out.cut = shape.one_of("cut", CUTS, "")
    out.scene = shape.text_of("scene")
    out.landed = shape.flag("landed", True)
    out.looks = {k: str(v) for k, v in shape.mapping("looks").items()}
    seed = parsed.meta.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        shape.fail("seed is a whole number, or null", shape.line_of("seed"))
    else:
        out.seed = seed
    out.extra = {k: v for k, v in parsed.meta.items() if k not in SHOT_KEYS}
    sections = parsed.sections

    def said(name: str) -> str:
        value = sections.get(name, "")
        return "" if value.startswith("(optional)") or value.startswith("(only ") else value

    out.purpose = " ".join(said("purpose").split())
    out.opening_words = " ".join(said("opening").split())
    out.summary = " ".join(said("summary").split())
    out.sound = " ".join(said("sound").split())
    out.closing = " ".join(said("closing").split())
    out.change = " ".join(said("change").split())
    out.note = " ".join(said("note").split())
    out.prompt = said("prompt").strip()
    first = shape.section_line("beats")
    current: BeatLine | None = None
    for offset, line in enumerate(sections.get("beats", "").splitlines(), 1):
        if not line.strip():
            continue
        found = BEAT.match(line)
        if found:
            current = BeatLine(float(found.group(2)), float(found.group(3)), found.group(4),
                               [w.strip() for w in found.group(5).split(",") if w.strip()], found.group(6).strip(),
                               first + offset)  # fmt: skip
            out.beats.append(current)
        elif current is not None and line[:1].isspace():
            current.text = f"{current.text} {line.strip()}"
        else:
            shape.fail("a beat is `N. start-end phase [who, …]: what happens`", first + offset, "beat")
    first = shape.section_line("dialogue")
    for offset, line in enumerate(sections.get("dialogue", "").splitlines(), 1):
        if not line.strip():
            continue
        found = LINE.match(line)
        if found:
            out.dialogue.append(DialogueLine(found.group(1), float(found.group(2)), found.group(3).strip(),
                                             found.group(4), first + offset))  # fmt: skip
        else:
            shape.fail('a line is `- who @start language: "the words"`', first + offset, "dialogue")
    for line in sections.get("mouths", "").splitlines():
        if line.strip().startswith("-"):
            out.mouths.append(line.strip()[1:].strip())
    out.extra_sections = [(n, b) for n, b in sections.items() if n not in SHOT_SECTIONS]
    shape.known(SHOT_KEYS, SHOT_SECTIONS)
    return out, shape.problems


def _plain(value: float) -> int | float:
    return int(value) if float(value).is_integer() else round(float(value), 3)


# --- data for the page's forms, through the same parsers and serialisers ------------------------------
FORMED = ("project", "plot", "character", "location", "prop", "style", "look", "shot")


def data_of(kind: str, text: str, path: str) -> dict[str, Any] | None:
    """A typed file as plain data, or None for a type with no form."""
    if kind == "project":
        return dataclasses.asdict(read_project(text, path)[0])
    if kind == "plot":
        return dataclasses.asdict(read_plot(text, path)[0])
    if kind in ("character", "location", "prop", "style"):
        return dataclasses.asdict(read_member(text, path, kind)[0])
    if kind == "look":
        return dataclasses.asdict(read_look(text, path)[0])
    if kind == "shot":
        return dataclasses.asdict(read_shot(text, path)[0])
    return None


def text_of(kind: str, data: dict[str, Any]) -> str:
    """The one way a form's data becomes a file's text."""
    if kind == "project":
        project = ProjectFile(**_fields(ProjectFile, data))
        project.shot_seconds = (float(project.shot_seconds[0]), float(project.shot_seconds[1]))
        return project.text()
    if kind == "plot":
        return PlotFile(**_fields(PlotFile, data)).text()
    if kind in ("character", "location", "prop", "style"):
        member = MemberFile(**_fields(MemberFile, data))
        member.extra_sections = [(str(n), str(b)) for n, b in member.extra_sections]
        return member.text(kind)
    if kind == "look":
        return LookFile(**_fields(LookFile, data)).text()
    if kind == "shot":
        shot = ShotFile(**_fields(ShotFile, data))
        shot.beats = [BeatLine(**_fields(BeatLine, b)) for b in data.get("beats", [])]
        shot.dialogue = [DialogueLine(**_fields(DialogueLine, d)) for d in data.get("dialogue", [])]
        shot.extra_sections = [(str(n), str(b)) for n, b in shot.extra_sections]
        return shot.text()
    raise ValueError(f"a {kind} file has no form: edit its source")


def _fields(cls: Any, data: dict[str, Any]) -> dict[str, Any]:
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in data.items() if k in names}
