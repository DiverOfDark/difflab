"""The project agent's tools: each a function of the project and its arguments, answering in text and media.

A call that queues work answers `Follow`, and is answered again once its run settles (`after`). A call that
needs the person answers `Ask` with what it would do and cost. Every write of a reply is one history step."""

from __future__ import annotations

import io
import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from difflab import config, store
from difflab.project import build, files, layout, ledger, load
from difflab.project import draft as drafting
from difflab.project import status as status_module

GUIDES = Path(__file__).parent / "guides"
FIND_MOST = 50
SHEET_MOST = 12


@dataclass
class Answer:
    text: str
    media: list[str] = field(default_factory=list)


@dataclass
class Follow:
    run: str
    text: str
    after: dict[str, Any]


class Ask(Exception):  # noqa: N818 - said as what the call does
    """The call waits for the person; its message says what it would do and cost."""


def _schema(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


_PATH = {"type": "string", "description": "relative to the project folder"}
_PATHS = {"type": "array", "items": {"type": "string"}, "description": "paths relative to the project folder"}
TOOLS: list[dict[str, Any]] = [
    {"name": "tree", "description": "The project folder as lines: each shot folded to one line with its keyframe, "
     "prompt and clip states, each member with its pictures.",
     "parameters": _schema({"path": _PATH, "depth": {"type": "integer"}})},
    {"name": "read", "description": "A text file with line numbers. Pictures and clips are `look`'s.",
     "parameters": _schema({"path": _PATH, "from": {"type": "integer"}, "to": {"type": "integer"}}, ("path",))},
    {"name": "write", "description": "Create or replace a text file whole. Answers with its lint problems, what it "
     "broke elsewhere, and what went stale with the cost of making it again.",
     "parameters": _schema({"path": _PATH, "content": {"type": "string"}}, ("path", "content"))},
    {"name": "edit", "description": "Replace `old` with `new` in a text file; `old` occurs once unless `all`. "
     "Answers as write does.",
     "parameters": _schema({"path": _PATH, "old": {"type": "string"}, "new": {"type": "string"},
                            "all": {"type": "boolean"}}, ("path", "old", "new"))},
    {"name": "move", "description": "Rename a file or a folder; what was made there follows it.",
     "parameters": _schema({"from": _PATH, "to": _PATH}, ("from", "to"))},
    {"name": "delete", "description": "Move a file or folder to the trash. The person allows it first.",
     "parameters": _schema({"path": _PATH}, ("path",))},
    {"name": "find", "description": "Lines of the project's text files that contain `query`, as path:line: text.",
     "parameters": _schema({"query": {"type": "string"}, "path": _PATH}, ("query",))},
    {"name": "look", "description": "Pictures and clips shown to you; `sheet` lays up to 12 pictures on one "
     "numbered sheet. A clip is shown as frames.",
     "parameters": _schema({"paths": _PATHS, "sheet": {"type": "boolean"}}, ("paths",))},
    {"name": "listen", "description": "A clip's or a sound's speech as timed text: you cannot hear, this is how "
     "dialogue is checked.", "parameters": _schema({"path": _PATH}, ("path",))},
    {"name": "status", "description": "The worklist: lint errors, stops, what is missing, stale or flagged with "
     "estimates, live runs, what is left to render.", "parameters": _schema({"path": _PATH})},
    {"name": "make", "description": "Make what the paths name: a picture, keyframe or clip, a member folder (its "
     "pictures), a chapter or the project root with `what`. `fresh` asks for a new seed.",
     "parameters": _schema({"paths": _PATHS, "what": {"type": "string", "enum": ["pictures", "clips", "film"]},
                            "fresh": {"type": "boolean"}}, ("paths",))},
    {"name": "draft", "description": "The planner's first draft as files: `idea` rewrites idea.md, `bible` the cast, "
     "references and cards, `shots` a chapter's shots (every chapter's without `chapter`). Edited files are kept.",
     "parameters": _schema({"what": {"type": "string", "enum": ["idea", "bible", "shots"]},
                            "chapter": {"type": "string", "description": "a plot file's stem: 01-arrival"},
                            "feedback": {"type": "string"}, "fresh": {"type": "boolean"}}, ("what",))},
    {"name": "check", "description": "The planner's rulings, asked of the VLM: a chapter's plan (its plot or shots "
     "folder), or a member or member folder against the story. Answers with problems.",
     "parameters": _schema({"path": _PATH}, ("path",))},
    {"name": "describe", "description": "What each unplaced photo shows and who it likely is, into inbox/index.md.",
     "parameters": _schema({"path": _PATH})},
    {"name": "approve", "description": "Approve made pictures or clips as the agent.",
     "parameters": _schema({"paths": _PATHS}, ("paths",))},
    {"name": "cut_reference", "description": "Find a member in a photo and cut its face, body, view, object or "
     "environment crop into the member's folder.",
     "parameters": _schema({"photo": _PATH, "member": {"type": "string"},
                            "role": {"type": "string", "enum": ["face", "body", "view", "object", "environment"]},
                            "save_to": _PATH}, ("photo", "member", "role"))},
    {"name": "guide", "description": "A guideline for editing a kind of file, or the workflow. No topic lists them.",
     "parameters": _schema({"topic": {"type": "string"}})},
]  # fmt: skip
NAMES = {tool["name"] for tool in TOOLS}
SAVED = ("make_picture", "make_clip", "fetch_image")  # today's tools, with `save_to` into the project


def offered() -> list[dict[str, Any]]:
    """The project tools, then today's picture, clip, web and run tools with `save_to`: a fixed order, so the disk
    cache keeps matching the system prompt they are part of."""
    from difflab.api import mcp, web

    out = list(TOOLS)
    for tool in [*mcp.TOOLS, *web.TOOLS]:
        if tool["name"] not in ("make_picture", "make_clip", "fetch_image", "search_images", "search_web", "run",
                                "cancel_run"):  # fmt: skip
            continue
        schema = dict(tool["inputSchema"])
        properties = {k: v for k, v in schema.get("properties", {}).items() if k != "confirm"}
        if tool["name"] in SAVED:
            properties["save_to"] = {
                "type": "string",
                "description": "where in the project to keep it; inbox/ unless given",
            }
        out.append({"name": tool["name"], "description": tool["description"],
                    "parameters": {**schema, "properties": properties}})  # fmt: skip
    return out


# --- what a chat has read, and the step its reply writes into --------------------------------------
def _chat_file(slug: str, chat: int) -> Path:
    return layout.root(slug) / layout.HIDDEN / "chats" / f"{chat}.json"


def _memory(slug: str, chat: int) -> dict[str, Any]:
    path = _chat_file(slug, chat)
    return json.loads(path.read_text()) if path.is_file() else {"read": {}, "steps": {}, "guides": []}


def _remember(slug: str, chat: int, memory: dict[str, Any]) -> None:
    files.atomic(_chat_file(slug, chat), json.dumps(memory).encode())


def step_of(slug: str, chat: int, reply: int) -> str:
    """The history step one reply's writes go into."""
    memory = _memory(slug, chat)
    if str(reply) not in memory["steps"]:
        memory["steps"][str(reply)] = files.step_id(f"reply{reply}")
        _remember(slug, chat, memory)
    return str(memory["steps"][str(reply)])


def _seen(slug: str, chat: int, path: str, text: str) -> None:
    memory = _memory(slug, chat)
    memory["read"][path] = files.text_sha(text)
    _remember(slug, chat, memory)


# --- calling ------------------------------------------------------------------------------------------
def call(slug: str, chat: int, reply: int, name: str, given: dict[str, Any], allowed: bool) -> Answer | Follow:
    if name == "tree":
        return Answer(tree(slug, str(given.get("path") or ""), int(given.get("depth") or 4)))
    if name == "read":
        return _read(slug, chat, str(given["path"]), given.get("from"), given.get("to"))
    if name == "write":
        return _write(slug, chat, reply, str(given["path"]), str(given["content"]))
    if name == "edit":
        return _edit(
            slug, chat, reply, str(given["path"]), str(given["old"]), str(given["new"]), bool(given.get("all"))
        )
    if name == "move":
        files.move(slug, str(given["from"]), str(given["to"]), step_of(slug, chat, reply), "agent")
        return Answer(f"moved {given['from']} to {given['to']}")
    if name == "delete":
        if not allowed:
            raise Ask(f"delete {given['path']} (it goes to the trash, and Undo brings it back)")
        files.delete(slug, str(given["path"]), step_of(slug, chat, reply), "agent")
        return Answer(f"{given['path']} is in the trash")
    if name == "find":
        return Answer(find(slug, str(given["query"]), str(given.get("path") or "")))
    if name == "look":
        return _look(slug, [str(p) for p in given.get("paths") or []], bool(given.get("sheet")))
    if name == "status":
        return Answer(worklist(slug, str(given.get("path") or "")))
    if name == "listen":
        path = str(given["path"])
        if layout.type_of(path) not in ("clip", "sound") or not layout.resolve(slug, path).is_file():
            raise ValueError(f"{path} is not a clip or a sound in the project")
        project = load.read(slug)
        settings = load.settings(project, "transcribe").data()
        with store.connect() as connection, store.transaction(connection):
            run_id = store.next_run_id(connection, datetime.now().strftime("%Y-%m-%d-%H%M%S"))
            store.add_run(connection, run_id, title=f"{project.meta.title or slug} · listen {path}", asked_by="agent",
                          scope=f"project:{slug}:listen", spec={"project": slug}, project=slug)  # fmt: skip
            store.add_job(connection, run_id, "transcribe", {"path": layout.output_relative(slug, path)},
                          label=f"listen {path}", settings=settings)  # fmt: skip
        return Follow(run_id, f"listening to {path}", {"kind": "listen", "path": path})
    if name == "make":
        return _make(slug, given, allowed)
    if name == "draft":
        return _draft(slug, given)
    if name == "check":
        return _queued(slug, "check_project", {"path": str(given["path"])}, f"check {given['path']}", "check")
    if name == "describe":
        run = build.describe(slug, str(given.get("path") or "inbox"), asked_by="agent")
        return Follow(run, "describing the photos", {"kind": "describe", "path": str(given.get("path") or "inbox")})
    if name == "approve":
        done = build.approve(slug, [str(p) for p in given.get("paths") or []], by="agent")
        return Answer(f"approved: {', '.join(done) or 'nothing (a given file needs no approval)'}")
    if name == "cut_reference":
        inputs = {k: given[k] for k in ("photo", "member", "role", "save_to") if given.get(k)}
        photo = str(inputs["photo"])
        inputs["photo"] = (
            photo if photo.startswith(("projects/", "assets/", "blobs/")) else layout.output_relative(slug, photo)
        )
        inputs["step"] = step_of(slug, chat, reply)
        return _queued(slug, "cut_reference", inputs, f"cut {given['member']} · {given['role']}", "cut")
    if name == "guide":
        return Answer(guide_once(slug, chat, str(given.get("topic") or "")))
    raise LookupError(f"no project tool {name!r}")


def _queued(slug: str, tool: str, inputs: dict[str, Any], label: str, kind: str) -> Follow:
    project = load.read(slug)
    settings = load.settings(project, "guess_reference").data()
    with store.connect() as connection, store.transaction(connection):
        run_id = store.next_run_id(connection, datetime.now().strftime("%Y-%m-%d-%H%M%S"))
        store.add_run(connection, run_id, title=f"{project.meta.title or slug} · {label}", asked_by="agent",
                      scope=f"project:{slug}:{kind}", spec={"project": slug}, project=slug)  # fmt: skip
        store.add_job(connection, run_id, tool, {"project": slug, **inputs}, label=label, settings=settings)
    return Follow(run_id, f"queued: {label}", {"kind": kind, **inputs})


def after(slug: str, spec: dict[str, Any], run: dict[str, Any]) -> Answer:
    """What a followed call answers once its run has settled."""
    kind = spec.get("kind")
    if kind == "make":
        records = ledger.read(slug)
        lines, media = [], []
        for path in spec.get("paths", []):
            record = records.get(path) or {}
            verdict = record.get("verdict") or {}
            said = f"{path}: {record.get('state', 'missing')}"
            if verdict.get("score") is not None:
                said += f", {float(verdict['score']):.2f} against {float(verdict.get('gate') or 0):.2f}"
            if verdict.get("issues"):
                said += f" ({'; '.join(str(i) for i in verdict['issues'])})"
            lines.append(said)
            if (layout.root(slug) / path).is_file():
                media.append(layout.output_relative(slug, path))
        return Answer("\n".join(lines) or "nothing was made", media if len(media) <= 6 else [])
    if kind == "draft":
        return Answer(_drafted(slug, spec))
    if kind == "describe":
        index = layout.resolve(slug, f"{spec['path'].rstrip('/')}/index.md")
        return Answer(index.read_text() if index.is_file() else f"the run {run['status']}: {run.get('error', '')}")
    outputs = _outputs(run)
    if kind == "check":
        found = outputs.get("problems", outputs.get("conflicts", []))
        if not found:
            return Answer("clean: the rulings found nothing")
        return Answer("\n".join(f"{p.get('path')}:{p.get('line', '')} {p.get('message') or p.get('novel_says')}"
                                for p in found))  # fmt: skip
    if kind == "listen":
        segments = outputs.get("segments") or []
        if not segments:
            return Answer(f"nothing heard in {spec.get('path')}")
        return Answer("\n".join(f"{float(a):5.1f}-{float(b):5.1f} s: {t}" for a, b, t in segments))
    if kind == "cut":
        return Answer(str(outputs.get("said") or f"the run {run['status']}"),
                      [layout.output_relative(slug, outputs["path"])] if outputs.get("path") else [])  # fmt: skip
    if kind == "saved":
        return _save(slug, run, str(spec.get("save_to") or ""))
    return Answer(json.dumps(run, default=str)[:2000])


def _outputs(run: dict[str, Any]) -> dict[str, Any]:
    with store.connect() as connection:
        jobs = store.jobs_of(connection, str(run["id"]))
    return dict(jobs[-1].outputs) if jobs else {}


def photos_of(slug: str, given: list[str]) -> list[str]:
    """Photos named by their path in the project, as the picture and clip tools take them: relative to output/."""
    out = []
    for path in given:
        inside = path.strip().lstrip("/")
        if not inside.startswith(("projects/", "assets/", "blobs/", "images/", "videos/")) and \
                layout.resolve(slug, inside).is_file():  # fmt: skip
            out.append(layout.output_relative(slug, inside))
        else:
            out.append(path)
    return out


def refuse_save(slug: str, save_to: str) -> None:
    """A picture is never kept as the keyframe of a shot that opens on the shot before it: nothing would read it."""
    if not save_to.endswith(".keyframe.png"):
        return
    shot = layout.resolve(slug, save_to.removesuffix(".keyframe.png") + ".shot.md")
    if shot.is_file() and re.search(r"^opening:\s*(chain|refs)\s*$", shot.read_text(), re.M):
        raise ValueError(f"{save_to} would be ignored: that shot opens on the one before it (opening: chain). "
                         "Change its opening to keyframe first, if a drawn first frame is what it needs")  # fmt: skip


def _save(slug: str, run: dict[str, Any], save_to: str) -> Answer:
    """The newest picture or clip a run made or fetched, kept in the project: at `save_to`, or in inbox/."""
    made = [a["path"] for a in run.get("artifacts", []) if a.get("kind") in ("image", "video")]
    if not made:
        return Answer(f"the run {run.get('status')} with nothing to keep")
    source = config.OUTPUT_DIR / made[-1]
    target = save_to or f"inbox/{source.name}"
    destination = layout.resolve(slug, target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return Answer(f"kept as {target}", [layout.output_relative(slug, target)])


# --- the tools ------------------------------------------------------------------------------------
def tree(slug: str, path: str = "", depth: int = 4) -> str:
    states = {p: t["state"] for p, t in status_module.made(slug)["targets"].items()}
    nodes = files.walk(slug)
    present = {n.path for n in nodes}
    shot = re.compile(r"^(.*/)?(\d+)\.(shot\.md|keyframe\.png|prompt\.md|clip\.mp4|review\.md)$")
    lines, shown = [], set()
    for node in nodes:
        if path and not (node.path == path or node.path.startswith(path.rstrip("/") + "/")):
            continue
        level = node.path.count("/")
        if level >= depth:
            continue
        found = shot.match(node.path)
        if found:
            base = f"{found.group(1) or ''}{found.group(2)}"
            if base in shown:
                continue
            shown.add(base)
            parts = []
            for suffix, said in ((".keyframe.png", "keyframe"), (".prompt.md", "prompt"), (".clip.mp4", "clip")):
                made_text = suffix == ".prompt.md" and base + suffix in present
                state = states.get(base + suffix) or (
                    "made" if made_text else "given" if base + suffix in present else ""
                )
                parts.append(f"{said} {state or '-'}")
            lines.append(f"{'  ' * level}{found.group(2)}.shot.md  [{', '.join(parts)}]")
            continue
        state = states.get(node.path, "")
        lines.append(f"{'  ' * level}{node.path.rsplit('/', 1)[-1]}{'/' if node.folder else ''}"
                     f"{f'  [{state}]' if state and state != 'given' else ''}")  # fmt: skip
    for target, state in states.items():
        if target not in present and (not path or target.startswith(path)):
            lines.append(f"(to make) {target}  [{state}]")
    return "\n".join(lines) or "the folder is empty"


def _read(slug: str, chat: int, path: str, start: Any, end: Any) -> Answer:
    target = layout.resolve(slug, path)
    if not target.is_file():
        raise LookupError(f"no file {path}: tree or find first")
    if layout.type_of(path) in ("picture", "clip", "sound", "file"):
        raise ValueError(f"{path} is media: look at it")
    text = target.read_text()
    _seen(slug, chat, path, text)
    lines = text.split("\n")
    first = max(1, int(start or 1))
    last = min(len(lines), int(end or len(lines)))
    return Answer("\n".join(f"{n:4}| {lines[n - 1]}" for n in range(first, last + 1)))


def _guarded(slug: str, chat: int, path: str) -> None:
    target = layout.resolve(slug, path)
    if not target.is_file():
        return
    seen = _memory(slug, chat)["read"].get(path)
    if seen != files.text_sha(target.read_text()):
        raise ValueError(f"{path} changed since you read it, or you never read it: read it again")


def _write(slug: str, chat: int, reply: int, path: str, content: str) -> Answer:
    if "</parameter>" in content:
        raise ValueError("the content holds the literal text </parameter>, which a call cannot carry: leave it out")
    _guarded(slug, chat, path)
    before = _snapshot(slug)
    files.write_text(slug, path, content, step_of(slug, chat, reply), "agent")
    _seen(slug, chat, path, content)
    return _effects(slug, chat, path, before)


def _edit(slug: str, chat: int, reply: int, path: str, old: str, new: str, every: bool) -> Answer:
    target = layout.resolve(slug, path)
    if not target.is_file():
        raise LookupError(f"no file {path}")
    _guarded(slug, chat, path)
    text = target.read_text()
    count = text.count(old)
    if not count:
        raise ValueError(f"`old` is not in {path}: read it again and copy the text exactly")
    if count > 1 and not every:
        raise ValueError(f"`old` occurs {count} times in {path}: give more of it, or set all")
    return _write(slug, chat, reply, path, text.replace(old, new) if every else text.replace(old, new, 1))


def _snapshot(slug: str) -> tuple[dict[str, str], set[tuple[str, str]]]:
    plan = build.planned(slug)
    assert plan.linted is not None
    states = {p: t.state for p, t in plan.targets.items()}
    errors = {(p.path, p.message) for p in plan.linted.errors()}
    return states, errors


def _effects(slug: str, chat: int, path: str, before: tuple[dict[str, str], set[tuple[str, str]]]) -> Answer:
    """A write's answer: its own problems, what it broke elsewhere, and what went stale with the cost."""
    plan = build.planned(slug)
    assert plan.linted is not None
    states, errors = before
    own = plan.linted.of(path)
    broken = [p for p in plan.linted.errors() if p.path != path and (p.path, p.message) not in errors]
    moved = [t for p, t in plan.targets.items() if t.state != states.get(p) and t.state in ("stale", "missing")]
    lines = [f"wrote {path}"]
    lines += [f"{path}:{p.line} {p.severity} [{p.code}] {p.message}" for p in own] or ["lint: clean"]
    lines += [f"broke {p.path}:{p.line} [{p.code}] {p.message}" for p in broken]
    if moved:
        minutes = round(build.estimate(moved) / 60, 1)
        lines.append(f"stale now ({minutes} min to make again): {', '.join(t.path for t in moved)}")
    memory = _memory(slug, chat)
    kind = layout.type_of(path)
    if any(p.severity == "error" for p in own) and kind in GUIDE_OF and GUIDE_OF[kind] not in memory["guides"]:
        memory["guides"].append(GUIDE_OF[kind])
        _remember(slug, chat, memory)
        lines += ["", f"The {GUIDE_OF[kind]} guide, since this file fails its lint:", guide(GUIDE_OF[kind])]
    return Answer("\n".join(lines))


GUIDE_OF = {"shot": "shot", "look": "look", "plot": "plot", "character": "character", "location": "location",
            "prop": "prop", "style": "style"}  # fmt: skip


def find(slug: str, query: str, path: str = "") -> str:
    if not query.strip():
        raise ValueError("an empty query")
    found = []
    for node in files.walk(slug):
        if node.folder or not node.path.endswith((".md", ".txt")):
            continue
        if path and not node.path.startswith(path.rstrip("/")):
            continue
        for number, line in enumerate(layout.resolve(slug, node.path).read_text().split("\n"), 1):
            if query.lower() in line.lower():
                found.append(f"{node.path}:{number}: {line.strip()[:200]}")
                if len(found) >= FIND_MOST:
                    return "\n".join([*found, f"(the first {FIND_MOST}; narrow the query or the path)"])
    return "\n".join(found) or f"nothing contains {query!r}"


def _look(slug: str, paths: list[str], sheet: bool) -> Answer:
    if not paths:
        raise ValueError("paths to look at")
    shown = []
    for path in paths:
        target = layout.resolve(slug, path)
        if not target.is_file():
            raise LookupError(f"no file {path}")
        if layout.type_of(path) not in ("picture", "clip"):
            raise ValueError(f"{path} is not a picture or a clip: read it")
        shown.append(path)
    if not sheet:
        return Answer(", ".join(shown), [layout.output_relative(slug, p) for p in shown])
    from difflab.api import assets, web

    pictures = [p for p in shown if layout.type_of(p) == "picture"][:SHEET_MOST]
    thumbs: list[Image.Image | None] = []
    for path in pictures:
        with Image.open(layout.resolve(slug, path)) as image:
            small = image.convert("RGB")
        small.thumbnail((web.CELL, web.CELL))
        thumbs.append(small)
    out = io.BytesIO()
    web._sheet(thumbs).save(out, "JPEG", quality=88)
    stored = assets.store(out.getvalue(), "sheet.jpg")["path"]
    return Answer("\n".join(f"{n}. {p}" for n, p in enumerate(pictures, 1)), [stored])


def worklist(slug: str, path: str = "") -> str:
    found = status_module.status(slug, path)
    made = status_module.made(slug)
    project = load.read(slug)
    lines = [f"{found['title']} · {found['engine']} · {found['shots']} shots in {len(found['chapters'])} chapters"]
    errors = [p for p in found["problems"] if p["severity"] == "error"]
    lines.append(f"lint: {len(errors)} errors, {found['warnings']} warnings")
    lines += [f"  {p['path']}:{p['line']} [{p['code']}] {p['message']}" for p in errors[:20]]
    left = [t for t in made["left"] if not path or t["path"].startswith(path.rstrip("/"))]
    by_state: dict[str, list[str]] = {}
    for target in left:
        by_state.setdefault(target["state"], []).append(
            target["path"] + (f" (waits: {target['blocked']})" if target["blocked"] else "")
        )
    for state, paths in by_state.items():
        lines.append(f"{state} ({len(paths)}): {', '.join(paths[:30])}")
    lines.append(f"render: about {made['render_minutes']} min of clips left")
    stops = "Run has been pressed" if made["run"] else "the person's Run is still to come: clips wait for it"
    lines.append(f"stops: {project.meta.stops}; {stops}; fixes under {project.meta.gpu_minutes:g} min run unasked")
    live = drafting.runs(slug)
    lines += [f"running: {r['title']} {r['done']}/{r['total']} {r['now']}" for r in live] or ["nothing queued"]
    return "\n".join(lines)


def _make(slug: str, given: dict[str, Any], allowed: bool) -> Follow | Answer:
    if allowed:
        from difflab.project.book import FolderBook

        FolderBook(slug).notes(run=True)  # allowing the agent's first render is the person's Run
    try:
        made = build.make(slug, [str(p) for p in given.get("paths") or [""]], given.get("what") or None,
                          bool(given.get("fresh")), "agent", allowed)  # fmt: skip
    except build.Stop as stop:
        if stop.waits in ("bible", "keyframes"):
            return Answer(f"Nothing was queued: {stop}. Tell the person it waits for them, and stop.")
        raise Ask(f"{stop}. Allow it?") from None
    if not made.runs:
        return Answer("nothing to make: everything asked for is made and current" +
                      (f"; waiting: {'; '.join(made.waiting)}" if made.waiting else ""))  # fmt: skip
    said = f"queued {len(made.queued)} ({round(made.seconds / 60, 1)} min): {', '.join(made.queued)}"
    said += f"; waiting: {'; '.join(made.waiting)}" if made.waiting else ""
    return Follow(made.runs[-1], said, {"kind": "make", "paths": made.queued})


def _draft(slug: str, given: dict[str, Any]) -> Follow:
    before = {p: r.get("drafted") for p, r in ledger.read(slug).items() if r.get("drafted")}
    runs = drafting.draft(slug, str(given["what"]), given.get("chapter") or None, str(given.get("feedback") or ""),
                          bool(given.get("fresh")), "agent")  # fmt: skip
    return Follow(
        runs[-1], f"drafting in {len(runs)} run(s)", {"kind": "draft", "before": before, "what": given["what"]}
    )


def _drafted(slug: str, spec: dict[str, Any]) -> str:
    records = ledger.read(slug)
    before = spec.get("before") or {}
    written = sorted(p for p, r in records.items() if r.get("drafted") and r.get("drafted") != before.get(p)
                     and not p.endswith(".png"))  # fmt: skip
    project = load.read(slug)
    kept = sorted(
        p for p, r in records.items()
        if r.get("drafted") and project.file(p).is_file() and files.sha(project.file(p)) != r.get("drafted")
    )  # fmt: skip
    _, linted, _ = status_module.checked(slug)
    lines = [f"wrote {len(written)}: {', '.join(written) or 'nothing new'}"]
    if kept:
        lines.append(f"kept because they were edited: {', '.join(kept)}")
    errors = linted.errors()
    lines.append(f"lint: {len(errors)} errors" if errors else "lint: clean")
    lines += [f"  {p.path}:{p.line} [{p.code}] {p.message}" for p in errors[:20]]
    return "\n".join(lines)


def guide_once(slug: str, chat: int, topic: str) -> str:
    """A guide not yet given in this chat; one already given is said to be above, so a chat cannot loop on them."""
    memory = _memory(slug, chat)
    wanted = topic.strip().lower().removesuffix(".md")
    if wanted and wanted in memory["guides"]:
        return f"The {wanted} guide is already above in this chat: use it, and go on with the task."
    if wanted:
        memory["guides"].append(wanted)
        _remember(slug, chat, memory)
    return guide(topic)


def guide(topic: str) -> str:
    topics = sorted(p.stem for p in GUIDES.glob("*.md"))
    if not topic.strip():
        return "Guides: " + ", ".join(topics)
    wanted = topic.strip().lower().removesuffix(".md")
    if wanted not in topics:
        return f"No guide {topic!r}. Guides: {', '.join(topics)}"
    return (GUIDES / f"{wanted}.md").read_text()


def context(slug: str, chat: int, open_path: str = "", selection: str = "", first: bool = False) -> str:
    """What the agent needs to know about now, put in front of the person's message."""
    memory = _memory(slug, chat)
    since = float(memory.get("replied_at") or 0)
    changed = sorted({e["path"] for step in files.history(slug) if step["by"] == "person" and step["at"] > since
                      for e in step["files"]})  # fmt: skip
    live = drafting.runs(slug)
    made = status_module.made(slug)
    waiting = "Run" if not made["run"] and any(t["kind"] == "clip" for t in made["left"]) else ""
    parts = [f"project {slug}"]
    if open_path:
        parts.append(f"open: {open_path}" + (f" (selected: {selection[:300]})" if selection.strip() else ""))
    if changed:
        parts.append(f"changed by the person since your last reply: {', '.join(changed[:12])}")
    if live:
        parts.append(f"on the card: {live[0]['title']} {live[0]['now']}".strip())
    if waiting:
        parts.append(f"waiting for the person: {waiting}")
    block = f"[{' · '.join(parts)}]"
    if first:
        notes = layout.root(slug) / layout.NOTES
        said = notes.read_text()[:2000] if notes.is_file() else ""
        block += f"\n\nNOTES.md:\n{said.strip() or '(empty)'}"
    return block


def replied(slug: str, chat: int, at: float) -> None:
    memory = _memory(slug, chat)
    memory["replied_at"] = at
    _remember(slug, chat, memory)
