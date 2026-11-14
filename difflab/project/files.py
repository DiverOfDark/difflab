from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from difflab.project import layout

_hashes: dict[tuple[str, int, int], str] = {}
_sizes: dict[tuple[str, int, int], tuple[int, int]] = {}
_guard = threading.Lock()


def _stamp(path: Path) -> tuple[str, int, int]:
    found = path.stat()
    return str(path), found.st_size, found.st_mtime_ns


def sha(path: Path) -> str:
    """The file's sha256, cached by path, size and mtime."""
    stamp = _stamp(path)
    with _guard:
        if stamp in _hashes:
            return _hashes[stamp]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    with _guard:
        _hashes[stamp] = digest.hexdigest()
    return _hashes[stamp]


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def picture_size(path: Path) -> tuple[int, int]:
    stamp = _stamp(path)
    with _guard:
        if stamp in _sizes:
            return _sizes[stamp]
    with Image.open(path) as image:
        size = (int(image.width), int(image.height))
    with _guard:
        _sizes[stamp] = size
    return size


@dataclass(frozen=True)
class Node:
    path: str
    folder: bool
    size: int
    mtime: float

    @property
    def type(self) -> str:
        return "folder" if self.folder else layout.type_of(self.path)


def walk(slug: str) -> list[Node]:
    """Every file and folder of the project but `.difflab/`, sorted as a path list sorts."""
    base = layout.root(slug)
    out: list[Node] = []
    for directory, folders, names in os.walk(base):
        folders[:] = sorted(f for f in folders if f != layout.HIDDEN and not f.startswith(".tmp"))
        here = Path(directory)
        for folder in folders:
            out.append(Node((here / folder).relative_to(base).as_posix(), True, 0, 0.0))
        for name in sorted(names):
            if name.startswith(".") and name != ".gitkeep":
                continue
            found = (here / name).stat()
            out.append(Node((here / name).relative_to(base).as_posix(), False, found.st_size, found.st_mtime))
    return sorted(out, key=lambda node: node.path)


def version(slug: str) -> str:
    """Changes whenever any file, the ledger included, is written, renamed or removed, by anyone: the page
    polls it, and an editor or a copy outside difflab moves it as a write through difflab does."""
    base = layout.root(slug)
    digest = hashlib.sha256()
    for directory, folders, names in os.walk(base):
        folders[:] = sorted(f for f in folders if f not in ("history", "trash"))
        for name in sorted(names):
            path = Path(directory) / name
            try:
                found = path.stat()
            except FileNotFoundError:
                continue
            digest.update(f"{path.relative_to(base)}\0{found.st_size}\0{found.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:16]


def read_text(slug: str, path: str) -> str:
    return layout.resolve(slug, path).read_text()


def exists(slug: str, path: str) -> bool:
    return layout.resolve(slug, path, hidden=True).exists()


def write_made(slug: str, path: str, text: str) -> bool:
    """A file only the engine writes, replaced only when its text moved; True when it was."""
    target = layout.resolve(slug, path)
    if target.is_file() and target.read_text() == text:
        return False
    atomic(target, text.encode())
    return True


def atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".tmp.{target.name}.{os.getpid()}.{threading.get_ident()}")
    temporary.write_bytes(data)
    temporary.replace(target)


def info(slug: str, path: str) -> dict[str, Any]:
    target = layout.resolve(slug, path)
    found = target.stat()
    return {"path": path, "size": found.st_size, "mtime": found.st_mtime, "type": layout.type_of(path)}


# --- writes by a person or the agent, each kept in a history step ---------------------------------------
HISTORY, TRASH = "history", "trash"


class Changed(ValueError):  # noqa: N818 - said as what happened to the file
    """The file is not the one the writer read: read it again."""


def step_id(by: str) -> str:
    return f"{time.time_ns():020d}-{by}"


def _step(slug: str, step: str, by: str, note: str = "") -> Path:
    folder = layout.root(slug) / layout.HIDDEN / HISTORY / step
    meta = folder / "STEP.json"
    if not meta.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps({"by": by, "at": time.time(), "note": note, "files": []}))
    return folder


def _touched(folder: Path, path: str, how: str, extra: str = "") -> bool:
    """Notes `path` in the step once; True the first time, when its old bytes are to be kept."""
    meta = json.loads((folder / "STEP.json").read_text())
    if any(entry["path"] == path for entry in meta["files"]):
        return False
    meta["files"].append({"path": path, "how": how, **({"to": extra} if extra else {})})
    (folder / "STEP.json").write_text(json.dumps(meta))
    return True


def write_text(slug: str, path: str, text: str, step: str, by: str, base: str | None = None) -> str:
    """A text file written whole, its old bytes kept in the step; refused when `base` is not its sha now."""
    target = layout.resolve(slug, path)
    if layout.made_text(path):
        raise layout.OutsideProject(f"{path} is written by the engine from the files it is made of: edit those")
    if target.suffix.lower() in (*layout.PICTURE, *layout.CLIP, *layout.SOUND):
        raise layout.OutsideProject(f"{path} is media: upload it, or make it")
    now = target.read_text() if target.is_file() else None
    if base is not None and ((now is None and base) or (now is not None and text_sha(now) != base)):
        raise Changed(f"{path} changed since it was read: read it again")
    if now == text:
        return text_sha(text)
    folder = _step(slug, step, by)
    if _touched(folder, path, "created" if now is None else "written") and now is not None:
        kept = folder / "files" / path
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(now)
    atomic(target, text.encode())
    return text_sha(text)


def write_bytes(slug: str, path: str, data: bytes, step: str, by: str) -> None:
    """Media put in by a person or the agent; what it replaces goes to the trash, never into history."""
    target = layout.resolve(slug, path)
    folder = _step(slug, step, by)
    if target.exists():
        _trash(slug, path, step)
        _touched(folder, path, "replaced")
    else:
        _touched(folder, path, "created")
    atomic(target, data)


def _trash(slug: str, path: str, step: str) -> Path:
    source = layout.resolve(slug, path)
    kept = layout.root(slug) / layout.HIDDEN / TRASH / step / path
    kept.parent.mkdir(parents=True, exist_ok=True)
    source.replace(kept)
    return kept


def delete(slug: str, path: str, step: str, by: str) -> None:
    from difflab.project import ledger

    target = layout.resolve(slug, path)
    if not target.exists():
        raise FileNotFoundError(f"no {path}")
    _touched(_step(slug, step, by), path, "deleted")
    _trash(slug, path, step)
    ledger.change(
        slug, lambda records: [records.pop(p) for p in list(records) if p == path or p.startswith(path + "/")]
    )


def move(slug: str, source: str, destination: str, step: str, by: str) -> None:
    from difflab.project import ledger

    start, end = layout.resolve(slug, source), layout.resolve(slug, destination)
    if not start.exists():
        raise FileNotFoundError(f"no {source}")
    if end.exists():
        raise FileExistsError(f"{destination} exists: delete or move it first")
    _touched(_step(slug, step, by), source, "moved", destination)
    end.parent.mkdir(parents=True, exist_ok=True)
    start.replace(end)
    ledger.moved(slug, source, destination)


def history(slug: str, path: str = "") -> list[dict[str, Any]]:
    """Every step, newest first, or every step that touched `path`."""
    base = layout.root(slug) / layout.HIDDEN / HISTORY
    out = []
    for folder in sorted(base.iterdir(), reverse=True) if base.is_dir() else []:
        meta_path = folder / "STEP.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        if path and not any(e["path"] == path or e.get("to") == path for e in meta["files"]):
            continue
        out.append({"step": folder.name, **meta})
    return out


def version_of(slug: str, step: str, path: str) -> str | None:
    """The text `path` had before `step` changed it."""
    kept = layout.root(slug) / layout.HIDDEN / HISTORY / step / "files" / path
    return kept.read_text() if kept.is_file() else None


def undo(slug: str, step: str, path: str = "") -> list[str]:
    """The step and every later step touching the same files put back, newest first: or, with `path`, only that
    file as it was before the step. Returns the files restored."""
    steps = history(slug)
    names = [s["step"] for s in steps]
    if step not in names:
        raise LookupError(f"no step {step!r}")
    chosen = steps[names.index(step)]
    paths = {path} if path else {e["path"] for e in chosen["files"]} | {e.get("to", "") for e in chosen["files"]}
    paths.discard("")
    later = [
        s for s in steps if s["step"] >= step and any(e["path"] in paths or e.get("to") in paths for e in s["files"])
    ]
    restored: list[str] = []
    for one in later:  # newest first
        folder = layout.root(slug) / layout.HIDDEN / HISTORY / one["step"]
        for entry in reversed(one["files"]):
            name = entry["path"]
            if path and path not in (name, entry.get("to")):
                continue
            target = layout.resolve(slug, name)
            if entry["how"] == "written":
                atomic(target, (folder / "files" / name).read_bytes())
            elif entry["how"] == "created" and target.exists():
                _trash(slug, name, step_id("undo"))
            elif entry["how"] in ("deleted", "replaced"):
                kept = layout.root(slug) / layout.HIDDEN / TRASH / one["step"] / name
                if kept.exists():
                    if target.exists():
                        _trash(slug, name, step_id("undo"))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    kept.replace(target)
            elif entry["how"] == "moved":
                moved = layout.resolve(slug, entry["to"])
                if moved.exists() and not target.exists():
                    moved.replace(target)
            restored.append(name)
        if not path:
            shutil.rmtree(folder)
    return restored
