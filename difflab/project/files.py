from __future__ import annotations

import hashlib
import os
import threading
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
