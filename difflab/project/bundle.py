"""A project as one zip, and a zip as a new project. An archive is untrusted: nothing in it is run, and every
entry is checked before anything is written."""

from __future__ import annotations

import io
import shutil
import stat
import uuid
import zipfile
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import BinaryIO

from difflab.project import layout, ledger
from difflab.project import load as loading

MEDIA = ("all", "pictures", "none")
KNOWN = ("project.md", "NOTES.md", "REPORT.md", "idea.md", "plot", "characters", "locations", "props", "style",
         "shots", "film", "inbox", layout.HIDDEN)  # fmt: skip
MOST_ENTRIES = 20_000
MOST_BYTES = 40 * 1024**3  # a long film's clips and their 4K finish


def entries(slug: str, media: str = "all", history: bool = False) -> list[str]:
    if media not in MEDIA:
        raise ValueError(f"media is one of {', '.join(MEDIA)}")
    root = layout.root(slug)
    project = loading.read(slug)
    out = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        name = path.relative_to(root).as_posix()
        parts = name.split("/")
        hidden = parts[0] == layout.HIDDEN and len(parts) > 1 and parts[1] in ("trash", "chats", "history")
        if hidden and not (history and parts[1] == "history"):
            continue
        if name.split("/")[-1].startswith(".tmp."):
            continue
        kind = layout.type_of(name)
        if media == "pictures" and (kind in ("clip", "sound") or parts[0] == "film"):
            continue
        kept = "/photos/" in name or parts[0] == "inbox" or project.given(name)
        if media == "none" and kind in ("picture", "clip", "sound", "file") and not kept:
            continue
        out.append(name)
    return out


def export(slug: str, media: str = "all", history: bool = False) -> Iterator[bytes]:
    """The zip, written as it is read: a project's clips may be gigabytes."""
    names = entries(slug, media, history)
    root = layout.root(slug)
    buffer = _Spool()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in names:
            compress = (
                zipfile.ZIP_DEFLATED if layout.type_of(name) not in ("picture", "clip", "sound") else zipfile.ZIP_STORED
            )
            archive.write(root / name, f"{slug}/{name}", compress_type=compress)
            yield buffer.take()
    yield buffer.take()


class _Spool(io.RawIOBase):
    """A write-only stream whose bytes are taken as they arrive."""

    def __init__(self) -> None:
        self.held = bytearray()
        self.at = 0

    def writable(self) -> bool:
        return True

    def write(self, data: bytes) -> int:  # type: ignore[override]
        self.held += data
        self.at += len(data)
        return len(data)

    def tell(self) -> int:
        return self.at

    def take(self) -> bytes:
        out, self.held = bytes(self.held), bytearray()
        return out


def import_zip(data: BinaryIO) -> str:
    """A new project from an archive, under its title's slug, numbered when taken. Refused whole on any bad entry."""
    from difflab.api.projects import slug_for

    try:
        archive = zipfile.ZipFile(data)
    except zipfile.BadZipFile as error:
        raise ValueError(f"not a zip: {error}") from None
    listed = archive.infolist()
    if len(listed) > MOST_ENTRIES:
        raise ValueError(f"{len(listed)} entries: at most {MOST_ENTRIES}")
    if sum(item.file_size for item in listed) > MOST_BYTES:
        raise ValueError("it unpacks to more than 40 GB")
    for item in listed:
        name = item.filename
        if name.startswith("/") or "\\" in name or ".." in PurePosixPath(name).parts:
            raise ValueError(f"{name!r} leaves the project: refused")
        if stat.S_ISLNK(item.external_attr >> 16):
            raise ValueError(f"{name!r} is a symbolic link: refused")
    prefix = _prefix(listed)
    wanted = []
    for item in listed:
        name = item.filename
        inner = name[len(prefix) :] if prefix else name
        if item.is_dir() or not inner:
            continue
        if inner.split("/")[0] not in KNOWN:
            raise ValueError(f"{name!r} is not a project's: the folder holds {', '.join(KNOWN)}")
        wanted.append((item, inner))
    if not any(inner == layout.PROJECT for _, inner in wanted):
        raise ValueError("no project.md in the archive")
    title = ""
    for item, inner in wanted:
        if inner == layout.PROJECT:
            from difflab.project import formats

            title = formats.read_project(archive.read(item).decode())[0].title
    slug = slug_for(title or "imported")
    layout.ROOT.mkdir(parents=True, exist_ok=True)
    temporary = layout.ROOT / f".tmp-import-{uuid.uuid4().hex[:8]}"
    try:
        for item, inner in wanted:
            target = (temporary / inner).resolve()
            if not target.is_relative_to(temporary.resolve()):
                raise ValueError(f"{item.filename!r} leaves the project: refused")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out)
        temporary.rename(layout.ROOT / slug)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    # A record whose file did not come with it says nothing true.
    root = layout.root(slug)
    ledger.change(slug, lambda records: [records.pop(p) for p in list(records) if not (root / p).exists()])
    return slug


def _prefix(listed: list[zipfile.ZipInfo]) -> str:
    """The one folder every entry is under, as an export writes it, or ''."""
    tops = {item.filename.split("/")[0] for item in listed}
    if len(tops) == 1:
        top = next(iter(tops))
        if top not in KNOWN and all("/" in item.filename for item in listed):
            return f"{top}/"
    return ""
