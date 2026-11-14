"""`.difflab/made.json`: per project path, what the engine made there and what was said of it.

A record's `sha` is the bytes the engine put at the path. A file whose bytes are not those is the
person's or the agent's, and the engine leaves it alone: that is what makes a file `given`."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Callable
from typing import Any

from difflab.project import layout

NAME = "made.json"
_locks: dict[str, threading.RLock] = {}
_guard = threading.Lock()


def lock(slug: str) -> threading.RLock:
    with _guard:
        return _locks.setdefault(slug, threading.RLock())


def _path(slug: str) -> Any:
    return layout.root(slug) / layout.HIDDEN / NAME


def read(slug: str) -> dict[str, dict[str, Any]]:
    path = _path(slug)
    try:
        loaded = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}
    return {str(k): dict(v) for k, v in loaded.items()} if isinstance(loaded, dict) else {}


def write(slug: str, records: dict[str, dict[str, Any]]) -> None:
    path = _path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".made.", suffix=".json")
    with os.fdopen(handle, "w") as out:
        json.dump(records, out, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(temporary, path)  # noqa: PTH105 - mkstemp hands back a str


def change(slug: str, how: Callable[[dict[str, dict[str, Any]]], Any]) -> Any:
    """`how` edits the records in place under the project's lock; what it returns is returned."""
    with lock(slug):
        records = read(slug)
        answer = how(records)
        write(slug, records)
        return answer


def put(slug: str, path: str, **fields: Any) -> dict[str, Any]:
    def edit(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
        records[path] = {**records.get(path, {}), **fields}
        return records[path]

    result: dict[str, Any] = change(slug, edit)
    return result


def drop(slug: str, path: str) -> None:
    change(slug, lambda records: records.pop(path, None))


def moved(slug: str, before: str, after: str) -> None:
    """A file or a folder renamed: every record under `before` follows it."""

    def edit(records: dict[str, dict[str, Any]]) -> None:
        for path in [p for p in records if p == before or p.startswith(before.rstrip("/") + "/")]:
            records[after + path[len(before) :]] = records.pop(path)

    change(slug, edit)
