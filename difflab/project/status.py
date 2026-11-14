"""The digest the agent and the page read: what the folder holds, what is wrong with it, what is left."""

from __future__ import annotations

from collections import Counter
from typing import Any

from difflab.project import compile as compiling
from difflab.project import lint as linting
from difflab.project import load


def checked(slug: str) -> tuple[load.Loaded, linting.Linted, dict[str, compiling.Caption]]:
    """The project loaded, linted and compiled, its prompt files brought up to date."""
    loaded = load.rows(load.read(slug))
    linted = linting.lint(loaded)
    captions = compiling.captions(loaded, linted)
    return loaded, linted, captions


def status(slug: str, path: str = "") -> dict[str, Any]:
    loaded, linted, captions = checked(slug)
    project = loaded.project
    problems = [p for p in linted.problems if not path or p.path == path or p.path.startswith(path.rstrip("/") + "/")]
    counted = Counter(p.severity for p in problems)
    return {
        "slug": slug,
        "title": project.meta.title,
        "engine": project.meta.engine,
        "chapters": [
            {
                "stem": c.stem,
                "title": c.file.title,
                "shots": len(c.shots),
                "seconds": sum(s.file.seconds for s in c.shots),
            }
            for c in project.chapters
        ],
        "members": len(project.cast),
        "shots": len(project.shots()),
        "compiled": len(captions),
        "errors": counted.get("error", 0),
        "warnings": counted.get("warning", 0),
        "problems": [p.data() for p in problems],
    }


def counts(slug: str) -> dict[str, int]:
    """Per path, how many lint problems it has: the tree's badges."""
    _, linted, _ = checked(slug)
    return dict(Counter(p.path for p in linted.problems))
