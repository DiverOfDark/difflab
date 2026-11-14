"""The jobs only a project runs."""

from __future__ import annotations

from typing import Any

from difflab import config
from difflab.project import files, layout, ledger


def run_describe_inbox(inputs: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """What each unplaced photo shows and who it likely is, from the guesses and face rulings before it."""
    slug = str(inputs["project"])
    paths = [str(p) for p in inputs["paths"]]
    kinds, abouts = list(inputs.get("kinds") or []), list(inputs.get("abouts") or [])
    likely: dict[int, list[str]] = {}
    for ruled, (index, member) in zip(inputs.get("ruled") or [], inputs.get("pairs") or [], strict=False):
        if isinstance(ruled, dict) and ruled.get("same"):
            likely.setdefault(int(index), []).append(str(member))
    lines = ["# Photographs not placed yet", ""]
    found = []
    for index, path in enumerate(paths):
        shown = layout.relative(slug, config.OUTPUT_DIR / path)
        kind = str(kinds[index] if index < len(kinds) else "") or "?"
        about = " ".join(str(abouts[index] if index < len(abouts) else "").split())
        who = likely.get(index, [])
        ledger.put(slug, shown, guess={"kind": kind, "about": about, "likely": who})
        lines.append(f"- {shown} ({kind}): {about or 'not described'}" + (f" Likely {', '.join(who)}." if who else ""))
        found.append({"path": shown, "kind": kind, "about": about, "likely": who})
    files.write_made(slug, "inbox/index.md", "\n".join(lines) + "\n")
    return {"described": found}


PROJECT_RUNNERS = {"describe_inbox": run_describe_inbox}
