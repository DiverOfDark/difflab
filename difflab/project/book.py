"""The planner's reads and writes on a project folder.

A file the planner writes is recorded under `drafted` with its hash. While the file still has that hash it is
the planner's to rewrite; once anyone edits it, it is pinned: the next draft reads it as given and keeps it."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from difflab import config, store
from difflab.core.settings import Settings
from difflab.models.minimax_h3.settings import VideoSettings
from difflab.project import files, formats, layout, ledger, load
from difflab.screenplay import compiler
from difflab.screenplay.rows import Rows
from difflab.tools import direct

FOLDER_OF = {"person": "characters", "animal": "characters", "object": "props", "environment": "locations"}
LABEL_OF = {"characters": "character", "locations": "location", "props": "prop"}


class FolderBook:
    def __init__(self, slug: str) -> None:
        self.slug = slug
        self.scope = f"project:{slug}"
        self.common = {"project": slug}
        self._last: load.Loaded | None = None

    # --- reading ---------------------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return layout.root(self.slug)

    def project(self) -> load.Project:
        return load.read(self.slug)

    def loaded(self) -> load.Loaded:
        self._last = load.rows(self.project())
        return self._last

    def rows(self) -> Rows:
        return self.loaded().rows

    def production(self) -> store.Production:
        rows = self.rows()
        project = self.project()
        photos, labels = self.photos()
        manifest = {
            **rows.production.manifest,
            "photos": photos,
            "labels": labels,
            "aspect": project.meta.aspect,
            "fit": "crop",
            "shortest": project.meta.shot_seconds[0],
            "target_seconds": project.meta.target_seconds,
        }
        return store.Production(
            id=0, slug=self.slug, title=project.meta.title or self.slug, story_kind="text",
            story=rows.production.story, manifest=manifest, created_at=0.0, updated_at=0.0, keep=False,
        )  # fmt: skip

    def photos(self) -> tuple[list[str], dict[str, dict[str, str]]]:
        """The photographs a draft reads, the first place's first, and who each was said to show by its folder."""
        project = self.project()
        labels: dict[str, dict[str, str]] = {}
        for member in project.cast:
            for photo in member.photos:
                labels[layout.output_relative(self.slug, photo)] = {
                    "kind": LABEL_OF[member.folder],
                    "entity": member.id,
                }
        for picture in sorted((self.root / "inbox").glob("*")) if (self.root / "inbox").is_dir() else []:
            if picture.is_file() and picture.suffix.lower() in layout.PICTURE:
                labels[layout.output_relative(self.slug, f"inbox/{picture.name}")] = {"kind": "", "entity": ""}
        kept = [p for p in project.notes.get("photos", []) if p in labels]
        fresh = [p for p in labels if p not in kept]
        fresh.sort(key=lambda p: (labels[p]["kind"] != "location", labels[p]["kind"] == "", p))
        return kept + fresh, labels

    def chapter(self, given: Any) -> store.Chapter:
        loaded = self._last or self.loaded()
        if str(given) not in loaded.chapter_ids:
            loaded = self.loaded()
        if str(given) not in loaded.chapter_ids:
            raise LookupError(f"no chapter {given!r}: a chapter is a plot/*.plot.md")
        return loaded.rows.chapter(loaded.chapter_ids[str(given)])

    def chapter_ref(self, chapter: store.Chapter) -> Any:
        return self.project().chapters[chapter.position].stem

    def run_owner(self, chapter: store.Chapter) -> tuple[int | None, str]:
        return None, f"project:{self.slug}:plan:{self.chapter_ref(chapter)}"

    def shot_key(self, chapter: store.Chapter, position: int) -> Any:
        return self.project().chapters[chapter.position].shots[position].path

    def settings(self, tool: str) -> Settings:
        return load.settings(self.project(), tool)

    def for_job(self, tool: str) -> dict[str, Any]:
        from difflab import tools

        if next(t for t in tools.TOOLS if t.name == tool).settings is None:
            return {}
        return self.settings(tool).data()

    def by_hand(self) -> tuple[list[store.Member], dict[str, Any]]:
        """The members whose file was written or edited by a person or the agent, and what was taken out by hand."""
        loaded = self.loaded()
        project = loaded.project
        pinned = {m.id for m in project.cast if m.path and not self.own(m.path)}
        detached = [
            [str(record.get("member")), str(record.get("photo")), str(record.get("role"))]
            for path, record in project.records.items()
            if record.get("tool") == "cut_crops" and record.get("drafted") and not (self.root / path).is_file()
        ]
        manifest = {"dropped": list(project.notes.get("dropped", [])), "detached": detached}
        return [m for m in loaded.rows.cast if m.slug in pinned], manifest

    # --- the drafted rule ------------------------------------------------------------------------
    def own(self, path: str) -> bool:
        """Whether the planner may write `path`: absent, or still the bytes it last put there."""
        target = layout.resolve(self.slug, path)
        if not target.exists():
            return True
        drafted = ledger.read(self.slug).get(path, {}).get("drafted")
        return bool(drafted) and drafted == files.sha(target)

    def write(self, path: str, text: str) -> bool:
        if not self.own(path):
            return False
        target = layout.resolve(self.slug, path)
        if target.is_file() and target.read_text() == text:
            return True
        files.atomic(target, text.encode())
        ledger.put(self.slug, path, drafted=files.sha(target))
        return True

    def place(self, path: str, source: Path, **record: Any) -> bool:
        """A picture the planner made, copied in; its record says where it came from."""
        if not self.own(path):
            return False
        target = layout.resolve(self.slug, path)
        files.atomic(target, source.read_bytes())
        sha = files.sha(target)
        ledger.put(self.slug, path, drafted=sha, **record, **({"sha": sha} if record.get("tool") else {}))
        return True

    def remove(self, path: str) -> bool:
        if not self.own(path) or not layout.resolve(self.slug, path).exists():
            return False
        layout.resolve(self.slug, path).unlink()
        ledger.drop(self.slug, path)
        return True

    def notes(self, **fields: Any) -> None:
        path = self.root / layout.HIDDEN / load.PLAN
        current = json.loads(path.read_text()) if path.is_file() else {}
        files.atomic(path, json.dumps({**current, **fields}, ensure_ascii=False, indent=1).encode())

    # --- writing ---------------------------------------------------------------------------------
    def style_words(self, path: str, look: str) -> None:
        for member in self.project().members:
            shown = any(layout.output_relative(self.slug, p) == path for p in member.photos)
            if member.style and member.path and not member.file.appearance and look and shown:
                member.file.appearance = look
                self.write(member.path, member.file.text("style"))

    def _member_path(self, member_id: str, kind: str) -> str:
        folder = FOLDER_OF[kind]
        return f"{folder}/{member_id}/{member_id}.{layout.FOLDERS[folder]}.md"

    def put_cast(
        self, members: dict[str, direct.Member], kept: set[str], last: bool, aliases: dict[str, str],
        unmatched: list[dict[str, Any]],
    ) -> None:  # fmt: skip
        project = self.project()
        for member in members.values():
            if member.id in kept:
                continue
            existing = project.member(member.id)
            path = (
                existing.path if existing is not None and existing.path else self._member_path(member.id, member.kind)
            )
            file = existing.file if existing is not None and existing.path else formats.MemberFile()
            file.kind, file.noun, file.possessive, file.find = member.kind, member.noun, member.possessive, member.find
            if aliases.get(member.id) and not file.aliases:
                file.aliases = [a.strip() for a in aliases[member.id].split(",") if a.strip()]
            self.write(path, file.text(layout.FOLDERS[path.split("/")[0]]))
        if last:
            for gone in project.cast:
                if gone.id not in members and gone.path and self.own(gone.path):
                    self.remove(gone.path)
                    folder = self.root / gone.folder / gone.id
                    if folder.is_dir() and not any(folder.rglob("*")):
                        shutil.rmtree(folder)
        self.notes(unmatched=unmatched)
        self._inbox(unmatched)

    def _inbox(self, unmatched: list[dict[str, Any]]) -> None:
        if not unmatched:
            return
        lines = ["# Photographs placed with no one", ""]
        for one in unmatched:
            shown = layout.relative(self.slug, config.OUTPUT_DIR / str(one["photo"])) if one.get("photo") else "?"
            lines.append(f"- {shown}: {one.get('about', '')} Likely: {one.get('likely') or 'no one cast'}.")
        files.write_made(self.slug, "inbox/index.md", "\n".join(lines) + "\n")

    def put_references(self, photos: list[str], cut: dict[str, Any], made: str) -> None:
        canvas = dict(cut["canvas"])
        project = self.project()
        drafted = {p: r for p, r in project.records.items() if r.get("tool") == "cut_crops" and r.get("drafted")}
        current = project.notes.get("canvas") == canvas and photos == project.notes.get("photos")
        if current and drafted and all(r.get("key") == made and (self.root / p).is_file() for p, r in drafted.items()):
            return
        for path in drafted:
            self.remove(path)
        counts: dict[tuple[str, str], int] = {}
        for order, crop in enumerate(cut["crops"]):
            member = project.member(str(crop["member"]))
            if member is None or member.style:
                continue
            role = str(crop["role"])
            counts[member.id, role] = counts.get((member.id, role), 0) + 1
            number = counts[member.id, role]
            path = f"{member.folder}/{member.id}/{role}{'' if number == 1 else number}.png"
            self.place(
                path, config.OUTPUT_DIR / str(crop["path"]), tool="cut_crops", state="made", by="planner",
                member=member.id, role=role, photo=photos[int(crop["photo"])], box=[int(v) for v in crop["box"]],
                shows=[str(m) for m in crop["shows"]], quality=float(crop["quality"]), order=order, key=made,
            )  # fmt: skip
        self.notes(
            photos=photos, canvas=canvas, seconds=float(cut["seconds"]), gaps=list(cut.get("gaps", [])),
            opening={"photo": photos[0], "box": list(cut["cut"]), "size": [canvas["width"], canvas["height"]]},
        )  # fmt: skip

    def plate_cut(self) -> None:
        """Every member with a crop cut from a photograph plates from then on, a place only where it shows someone;
        the plates themselves are `make`'s."""
        project = self.project()
        living = {m.id for m in project.cast if m.kind in ("person", "animal")}
        for member in project.cast:
            cut = [
                r for p, r in project.records.items()
                if r.get("tool") == "cut_crops" and r.get("member") == member.id and (self.root / p).is_file()
            ]  # fmt: skip
            if not cut or member.file.plate or not member.path:
                continue
            if member.kind == "environment" and not any(set(r.get("shows", [])) & living for r in cut):
                continue
            member.file.plate = True
            self.write(member.path, member.file.text(member.folder_kind))

    def put_cards(
        self, identities: dict[str, dict[str, Any]], conflicts: dict[str, Any], texts: dict[str, Any], pinned: set[str]
    ) -> None:
        project = self.project()
        for member in project.cast:
            if member.id not in identities or member.id in pinned or not member.path:
                continue
            identity = identities[member.id]
            member.file.traits = [{k: str(t[k]) for k in formats.TRAIT_COLUMNS} for t in identity.get("traits", [])]
            if member.kind == "environment":
                member.file.lights = [str(light) for light in identity.get("lights", [])]
            self.write(member.path, member.file.text(member.folder_kind))
            found = {"notes": list(conflicts.get(member.id, [])), "texts": list(texts.get(member.id, []))}
            self.conflicts(member, found)

    def conflicts(self, member: load.Member, found: dict[str, Any]) -> None:
        """The member's findings kept in the ledger and said in its `conflicts.md`, a settled one left out."""
        path = f"{member.folder}/{member.id}/conflicts.md"
        settled = set(member.file.settled)
        texts = [t for t in found.get("texts", []) if str(t.get("novel_says")) not in settled]
        notes = [n for n in found.get("notes", []) if str(n) not in settled]
        ledger.put(self.slug, path, findings={"notes": notes, "texts": texts})
        if not notes and not texts:
            target = self.root / path
            if target.is_file():
                target.unlink()
            return
        lines = [f"# Where {member.id}'s story and pictures disagree", ""]
        for note in notes:
            lines.append(f"- Between photographs: {note}")
        for text in texts:
            shows = text.get("reference_shows", "")
            lines += [
                f'- The story says "{text.get("novel_says", "")}"; the picture shows {shows}.',
                *(f'  - rewrite "{pair[0]}" as "{pair[1]}"' for pair in text.get("lines", []) if len(pair) == 2),
                f"  - or keep the story with the trait: {(text.get('novel_trait') or {}).get('phrase', '')}",
            ]
        files.write_made(self.slug, path, "\n".join(lines) + "\n")

    def put_opening(self, arrangement: str) -> None:
        self.notes(opening_arrangement=arrangement)

    def put_plan(
        self, chapter: store.Chapter, planned: compiler.Take, chunks: list[dict[str, Any]],
        changed: list[dict[str, Any]], video: VideoSettings, opening: str, idea: str,
    ) -> None:  # fmt: skip
        self.notes(seconds_planned=planned.seconds, tail=planned.tail, budget=planned.budget)

    def replan(self, chapter: store.Chapter, outputs: dict[str, Any], opening: str, idea: str) -> None:
        """The chapter's shot files and the looks they start, from the plan, a plan reused by key included."""
        project = self.project()
        entry = project.chapters[chapter.position]
        chunks = [dict(c) for c in outputs["chunks"]]
        changed = [dict(c) for c in outputs.get("looks", [{} for _ in chunks])]
        arrangement = str(project.notes.get("opening_arrangement") or "")
        existing = [shot.path for shot in entry.shots]
        names: dict[tuple[str, str], str] = {}  # (member, a look's name in this plan) -> its stem
        said: dict[str, tuple[str, str, str]] = {}
        earlier = (self._last or self.loaded()).casting_looks
        records = ledger.read(self.slug)
        for position, (plan, change) in enumerate(zip(chunks, changed, strict=False)):
            path = existing[position] if position < len(existing) else self._next_shot(entry.stem, existing)
            if path not in existing:
                existing.append(path)
            looks = self._looks(plan, change, names, said, earlier)
            if position == 0 or plan.get("cut") == "back":
                opens, landed = "keyframe", not plan.get("cut")
            elif plan.get("cut") == "new":
                opens, landed = "keyframe", False
            elif plan.get("keyframe"):
                opens, landed = "keyframe", True
            else:
                opens, landed = "chain", True
            words = arrangement if position == 0 else str(plan.get("opening") or "") if plan.get("cut") == "new" else ""
            shape = json.dumps([_bare(plan), looks, opens, landed, words], sort_keys=True)
            if records.get(path, {}).get("plan") == shape and self.own(path) and (self.root / path).is_file():
                pass  # the same beats: the prose written for them stays
            elif self.write(path, shot_text(plan, opens, landed, looks, words).text()):
                ledger.put(self.slug, path, plan=shape)
            if position == 0 and opening:
                self.place(path.removesuffix(".shot.md") + ".keyframe.png", config.OUTPUT_DIR / opening)
        for extra in existing[len(chunks) :]:
            if self.remove(extra):
                for sibling in (".keyframe.png", ".prompt.md"):
                    target = self.root / extra.removesuffix(".shot.md")
                    made = target.with_name(target.name + sibling)
                    if sibling == ".prompt.md" and made.is_file():
                        made.unlink()
                    elif made.is_file():
                        self.remove(layout.relative(self.slug, made))
        stories = {**project.notes.get("story", {}), entry.stem: list(outputs.get("story", []))}
        self.notes(story=stories)
        ambience = str(outputs.get("ambience") or "")
        if ambience and not entry.file.ambience:
            entry.file.ambience = ambience
            files.atomic(self.root / entry.path, entry.file.text().encode())

    def _next_shot(self, chapter: str, existing: list[str]) -> str:
        numbers = [int(layout.stem_of(p)) for p in existing if layout.stem_of(p).isdigit()]
        number = (max(numbers, default=0) // 10 + 1) * 10
        return f"shots/{chapter}/{number:03d}.shot.md"

    def _looks(
        self, plan: dict[str, Any], change: dict[str, Any], names: dict[tuple[str, str], str],
        said: dict[str, tuple[str, str, str]], earlier: dict[int, tuple[str, str]],
    ) -> dict[str, str]:  # fmt: skip
        """A shot's `looks`: the looks it starts, written as files, and the ones it returns to."""
        project = self.project()
        out: dict[str, str] = {}
        for slug, look in change.items():
            member = project.member(slug)
            if member is None or slug not in plan.get("cast", []):
                continue
            amend = " ".join(str(look.get("amend") or "").split())
            label = " ".join(str(look.get("label") or "").split())
            form = " ".join(str(look.get("form") or "").split())
            kind = str(look.get("form_kind") or "").strip() if form else ""
            start = str(look.get("parent") or "")
            if start.startswith("@"):
                source = names.get((slug, start[1:]), "")
            elif start.isdigit():
                source = earlier.get(int(start), (slug, ""))[1]
            else:
                source = start
            if amend and (amend, form, kind) == said.get(slug):
                amend = ""
            said[slug] = (amend, form, kind) if amend else said.get(slug, ("", "", ""))
            if not amend:
                if source:
                    out[slug] = source
                continue
            stem = re.sub(r"[^a-z0-9]+", "-", (label or amend).lower()).strip("-")[:40] or "look"
            taken = set(member.looks) | {s for (m, _), s in names.items() if m == slug}
            if stem in taken and (slug, label) not in names:
                count = 2
                while f"{stem}-{count}" in taken:
                    count += 1
                stem = f"{stem}-{count}"
            names[slug, label] = stem
            file = formats.LookFile(label or "changed", source, form, kind, "", amend)
            self.write(f"{member.folder}/{slug}/looks/{stem}.look.md", file.text())
            out[slug] = stem
        return out

    def put_voices(self, voices: dict[str, str]) -> None:
        for member in self.project().cast:
            if voices.get(member.id) and not member.file.voice and member.path and self.own(member.path):
                member.file.voice = str(voices[member.id])
                self.write(member.path, member.file.text(member.folder_kind))

    def put_prose(self, chapter: store.Chapter, position: int, plan: dict[str, Any]) -> None:
        entry = self.project().chapters[chapter.position].shots[position]
        if not self.own(entry.path):
            return
        file = entry.file
        for beat, said in zip(file.beats, plan.get("beats", []), strict=False):
            beat.text = str(said.get("prose") or said.get("action") or beat.text)
        file.summary, file.sound = str(plan.get("summary") or ""), str(plan.get("sounds") or "")
        shape = ledger.read(self.slug).get(entry.path, {}).get("plan")
        if self.write(entry.path, file.text()) and shape:
            ledger.put(self.slug, entry.path, plan=shape)

    def put_compiled(
        self, chapter: store.Chapter, position: int, compiled: compiler.Compiled, handed: list[str],
        problems: list[dict[str, Any]], made: str,
    ) -> None:  # fmt: skip
        return  # a project's prompts are compiled from its files whenever they are read

    def after_plan(self, chapter: store.Chapter) -> None:
        return  # looks are drawn by `make`

    def put_idea(self, story: str, changes: list[str], questions: list[str], feedback: str) -> None:
        """A round of the director's: one version of idea.md, kept with its feedback, changes and questions."""
        step = files.step_id("director")
        files.write_text(self.slug, layout.IDEA, story.strip() + "\n", step, "director")

        def keep(records: dict[str, dict[str, Any]]) -> None:
            record = records.setdefault(layout.IDEA, {})
            rounds = dict(record.get("rounds") or {})
            rounds[step] = {"feedback": feedback, "changes": changes, "questions": questions}
            record["rounds"] = rounds

        ledger.change(self.slug, keep)


def _bare(plan: dict[str, Any]) -> dict[str, Any]:
    from difflab.screenplay.book import bare

    return bare(plan)


def shot_text(plan: dict[str, Any], opens: str, landed: bool, looks: dict[str, str], words: str) -> formats.ShotFile:
    """A shot file from the planner's chunk: a beat's text is the writer's prose, or the planner's note until then."""
    return formats.ShotFile(
        seconds=float(plan.get("seconds") or 0.0),
        cast=[str(m) for m in plan.get("cast", [])],
        camera=str(plan.get("camera_move") or "hold"),
        toward=str(plan.get("camera_toward") or ""),
        opening=opens,
        cut=str(plan.get("cut") or ""),
        scene=str(plan.get("scene") or ""),
        landed=landed,
        looks=looks,
        purpose=str(plan.get("purpose") or ""),
        opening_words=words,
        beats=[
            formats.BeatLine(
                float(b["start"]),
                float(b["end"]),
                str(b["phase"]),
                [str(w) for w in b["who"]],
                " ".join(str(b.get("prose") or b.get("action") or "").split()),
            )
            for b in plan.get("beats", [])
        ],
        dialogue=[
            formats.DialogueLine(str(d["who"]), float(d["start"]), str(d["language"]), str(d["line"]))
            for d in plan.get("dialogue", [])
        ],
        mouths=[str(m) for m in plan.get("mouths", [])],
        summary=str(plan.get("summary") or ""),
        sound=str(plan.get("sounds") or ""),
        closing=str(plan.get("closing") or ""),
        change=str(plan.get("irreversible_change") or ""),
    )
