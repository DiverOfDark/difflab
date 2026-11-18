"""Making a project's targets: what a `make` queues, what a finished job leaves in the folder, and the verdicts.

The verdicts are `screenplay.made`'s, ported onto the ledger: a picture below the gate is drawn again on a new seed
told the judge's fixes until its retries are spent, then the best take is put back and flagged; a clip the same, up
to `CLIP_TAKES`, from the prompt the judge rewrote; with clip retry off a flagged clip pauses its run so the shots
after it are not built on it. A person's approval is never overruled."""

from __future__ import annotations

import os
import random
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from difflab import config, store
from difflab.core.settings import JudgeSettings
from difflab.project import files, layout, ledger, load
from difflab.project import status as status_module
from difflab.project import targets as made_targets
from difflab.project.targets import From, Plan, Target
from difflab.screenplay import config as knobs
from difflab.screenplay import timings

WHAT = ("pictures", "clips", "film", "final")
PICTURES = ("reference", "plate", "look", "keyframe")
DELIVERS = {"draw_reference": "frame", "draw_look": "frame", "plate_ref": "frame", "compose_keyframe": "frame",
            "render_shot": "chunk", "master": "video", "film": "video"}  # fmt: skip
JUDGED = "Fix:"  # where a keyframe's note turns from the person's words to the judge's


class Stop(Exception):  # noqa: N818 - said as what the make does
    """A make that waits for the person: `waits` says for what, and the estimate it would cost."""

    def __init__(self, waits: str, message: str, seconds: float) -> None:
        super().__init__(message)
        self.waits, self.seconds = waits, seconds


@dataclass
class Made:
    runs: list[str] = field(default_factory=list)
    jobs: int = 0
    seconds: float = 0.0
    queued: list[str] = field(default_factory=list)
    waiting: list[str] = field(default_factory=list)  # targets left out, each with why

    def data(self) -> dict[str, Any]:
        return {"runs": self.runs, "jobs": self.jobs, "seconds": round(self.seconds), "queued": self.queued,
                "waiting": self.waiting, "minutes": round(self.seconds / 60, 1)}  # fmt: skip


def planned(slug: str) -> Plan:
    loaded, linted, captions = status_module.checked(slug)
    found = made_targets.plan(loaded, linted, captions)
    made_targets.states(found)
    return found


# --- choosing ----------------------------------------------------------------------------------------
def expand(plan: Plan, paths: list[str], what: str | None) -> list[Target]:
    """A target is itself; a member folder its pictures; a chapter (its plot or its shots folder) or the project
    root what `what` names of it; a shot file its keyframe or its clip."""
    project = plan.loaded.project
    out: dict[str, Target] = {}
    kinds = {"pictures": PICTURES, "clips": ("clip",), "film": ("clip", "chapter", "film"),
             "final": ("final",)}.get(what or "", ())  # fmt: skip
    for given in paths or [""]:
        path = "" if given.strip() in (".", "./") else given.strip().strip("/")
        if path in plan.targets:
            out[path] = plan.targets[path]
            continue
        chapter = _chapter_of(project, path)
        if path.endswith(".shot.md"):
            base = path.removesuffix(".shot.md")
            for suffix in (".keyframe.png",) if what == "pictures" else (".clip.mp4",):
                if base + suffix in plan.targets:
                    out[base + suffix] = plan.targets[base + suffix]
            continue
        member = next((m for m in project.members if path == f"{m.folder}/{m.id}" or path == m.path), None)
        if member is not None:
            out |= {t.path: t for t in plan.targets.values() if t.member == member.id and t.kind in PICTURES}
            continue
        if path in layout.FOLDERS:
            out |= {t.path: t for t in plan.targets.values() if t.path.startswith(path + "/") and t.kind in PICTURES}
            continue
        if path in ("", "shots", "film") or chapter is not None:
            if not kinds:
                raise ValueError(f"make {path or 'the project'}: say what of it, one of {', '.join(WHAT)}")
            for target in plan.targets.values():
                if target.kind not in kinds:
                    continue
                shown = target.member and target.kind in PICTURES and chapter and _shown_in(plan, target, chapter)
                if chapter is None or target.chapter == chapter or shown:
                    out[target.path] = target
            continue
        if path.split("/")[0] in layout.FOLDERS:
            folder, name = path.split("/")[0], path.split("/")[-1]
            raise LookupError(
                f"{path} is no member yet: write its {name}.{layout.FOLDERS[folder]}.md first, then make it"
            )
        raise LookupError(f"nothing is made at {path!r}: a target, a member folder, a chapter, or the project")
    return list(out.values())


def _chapter_of(project: load.Project, path: str) -> str | None:
    for chapter in project.chapters:
        if path in (chapter.path, f"shots/{chapter.stem}", f"film/{chapter.stem}.mp4"):
            return chapter.stem
    return None


def _shown_in(plan: Plan, target: Target, chapter: str) -> bool:
    entry = next(c for c in plan.loaded.project.chapters if c.stem == chapter)
    return any(target.member in shot.file.cast for shot in entry.shots)


# --- estimating ------------------------------------------------------------------------------------
def estimate(targets: list[Target]) -> float:
    with store.connect() as connection:
        measured = timings.measured(connection)
    seconds = 0.0
    for target in targets:
        for job in target.jobs:
            known = measured.get(job.tool) or {"seconds": 30.0}
            if job.tool == "render_shot" and known.get("per_second"):
                seconds += float(known["per_second"]) * target.seconds
            else:
                seconds += float(known.get("seconds") or 0.0)
    return seconds


# --- making ------------------------------------------------------------------------------------------
def make(
    slug: str, paths: list[str], what: str | None = None, fresh: bool = False, asked_by: str = "person",
    allowed: bool = False,
) -> Made:  # fmt: skip
    """Queue what `paths` name. A closed stop raises `Stop` unless `allowed`; nothing is queued then."""
    if what is not None and what not in WHAT:
        raise ValueError(f"what is one of {', '.join(WHAT)}, not {what!r}")
    if what == "final":
        raise ValueError(
            "the 4K finish is not made from a project yet: assemble the film, then finish it on the Render page"
        )
    plan = planned(slug)
    project = plan.loaded.project
    asked = expand(plan, paths, what)
    if not asked:
        raise ValueError("nothing to make there")
    linted = plan.linted
    assert linted is not None
    read = {t.shot for t in asked if t.shot} | {m.path for m in project.members if any(t.member == m.id for t in asked)}
    for chapter in {t.chapter for t in asked if t.chapter}:
        entry = next(c for c in project.chapters if c.stem == chapter)
        read |= {s.path for s in entry.shots} | {entry.path}
    errors = [p for p in linted.errors() if p.path in read]
    if errors:
        first = errors[0]
        raise ValueError(f"{first.path}:{first.line}: {first.message} (and {len(errors) - 1} more)" if len(errors) > 1
                         else f"{first.path}:{first.line}: {first.message}")  # fmt: skip
    made = Made()
    chosen: list[Target] = []
    for target in asked:
        if target.blocked and target.kind != "keyframe":
            made.waiting.append(f"{target.path}: {target.blocked}")
            continue
        if fresh or target.state not in made_targets.CURRENT:
            chosen.append(target)
    # Clips: every shot of the chapter up to the last one asked for. The runner finds what is already made by its
    # key in milliseconds; a chained shot's key is only known once the shot before has rendered.
    wanted_chapters = {t.chapter for t in asked if t.kind in ("clip", "chapter")}
    for chapter in wanted_chapters:
        entry = next(c for c in project.chapters if c.stem == chapter)
        asked_here = [t for t in asked if t.chapter == chapter and t.kind in ("clip", "chapter")]
        last = max((i for i, s in enumerate(entry.shots) for t in asked_here
                    if t.path == f"{s.base}.clip.mp4" or t.kind == "chapter"), default=-1)  # fmt: skip
        needed = [
            plan.targets[f"{s.base}.clip.mp4"] for s in entry.shots[: last + 1] if f"{s.base}.clip.mp4" in plan.targets
        ]
        if any(t in chosen for t in needed) or any(t.kind == "chapter" and t in chosen for t in asked_here):
            for target in needed:
                if target not in chosen:
                    chosen.append(target)
        for target in needed:
            if target.blocked:
                raise ValueError(f"{target.shot}: {target.blocked}")
        for shot in entry.shots[: last + 1]:
            frame = plan.targets.get(f"{shot.base}.keyframe.png")
            if frame is not None and frame.state not in made_targets.CURRENT and frame not in chosen:
                chosen.append(frame)
    keyframes = [t for t in chosen if t.kind == "keyframe"]
    for target in keyframes:
        if target.blocked:
            chosen.remove(target)
            made.waiting.append(f"{target.path}: {target.blocked}")
            if any(t.kind == "clip" and t.chapter == target.chapter for t in chosen):
                raise ValueError(f"{target.path} waits: {target.blocked}. Make the pictures it shows first")
    if not chosen:
        if made.waiting:
            raise ValueError("nothing to make yet: " + "; ".join(made.waiting))
        made.queued = []
        return made
    seconds = estimate(chosen)
    _stops(plan, chosen, fresh, seconds, allowed)
    made.seconds = seconds
    _queue(plan, chosen, made, asked_by, fresh)
    return made


def _stops(plan: Plan, chosen: list[Target], fresh: bool, seconds: float, allowed: bool) -> None:
    project = plan.loaded.project
    if allowed:
        return
    clips = [t for t in chosen if t.kind == "clip"]
    run_once = bool(project.notes.get("run"))
    if clips and not run_once:
        raise Stop("run", f"{len(clips)} clips wait for the person's Run ({round(seconds / 60)} min on the card)",
                   seconds)  # fmt: skip
    if clips and (fresh or seconds / 60 > project.meta.gpu_minutes):
        said = ", ".join(layout.stem_of(t.shot) for t in clips[:12])
        raise Stop("allow", f"remaking {len(clips)} clips ({said}) costs about {round(seconds / 60)} min, over "
                   f"the {project.meta.gpu_minutes:g} min a fix may take unasked", seconds)  # fmt: skip
    if project.meta.stops == "all":
        records = project.records
        if clips:
            keyframes = [t for t in plan.of("keyframe") if t.chapter in {c.chapter for c in clips}]
            waiting = [
                t.path for t in keyframes if t.state != "given" and (records.get(t.path) or {}).get("by") != "person"
            ]
            if waiting:
                raise Stop(
                    "keyframes", f"the keyframes wait for the person's approval: {', '.join(waiting[:6])}", seconds
                )
        if any(t.kind == "keyframe" for t in chosen):
            pictures = [t for t in plan.targets.values() if t.kind in ("reference", "plate", "look")]
            waiting = [
                t.path for t in pictures if t.state != "given" and (records.get(t.path) or {}).get("by") != "person"
            ]
            if waiting:
                raise Stop("bible", f"the bible waits for the person's approval: {', '.join(waiting[:6])}", seconds)


def _order(target: Target) -> tuple[int, str, str]:
    """Pictures before clips; clips in film order, so each is queued before the one that continues it."""
    rank = {"reference": 0, "plate": 1, "look": 2, "keyframe": 3, "clip": 4, "chapter": 5, "film": 6}[target.kind]
    return rank, target.chapter, target.shot or target.path


def _ordered(chosen: list[Target]) -> list[Target]:
    """`_order`, with each target after the chosen ones it reads: a look drawn from another look sorts by its name,
    and "soaked" before the "yellow" it starts from was refused as not made."""
    by_path = {t.path: t for t in chosen}
    out: list[Target] = []
    placed: set[str] = set()

    def place(target: Target) -> None:
        if target.path in placed:
            return
        placed.add(target.path)
        for read in target.reads:
            if read in by_path:
                place(by_path[read])
        out.append(target)

    for target in sorted(chosen, key=_order):
        place(target)
    return out


def _queue(plan: Plan, chosen: list[Target], made: Made, asked_by: str, fresh: bool) -> None:
    project = plan.loaded.project
    slug = project.slug
    title = project.meta.title or slug
    by_path = {t.path: t for t in chosen}
    queued: dict[tuple[str, int], int] = {}  # (target, step) -> job id

    def resolve(value: Any) -> Any:
        if isinstance(value, From):
            makers = [j for j in plan.targets[value.target].jobs if j.tool != "judge"]
            index = value.step if value.step >= 0 else len(makers) - 1
            if (value.target, index) in queued:
                return {"from_job": queued[value.target, index], "output": value.output}
            return _made_output(project, value)
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        return value

    groups: dict[str, list[Target]] = {}
    for target in _ordered(chosen):
        group = "pictures" if target.kind in PICTURES else f"chapter:{target.chapter}" if target.chapter else "film"
        groups.setdefault(group, []).append(target)
    with store.connect() as connection, store.transaction(connection):
        for group, listed in groups.items():
            run_id = store.next_run_id(connection, datetime.now().strftime("%Y-%m-%d-%H%M%S"))
            name = {"pictures": "pictures", "film": "the film"}.get(group) or f"chapter {group.partition(':')[2]}"
            store.add_run(
                connection, run_id, title=f"{title} · {name}", asked_by=asked_by, scope=f"project:{slug}:{group}",
                spec={"project": slug, "items": [t.path for t in listed]}, project=slug,
            )  # fmt: skip
            made.runs.append(run_id)
            judges: list[tuple[Target, int]] = []
            for target in listed:
                if fresh and target.path in by_path:
                    _reseed(target)
                makers = [j for j in target.jobs if j.tool != "judge"]
                for index, job in enumerate(makers):
                    added = store.add_job(
                        connection, run_id, job.tool, resolve(job.inputs), label=job.label, settings=job.settings,
                        for_kind="project", for_path=target.path,
                    )  # fmt: skip
                    queued[target.path, index] = added.id
                    made.jobs += 1
                # The fingerprint waits beside the record until the job delivers: a cancelled one leaves the file
                # on disk described as it was made.
                ledger.put(slug, target.path, state="queued", pending=target.fingerprint, at=time.time(),
                           job=queued[target.path, len(makers) - 1])  # fmt: skip
                made.queued.append(target.path)
                verdict = [j for j in target.jobs if j.tool == "judge"]
                # A clip's verdict comes right after it, so a failing shot pauses the chain before the shots built
                # on it; every picture is drawn before any is judged: one model swap, not one per picture.
                if verdict and target.kind == "clip":
                    _judge(connection, run_id, target, verdict[0], resolve)
                    made.jobs += 1
                elif verdict:
                    judges.append((target, 0))
            for target, _ in judges:
                _judge(connection, run_id, target, next(j for j in target.jobs if j.tool == "judge"), resolve)
                made.jobs += 1


def _judge(connection: sqlite3.Connection, run_id: str, target: Target, job: Any, resolve: Any) -> None:
    store.add_job(connection, run_id, "judge", resolve(job.inputs), label=job.label, settings=job.settings,
                  for_kind="project", for_path=target.path)  # fmt: skip


def _reseed(target: Target) -> None:
    seed = random.randrange(2**32)
    for job in target.jobs:
        if job.tool != "judge" and "seed" in job.inputs:
            job.inputs["seed"] = seed
            if "seed" in job.settings:
                job.settings["seed"] = seed


def _made_output(project: load.Project, value: From) -> Any:
    """A made target's output: its file for what it delivers, else what its job left."""
    record = project.records.get(value.target) or {}
    if record.get("state") in ("queued", "running") and record.get("job") and value.step != 0:
        return {"from_job": int(record["job"]), "output": value.output}  # queued by an earlier make: its last job
    outputs = record.get("outputs") or {}
    if value.output in outputs:
        return outputs[value.output]
    target = project.file(value.target)
    if target.is_file():
        return layout.output_relative(project.slug, value.target)
    raise ValueError(f"{value.target} is not made: make it first")


# --- settling ------------------------------------------------------------------------------------------
def settle(connection: sqlite3.Connection, job: store.Job, outputs: dict[str, Any], state: str) -> None:
    run = store.run(connection, job.run_id)
    slug = (run.project if run is not None else None) or str(job.inputs.get("project") or "")
    path = job.for_path
    if not slug or not path or not (layout.ROOT / slug).is_dir():
        return
    if job.tool == "judge":
        if state == store.DONE:
            _judged(connection, slug, path, job, outputs)
        return
    output = DELIVERS.get(job.tool)
    if output is None:
        return
    if state in (store.DONE, store.SKIPPED) and outputs.get(output):
        _materialise(slug, path, job, outputs, output)
    elif state == store.FAILED:
        ledger.put(slug, path, state="failed", job=job.id, error=job.error[:300] if job.error else "")
    elif state == store.CANCELLED:

        def back(records: dict[str, dict[str, Any]]) -> None:
            record = records.get(path) or {}
            present = (layout.root(slug) / path).is_file() and record.get("sha")
            records[path] = {**record, "state": "made" if present else "missing"}

        ledger.change(slug, back)


def _materialise(slug: str, path: str, job: store.Job, outputs: dict[str, Any], output: str) -> None:
    """The job's output placed at the target: a hard link where it can be, else a copy, swapped in whole."""
    source = config.OUTPUT_DIR / str(outputs[output])
    target = layout.root(slug) / path
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".tmp.{target.name}.{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        os.link(source, temporary)
    except OSError:
        temporary.write_bytes(source.read_bytes())
    temporary.replace(target)
    # rename() between two names of one file does nothing and leaves both: the target already was this output.
    temporary.unlink(missing_ok=True)
    for side in ("srt", "vtt"):
        if outputs.get(side):
            (target.with_suffix(f".{side}")).write_bytes((config.OUTPUT_DIR / str(outputs[side])).read_bytes())
    previous = ledger.read(slug).get(path) or {}
    key = outputs.get("key")
    # Approved still when a person approved this very key and the job only found it again.
    kept = previous.get("by") == "person" and previous.get("state") == "approved" and previous.get("key") == key
    seed = job.inputs.get("seed")
    ledger.put(
        slug, path, state="approved" if kept else "made", by="person" if kept else "", key=key, sha=files.sha(target),
        fingerprint=previous.get("pending") or previous.get("fingerprint"),
        job=job.id, at=time.time(), seed=seed, tool=job.tool, outputs={k: v for k, v in outputs.items()
                                                                       if isinstance(v, str | int | float | list)},
        **({"size": outputs["size"]} if outputs.get("size") else {}),
    )  # fmt: skip


def _judged(connection: sqlite3.Connection, slug: str, path: str, job: store.Job, outputs: dict[str, Any]) -> None:
    record = ledger.read(slug).get(path) or {}
    if record.get("state") == "approved" and record.get("by") == "person":
        return
    verdict = {k: outputs.get(k) for k in ("score", "cast", "issues", "notes", "gate")}
    if "transcript" in outputs:
        ledger.put(slug, path, transcript=outputs["transcript"], lines=outputs.get("lines") or [])
    takes_needed = _maker(connection, job)
    if outputs.get("unjudged"):
        ledger.put(slug, path, state="flagged", by="judge", verdict=verdict)
        _review(slug, path)
        return
    kind = str(job.inputs.get("kind"))
    if kind == "clip":
        _clip_judged(connection, slug, path, job, outputs, verdict, takes_needed)
        _review(slug, path)
        return
    if outputs.get("passed"):
        ledger.put(slug, path, state="approved", by="judge", verdict=verdict)
        _review(slug, path)
        return
    if path.endswith(".plate.png"):  # a plate below the gate is let go of, its picture handed over instead
        ledger.put(slug, path, state="flagged", by="judge", verdict=verdict)
        return
    _picture_judged(connection, slug, path, job, outputs, verdict, takes_needed)
    _review(slug, path)


def _maker(connection: sqlite3.Connection, job: store.Job) -> store.Job | None:
    found = job.inputs.get("path")
    return store.job(connection, int(found["from_job"])) if isinstance(found, dict) and "from_job" in found else None


def _picture_judged(
    connection: sqlite3.Connection, slug: str, path: str, job: store.Job, outputs: dict[str, Any],
    verdict: dict[str, Any], draw: store.Job | None,
) -> None:  # fmt: skip
    record = ledger.read(slug).get(path) or {}
    if draw is None:
        ledger.put(slug, path, state="flagged", by="judge", verdict=verdict)
        return
    take = {**verdict, "seed": int(draw.inputs.get("seed") or 0), "outputs": draw.outputs}
    takes = [*(record.get("takes") or [] if draw.inputs.get("retake") else []), take]
    if len(takes) <= int(outputs.get("retries", 0)):
        seed = random.randrange(2**32)
        fixes = [str(f) for f in outputs.get("fixes") or []] or [str(i) for i in verdict["issues"] or []]
        inputs = {**draw.inputs, "seed": seed, "retake": True}
        if draw.tool == "compose_keyframe":
            restyle = [str(member) for member in outputs.get("restyle") or []]
            if restyle:
                from difflab.screenplay import words

                fixes.append(
                    words.COMPOSE_CLOTHES_NOTE.format(who=" and ".join(f"the {m.replace('_', ' ')}" for m in restyle))
                )
            own = str(draw.inputs.get("note") or "").split(JUDGED, 1)[0].strip()
            inputs["note"] = f"{own} {JUDGED} {'; '.join(fixes)}".strip() if fixes else own
        else:
            inputs["fixes"] = fixes
        store.requeue_job(connection, draw.id, inputs)
        store.requeue_job(connection, job.id)
        ledger.put(slug, path, state="queued", by="judge", verdict=verdict, takes=takes, seed=seed)
        return
    best = max(takes, key=lambda t: float(t.get("score") or 0))
    kept = best["outputs"]
    if best is not take:
        store.set_job_outputs(connection, draw.id, kept)
        _materialise(slug, path, draw, kept, DELIVERS[draw.tool])
    ledger.put(slug, path, state="flagged", by="judge", seed=int(best["seed"]), takes=takes,
               verdict={k: v for k, v in best.items() if k not in ("seed", "outputs")})  # fmt: skip


def retrying(slug: str) -> bool:
    """The judge's `clip_retry` as project.md says it now, not as the run was queued."""
    chosen = load.settings(load.read(slug), "judge")
    assert isinstance(chosen, JudgeSettings)
    return chosen.clip_retry


def _clip_judged(
    connection: sqlite3.Connection, slug: str, path: str, job: store.Job, outputs: dict[str, Any],
    verdict: dict[str, Any], render: store.Job | None,
) -> None:  # fmt: skip
    record = ledger.read(slug).get(path) or {}
    if render is None:
        ledger.put(slug, path, state="flagged", by="judge", verdict=verdict)
        return
    current = render.outputs.get("key")
    take = {**verdict, "seed": int(render.inputs.get("seed") or 0), "outputs": render.outputs}
    earlier = list(record.get("takes") or [])
    if not render.inputs.get("retake") and current not in {t["outputs"].get("key") for t in earlier}:
        earlier = []
    keys = [t["outputs"].get("key") for t in earlier]
    takes = (
        [take if k == current else t for t, k in zip(earlier, keys, strict=True)]
        if current in keys
        else [*earlier, take]
    )
    revised = _revised(render, take, str(job.inputs.get("caption") or ""))
    if outputs.get("passed"):
        ledger.put(slug, path, state="approved", by="judge", verdict={**verdict, **revised}, takes=takes)
        return
    again = retrying(slug)
    if again and len(takes) < knobs.CLIP_TAKES:
        seed = random.randrange(2**32)
        rewritten = {"prompt": str(outputs["revised"])} if outputs.get("revised") else {}
        store.requeue_job(connection, render.id, {**render.inputs, "seed": seed, "retake": True, **rewritten})
        store.requeue_job(connection, job.id)
        ledger.put(slug, path, state="queued", by="judge", verdict=verdict, takes=takes, seed=seed)
        return
    best = max(takes, key=lambda t: float(t.get("score") or 0))
    kept = best["outputs"]
    if best is not take:
        store.set_job_outputs(connection, render.id, kept)
        _materialise(slug, path, render, kept, "chunk")
    said = {k: v for k, v in best.items() if k not in ("seed", "outputs")}
    said |= _revised(render, best, str(job.inputs.get("caption") or ""))
    ledger.put(slug, path, state="flagged", by="judge", seed=int(best["seed"]), takes=takes, verdict=said)
    if not again and any(
        one.tool == "render_shot" and not one.settled for one in store.jobs_of(connection, job.run_id)
    ):
        store.set_run_state(connection, job.run_id, store.PAUSED)  # the shots still to come open on this one


def _revised(render: store.Job, take: dict[str, Any], caption: str = "") -> dict[str, Any]:
    """The prompt a kept take was rendered from when the judge rewrote it, so the next make finds it by its key."""
    rendered = take["outputs"].get("prompt")
    compiled = str(caption or render.inputs.get("prompt") or "")
    return {"revised": {"from": compiled, "to": rendered}} if rendered and rendered != compiled else {}


def _review(slug: str, path: str) -> None:
    """`<n>.review.md` beside a shot's keyframe or clip: its state, score against the gate, issues and takes."""
    if not path.endswith((".keyframe.png", ".clip.mp4")):
        return
    records = ledger.read(slug)
    base = path.rsplit(".", 2)[0]
    lines = []
    for one in (f"{base}.keyframe.png", f"{base}.clip.mp4"):
        record = records.get(one)
        if not record:
            continue
        verdict = record.get("verdict") or {}
        lines += [
            f"## {one.rsplit('.', 2)[1]}",
            f"state: {record.get('state', '')}" + (f" (by {record['by']})" if record.get("by") else ""),
        ]
        if verdict.get("score") is not None:
            lines.append(
                f"score: {float(verdict['score']):.2f} against a gate of {float(verdict.get('gate') or 0):.2f}"
            )
        lines += [f"- {issue}" for issue in verdict.get("issues") or []]
        if verdict.get("notes"):
            lines.append(f"notes: {verdict['notes']}")
        for number, take in enumerate(record.get("takes") or [], 1):
            lines.append(f"take {number}: seed {take.get('seed')}, score {float(take.get('score') or 0):.2f}")
        if record.get("transcript") is not None:
            lines += ["transcript (the speech check reports only):", str(record["transcript"]) or "(nothing heard)"]
            lines += [
                f"- {float(one['share']):.0%} of “{one['line']}” heard in order" for one in record.get("lines") or []
            ]
        lines.append("")
    files.write_made(slug, f"{base}.review.md", "\n".join(lines) + "\n")


# --- describing unplaced photos ------------------------------------------------------------------------
def describe(slug: str, path: str = "inbox", asked_by: str = "person") -> str:
    """A run guessing what each picture in `path` shows, and ruling each face against each character's first."""
    project = load.read(slug)
    folder = layout.resolve(slug, path)
    pictures = sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in layout.PICTURE)
    if not pictures:
        raise ValueError(f"{path} holds no pictures to describe")
    faces = [(m.id, m.pictures[0].path if m.pictures else (m.photos[0] if m.photos else "")) for m in project.cast
             if m.kind == "person"]  # fmt: skip
    directed = load.settings(project, "guess_reference").data()
    with store.connect() as connection, store.transaction(connection):
        run_id = store.next_run_id(connection, datetime.now().strftime("%Y-%m-%d-%H%M%S"))
        store.add_run(connection, run_id, title=f"{project.meta.title or slug} · describe {path}", asked_by=asked_by,
                      scope=f"project:{slug}:describe", spec={"project": slug}, project=slug)  # fmt: skip
        paths = [layout.output_relative(slug, layout.relative(slug, p)) for p in pictures]
        guesses = [
            store.add_job(connection, run_id, "guess_reference", {"path": p}, label=f"describe {p.rsplit('/', 1)[-1]}",
                          settings=directed).id
            for p in paths
        ]  # fmt: skip
        pairs: list[list[Any]] = []
        ruled = []
        for index, photo in enumerate(paths):
            for member, face in faces:
                if face:
                    ruled.append(store.add_job(
                        connection, run_id, "same_person",
                        {"a": photo, "b": layout.output_relative(slug, face), "pair": [index, 0]},
                        label=f"same person? {photo.rsplit('/', 1)[-1]} · {member}", settings=directed,
                    ).id)  # fmt: skip
                    pairs.append([index, member])
        store.add_job(
            connection, run_id, "describe_inbox",
            {"project": slug, "paths": paths, "kinds": [{"from_job": j, "output": "kind"} for j in guesses],
             "abouts": [{"from_job": j, "output": "about"} for j in guesses],
             "ruled": [{"from_job": j, "output": "ruled"} for j in ruled], "pairs": pairs},
            label=f"write {path}/index.md",
        )  # fmt: skip
    return run_id


# --- approving -----------------------------------------------------------------------------------------
def approve(slug: str, paths: list[str], by: str = "person") -> list[str]:
    """Approved as `by` says; a flagged clip a person approves lets a run paused on it go on."""
    project = load.read(slug)
    done = []
    for path in paths:
        if not project.file(path).is_file():
            raise LookupError(f"{path} is not made: nothing to approve")
        if project.given(path):
            continue  # a given file is used as it is: there is nothing for an approval to decide
        ledger.put(slug, path, state="approved", by=by)
        _review(slug, path)
        done.append(path)
    if by == "person":
        with store.connect() as connection, store.transaction(connection):
            for run in store.runs(connection):
                if run.project == slug and run.state == store.PAUSED:
                    store.add_command(connection, "run", run.id, {"cmd": "resume"})
    return done
