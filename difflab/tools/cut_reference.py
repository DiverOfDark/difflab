"""One member's reference crop out of one photo: the cut the planner makes for every member, made for one."""

from __future__ import annotations

from dataclasses import dataclass

from difflab.core.types import Frame
from difflab.screenplay import config as knobs
from difflab.screenplay import crops
from difflab.tools import direct, ground

BUDGET = {
    "face": 0, "body": knobs.DIRECTOR_VIEW_PIXELS, "view": knobs.DIRECTOR_VIEW_PIXELS,
    "object": knobs.DIRECTOR_VIEW_PIXELS, "environment": knobs.DIRECTOR_ENVIRONMENT_PIXELS,
}  # fmt: skip


@dataclass(frozen=True)
class Cut:
    frame: Frame
    box: list[int]
    shows: list[str]  # its member first, then anyone else at least DIRECTOR_SHOWS inside it ("other" a bystander)


def cut(photo: Frame, member: direct.Member, role: str, canvas: int) -> Cut:
    if role not in BUDGET:
        raise ValueError(f"role is one of {', '.join(BUDGET)}, not {role!r}")
    bounds = (photo.width, photo.height)
    if role == "environment":
        box, size = crops.fitted(crops.Box(0, 0, photo.width, photo.height), BUDGET[role], bounds, canvas)
        found: list[crops.Found] = []
    else:
        found = ground.ground(photo, [member])
        mine = crops.best(found, member.id, member.kind)
        if mine is None:
            raise ValueError(f"{member.id} ({member.find or member.noun}) was not found in this photo")
        others = [thing.box for thing in crops.bystanders(found)]
        if role == "face":
            if mine.head is None:
                raise ValueError(f"no face of {member.id} was found in this photo: cut its body or view instead")
            framed = crops.face(mine.head, mine.box, member.kind, bounds, canvas)
            if framed is None:
                raise ValueError(f"the face of {member.id} is too small in this photo to cut a portrait from")
            box, size = framed
        else:
            box, size = crops.fitted(crops.clear_of(mine.box, others, [mine.box]), BUDGET[role], bounds, canvas)
    image = photo.pil().crop(box.pixels()).resize(size)
    return Cut(Frame.from_pil(image, photo.origin), list(box.pixels()), crops.showing(box, member.id, found))
