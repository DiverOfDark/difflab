# Editing a location: locations/<id>/<id>.location.md

A place. Every shot happens in exactly one, named in its cast.

```markdown
---
noun: lantern room
possessive: its
find: the glass room at the top
lights: [the great lens, a brass oil lamp]
plate: false        # true empties the place's picture of people before it is handed over
---

## Traits
| part | phrase | short | name |
|---|---|---|---|
| landmark | a great faceted glass lens at the centre | a great glass lens | lens |
| surface | rain-streaked panes all around | rain-streaked panes | panes |
| furniture | a narrow iron stair in the corner | an iron stair | stair |
```

- Parts: landmark before furniture and surfaces. The first four `short`s are said where the room is introduced.
- `lights` are the visible light sources, each named; the caption says the room is lit by them.
- `environment.png` is the place's picture: the whole room, which also sets the colour of every shot in it. A picture
  that shows someone not in a shot is not handed to that shot.
