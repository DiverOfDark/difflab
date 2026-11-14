# Editing a character: characters/<id>/<id>.character.md

A person or an animal. The folder's name is its id, written `{id}` in beats: lower case letters and _, at most 24.

```markdown
---
kind: person                # person | animal
noun: lighthouse keeper
possessive: his             # his | her | its | their
find: the old man in the dark coat
aliases: [Tom, the keeper]
voice: a low, gravelly older male voice
delivery: slow and dry
plate: false                # true hands each picture over on a flat backdrop
---

## Traits
| part | phrase | short | name |
|---|---|---|---|
| hair | short white hair under a navy knit cap | white hair and a navy cap | hair |
| face | a weathered face with a trimmed grey beard | a grey beard | face |
| top | a long dark-blue oilskin coat over a cream sweater | a dark-blue oilskin coat | coat |
| footwear | black rubber boots | black boots | boots |

## May change
What may differ between shots without being a drift: the cap on or off.

## Settled
- "his red beard"
```

- Traits are visible things only, each in one part: hair, coat, markings, face, top, bottom, footwear, accessory,
  tail, ears. `phrase` is the full trait, said once in each shot's subject line; `short` restates it at the member's
  first mention (the first four are used); `name` is how a picture's contribution is named ("whose clothing,
  watch and build come from").
- The traits must agree with the pictures: the caption says the face and clothes come from them. A trait the
  pictures contradict brings the wrong look.
- `## Appearance`, when written, stands in for every trait as one: use it only to override the table.
- Reference pictures sit beside the file, named by role: `face.png`, `body.png` (a person), `view.png` (an
  animal); a second of a role is `face2.png`. Photographs go in `photos/`; the draft cuts references from them.
- `## Settled` lists story-against-picture conflicts left as they are, quoted, so `check` stops raising them.
