# Editing a look: <member>/looks/<stem>.look.md

A look is a lasting change to how a member looks from one shot on: a soaked coat, a torn sleeve, wings, a vase in
pieces. A mood, a pose or something held is not a look.

```markdown
---
name: soaked coat     # 2 to 4 plain words, a name no other look of the member has
from: ""              # "" the look the member has when this one starts | base | another look's stem
becomes: ""           # only when the member turns into something else: "stone statue", "full moon" (1 to 3 words)
kind: ""              # person | animal | object, with becomes
garment: ""           # optional: the name of a picture in wardrobe/ to dress it from
---
the long coat dark with rain, water dripping from the hem
```

- The body is what the look has beyond the look it comes from, in at most 15 words. With `becomes` it is the whole
  look, at most 30 words, written to follow "with" ("a pale cratered surface glowing white, the cat's own face
  across it"), naming each feature of the member that still shows.
- A look starts in the shot whose `looks:` names it, and carries forward until another look, `base`, or a cut back.
  A later shot names it again only to return to it after another.
- Its picture `<stem>.png` is drawn from the source look's picture, these words and, for a person, the base face.
  Changing the words makes the picture and every keyframe and clip showing it stale.
- `garment` dresses the look from `wardrobe/<name>.png`, a picture of the garment alone.
