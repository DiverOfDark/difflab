# Editing a shot file: shots/<chapter>/010.shot.md

A shot is one clip H3 renders, 5 to 15 seconds. Shots of a chapter play in the order their names sort, numbered by
tens so one can go between two (015). The compiler turns this file into the caption; you never write the caption,
unless `## Prompt` holds one written by hand, which is then used as it is.

```markdown
---
seconds: 8
cast: [keeper, dog, lantern_room]     # every member on screen at any moment, exactly one place
camera: push_in                       # one camera move, below
toward: keeper                        # who the camera move aims at, in the cast
opening: chain                        # keyframe | chain | refs
cut: ""                               # "" continues | back | new
scene: ""                             # on a chapter's first shot and a "new" cut: "INT lantern room · dusk"
landed: true                          # with opening: keyframe, whether the shot before ends exactly on it
looks: {}                             # looks that start here: {keeper: soaked-coat}; base returns to the bible's
seed: null
---
## Purpose
One sentence, at most 25 words: what the shot is for. The judge is told it.
## Opening
Only on a chapter's first shot and on a "new" cut: the first frame, written like a closing.
## Beats
1. 0-1.5 carry [keeper]: {keeper} finishes the stroke of the rag and lowers his hand.
2. 1.5-5.5 primary [keeper, dog]: {keeper} turns his head toward the left of the frame while {dog} gets up.
3. 5.5-8 carry [dog]: {dog} is walking toward the centre of the frame, tail low.
## Dialogue
- keeper @3.0 English: "Storm's coming."
## Mouths
- his spoken line
## Summary
{keeper} stops wiping the lens and looks out as {dog} gets up.
## Sound
Rain thickens against the glass; the claws of the dog tick on the wood.
## Closing
{keeper} at the centre of the frame, head turned to the left of the frame, the rag in his lowered right hand; {dog} mid-step in the lower left, walking toward him.
## Change
The dog is on its feet.
```

## How a chained take breaks, and the rules that prevent it
1. **Joins.** A contradiction at a join renders as a union: extra people, doubled props. The closing is copied word
   for word as the next shot's opening, so it is a precise snapshot of the last frame: where every member on screen
   is by the sides of the frame (left of frame, right of centre, lower foreground; never "to his left"), the pose,
   what each hand or paw holds and in which hand, where every prop is and who holds it, which way each face
   points. Everyone on screen at the end who is also in the next shot is named in the closing. At most 75 words.
2. **The opening is a moment in the middle of something.** A chapter's first beat finishes what the opening shows
   under way before anything new starts.
3. **Carries.** A shot that continues the one before starts with a `carry` beat, at most 3 seconds: the motion
   under way goes on at the same speed, nothing new starts. A cut shot starts with an `airlock` (at least 1.5 s):
   the arrangement holds, performers only breathe and blink. Nobody speaks, enters, leaves or hands anything over in
   an airlock or a carry.
4. **Never stop at a join.** A shot the next one continues ends with a `carry` beat: the next movement already
   under way at the last frame. Only the chapter's last shot and a shot before a cut end with a `settle` of at
   least 1.5 seconds, everyone still.
5. **One main change a shot.** Exactly one beat is `primary` or `handoff`; it carries the shot's one main event and
   starts between 15% and 65% of the shot. `## Change` names the physical fact true at the end and not
   at the start ("the dog is on its feet"); a mood or a camera move is not a change.
6. **Hand-offs** are a `handoff` beat of at least 4 seconds: reach, grip and release all visible.
7. **The story comes into the frame.** A member the opening does not name is outside the frame when the shot starts:
   it takes no part in the first beat and enters later from a named edge, or a camera move brings it in. Nothing
   happens off screen. At most 3 people and animals on screen. Every person and animal in the cast moves in a beat
   or is named in the opening or closing.
8. **Physical truth.** Weight, size and contact hold; animals move as animals do; what is in a left hand stays there
   until a beat moves it.
9. **Keep the plot's own verbs and counts.** If it jumps, it jumps.
10. **Camera.** One move a shot, during its main beat, aimed at `toward`. Pushes add up across shots: after a
    `push_in`, a later shot pulls out before another pushes in. `hold` while three must stay in frame; `stay` when a
    member leaves; `follow` or `crane_up` when the camera goes along.
    Moves: hold, push_in, pull_out, reveal_left, reveal_right, pan_left, pan_right, truck_left, truck_right,
    tilt_down, follow, stay, crane_up.
11. **Mouths and voices.** A mouth opens only for what `## Mouths` lists, each happening in a beat by that member. A
    smile keeps the lips closed and is not listed. Nobody talks unless the plot gives exact words. A line of
    `## Dialogue` starts after the airlock and ends at least 2 seconds before the shot does, at about 2.5 words a
    second; the beat it falls in says `{say}` where the line goes ("... saying {say}").
12. **Only what a camera sees or a microphone hears.** A feeling is what a face does, never its name. Never mention
    clips, prompts or stitching.
13. **Cuts and keyframes.** `cut: back` returns to the chapter's first keyframe exactly; `cut: new` jumps to a new
    framing or place with its own `## Opening` and `opening: keyframe`, and `landed: false`. A continuing shot is
    `opening: keyframe` (with `landed: true`) where the story reaches a moment the picture must get exactly right:
    someone fully in view, a new look seen whole, two members face to face. Otherwise `opening: chain`.
14. **Travel and chases** cover distance: `follow`; a carry is never the main event.
15. **Looks.** A change that stays (a soaked coat, wings) starts a look in the shot where it happens:
    `looks: {keeper: soaked-coat}` with `characters/keeper/looks/soaked-coat.look.md` (the look guide). It carries
    into every later shot until another look, `base`, or a cut back; do not name it again unless returning to it.
16. **Leaving.** A member going off goes away from the camera, smaller in the frame, the camera staying (`stay`).

## The beat line
`N. start-end phase [who, …]: text`. Beats run from 0 to `seconds` with no gaps, 3 to 5 of them, each at least a
second; phases: airlock, carry, build, primary, handoff, reaction, settle. `who` lists the ids that move. Members
are `{id}` in braces. Never put a possessive after braces: "the hand of {keeper}", never "{keeper}'s hand". No
timing words or seconds in the text, and sides as sides of the frame. The last settle or carry is said from the
closing, so its text is not used.

## What the lint names
coverage, carry, settle, airlock, main_beat, handoff, entrance, closing, cast, place, crowd, camera, drift,
reference (a member with no clean picture here), join, change, dialogue, possessive, sides, length (the caption's
detailed description is 350 to 520 words: write fuller beats when it is short).
