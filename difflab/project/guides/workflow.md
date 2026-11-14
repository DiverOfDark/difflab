# Workflow: preparing a project end to end

1. The plots are there (`plot/*.plot.md`), split from the idea when the person pressed Prepare; the photographs are
   in members' `photos/` folders or `inbox/`. Read `NOTES.md`.
2. `draft` with `what: bible`: the cast, a reference picture cut from each photograph, the cards. Then `draft`
   `what: shots` for each chapter (or all at once). Minutes each; the VLM answers in turn.
3. Read what was drafted: `status`, then the shots of each chapter and the cards. Fix what the problems name, with
   `edit`. Each write answers with its problems; fix them before going on.
4. `check` each chapter (the meaning-level rulings) and the members (story against pictures). Settle conflicts by
   editing the plot or the card, or leave them under the card's `## Settled`.
5. `make` with `what: pictures` on the project root: drawn references, plates, looks, keyframes. About a minute each,
   judged as they land.
6. The continuity pass: `look` at each chapter's keyframes as a sheet against its plot. Redo the wrong ones.
7. Write `REPORT.md`: what you made, what you changed in the drafts and why, what you could not verify (anything
   heard, anything about motion), what you are unsure of, each with its path.
8. Say it is ready, with what Run will cost (`status` gives it). Clips wait for the person's Run.

The stops: clips wait for Run. After Run, a fix estimated under `gpu_minutes` runs unasked; a larger one asks. With
`stops: all`, keyframes wait for the person to approve the bible, and clips for the keyframes.

Costs on this machine: a clip about 16 minutes, a keyframe about 30 s, a look picture about a minute, a verdict 20 s,
a reply of yours about 40 s. Ask the person only what the files cannot decide.
