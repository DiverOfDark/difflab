# What difflab is
Pictures, clips and whole films on one GPU, and where each part lives.

difflab makes pictures and video clips with audio from photos and words, and builds films shot by shot.
Everything renders on one card behind one queue: a job waits its turn, and nothing is refused for being busy.

The page has six tabs:
- **Take**: one-off jobs from a form. A picture, one clip, or an upscale of a finished clip.
- **Production**: films. A story and photos go in; five stages (Ingest, Bible, Shots, Render, Assemble) bring them out as a film.
- **Chat**: talk to the VLM, which makes pictures and clips, finds references on the web and works on productions.
- **Gallery**: every finished picture and video.
- **Runs**: every job, queued, live or ended. A live render shows a preview after each sampling step.
- **Settings**: models, LoRAs and knobs, for this machine or one production.

Over MCP, `make_picture`, `make_clip` and `upscale` are the Take tab; `start_production`, `production` and the tools
after them are the Production tab. Every tool that queues work returns a run id: follow it with `run`.

# Make a picture from words
Draw a fresh picture from a description, with optional reference photos.

In the page:
1. Open **Take**, pick mode **picture**.
2. Leave every photo unmarked as start (or drop none). Photos you drop are references, up to 10. Past three they
   share one budget of about 6 MP, so each is read smaller the more there are.
3. Pick model **Qwen 2.1** (about 30 s) or **Ideogram 4.6** (about 30 s), the two experimental engines that draw without a
   start photo. Any other model leaves a fresh canvas to Qwen 2.1. Ideogram refers to photos as "image 1",
   "image 2" in the order they were dropped. On Ideogram, IDEA has the VLM write Ideogram's own JSON caption under
   the instructions of Ideogram's magic prompt; PROMPT is handed over as written, plain words or a JSON caption.
   Ideogram's very first picture takes about 3 minutes longer while its weights are converted to int8, once.
4. Under **Words**, choose **IDEA** to have the VLM write the prompt, or **PROMPT** to give it exactly.
5. Optional: set the aspect ("3:2") in the settings groups on the right. Press the render button.

Over MCP: `make_picture` with `idea` or `prompt`, `engine: "qwen-image-2.1"` or `"ideogram-4.6"`, optional `photos`
and `aspect`.
Then `run` with `wait_seconds` until it is done; the picture comes back inline.

# Edit a photo
Change something in a photo while keeping the rest.

In the page:
1. **Take** → **picture**. Drop the photo and mark it the start; any photos after it are references (a garment, a prop).
2. Model **Qwen Edit** (the default editor), **Qwen 2.1** or **Ideogram 4.6**. **MiniMax H3** plays the edit out as a short clip and keeps its last frame, slower (about 2 min) but good at motion and pose changes.
   How many photos each reads, the start photo included: Qwen Edit 3, Qwen 2.1 10, Ideogram 4.6 10, MiniMax H3 10
   (9 references). More are refused before anything renders.
   Ideogram 4.6's **snapback** (on by default) puts back the start photo's pixels the edit left alone; turn it off
   for a restyle of the whole picture, which it can partly undo. Its model and text encoder are under
   **Settings** → **Pictures**; the text encoder is an abliterated Qwen3-VL 8B by default.
   With IDEA it is handed a JSON instruction caption the VLM writes from the photos: what changes, what stays the
   same, and which photo each part comes from.
3. Under **Words**, IDEA ("make it night, keep her pose") or PROMPT (the edit instruction as written).
4. Render. Change the seed in the settings to get another attempt at the same words.

Over MCP: `upload` the photo, then `make_picture` with `photos: [path, ...refs]`, `start: true`, `idea` or `prompt`,
and `engine`. A new seed: `settings: {"edit": {"seed": 7}}`.

# Make a clip from a photo
One video clip with audio that opens on a photo.

In the page:
1. **Take** → mode **video**. Drop the photo the clip opens on; it must be first.
2. Model **MiniMax H3** (default) or **LTX**.
3. **IDEA** ("she turns and laughs, waves rustle") lets the VLM write the caption; **PROMPT** is used as written.
4. Duration is in the **Video** settings group. Render.

Over MCP: `make_clip` with `photos: [opening, ...]`, `idea` or `prompt`, optional `engine` and `duration`.
`run` with `wait_seconds` follows it; the result is a video URL.

# Use reference photos in a clip
Keep a person, garment or prop looking right in a clip.

Every photo after the first is a reference, in the order given.
- **MiniMax H3** steers by up to 9 of them as references in its own caption format.
- **LTX** places up to 5 references after the opening photo on 2.5 (called Image 1…), 4 on 2.3 (Figure 1…).
An IDEA is written to name them; with PROMPT, refer to them yourself in the model's format.

Over MCP: `make_clip` with `photos: [opening, ref1, ref2]` and `engine: "ltx-2.5"` for LTX's reference slots.

# Upscale, grade or retime a clip
Enlarge a finished clip, pull its colour back, or deliver it at a higher frame rate.

In the page: **Take** → **upscale**, give the clip (an mp4 under output/ or its full path) and the finish size.
The **Delivery** group has the colour grade (0–1: how far the clip is pulled back to its opening colour;
0.5 closes half the gap) and the frame rate (above 24, by interpolation). A video take can carry the same
delivery settings, so it is graded and retimed as it finishes.

Over MCP: `upscale` with `clip` and `finish_megapixels`, optional `grade_strength` and `retime_fps`. `make_clip`
accepts the same three.

# Make many takes at once
The same words and settings over many photos, one run each.

In the page: in **References**, switch **ONE** to **BATCH** and drop the photos; each opens a take of its own.
Photos under "shared references" are handed to every take after its own photo. For upscale, drop mp4s instead.

Over MCP: there is no batch tool; call `make_picture` or `make_clip` once per photo. Each call queues its own
run, and they render in the order queued.

# Follow, cancel or find results
Where a job is, how to stop it, and where its files are.

In the page:
- **Runs** lists every job with its state. Open one to watch it live; **Cancel run** stops it.
- A finished run shows what it made and can send its job back to the Take form to run again.
- **Gallery** has every finished picture and video, for download or deletion.

Over MCP: `list_runs`, `run` (with `wait_seconds` to block until it settles, at most 600 s; call again if
it is still going), `cancel_run`. Results come back as URLs under /output/.

# Start a film
A production from an idea or a story and photos, planned shot by shot.

In the page:
1. **Production** → **+ new production**. Story kind **STORY**.
2. Title, the story (a rough idea for one chapter, or a text with headings that become chapters), the target length,
   the shot length range (6–15 s), aspect, fit and the model (MiniMax H3, or LTX with up to 5 references a shot).
3. Drop the references and give each a kind (character, location, prop, style, or video for motion) and who it shows.
4. For a rough idea, **Improve with director** rewrites it into a story the planner renders well; take a round or ask again with feedback.
5. Tick "run all plan stages, stop before render" and press **Ingest and plan**, or leave it unticked to stop at the bible for review.

Over MCP:
1. `upload` each photo; optionally `guess_references` to have the VLM say what each shows.
2. Optionally `draft_story` to turn an idea into a story; its text is in the run's result.
3. `start_production` with `title`, `story`, `references`, `target_seconds`, optional `shortest`/`longest`, and `plan: true`.
4. `run` on the returned run ids, then `production` to see each stage and what needs review.

# Check what a clip says
The speech check: what a clip's transcript says against its scripted lines.

The VLM cannot hear. Each clip with dialogue is transcribed when it is judged (Whisper large-v3-turbo on the CPU,
about its own length in seconds), and `010.review.md` shows the transcript and how much of each line was heard in
order. It reports only: a clip is never failed for it. Generated voices that slur, lines under music or rain, and
lines of one or two words are its weak spots; it also hears a few words in clips with no line at all. The agent's
`listen` gives the same transcript of any clip or sound. The model is the **speech** role on the Settings page.

# Redo a video with one change
Re-create a video shot by shot with one difference applied.

In the page: **Production** → **+ new production** → **REDO VIDEO**. Give the source video and **WHAT CHANGES**
("make it look like a watercolour"), then **Begin**. Each shot opens on the source's frame and re-creates that stretch.

Over MCP: `upload` the video, then `start_video_production` with `title`, `source` and `instruction`.

# Review the bible
Check the cast's standing look, and approve it, before shots are planned on it.

The bible is the standing look of every character, place, prop and style: what a shot starts from the first time
a member appears. Its review count is pictures not yet approved, open conflicts, and photos placed with no one.

In the page (**Bible** stage):
- Open a member with **edit** to change its words; a member edited by hand is pinned, and a re-plan leaves it as written.
- A **conflict** is the story and a photo disagreeing: keep the photo's version, keep the story's (**keep novel**), or write the resolution.
- A member no photo shows is drawn from its words; **generate 3 views** draws variants to pick from, and **describe again from photos** re-reads it.
- **+ add a member in words** adds one the director missed.
- **Approve bible** approves every made picture at once.

Over MCP: `production` lists the review items. `member` shows one with its pictures. Then `edit_member`,
`keep_conflict` or `resolve_conflict`, `draw_member`, `draw_member_variants` + `pick_member_variant`,
`give_member_picture` (a photo you have), `add_member`, `attach_photo` for unmatched photos, and `approve` with
`what: "bible"`.

# Fix a shot
A shot does the wrong thing, says the wrong words, or opens on the wrong frame.

In the page (**Shots** stage), open the shot on the timeline:
- **ACTION**, **DIALOGUE**, **CAMERA**, **SECONDS**, **SOUND** edit the plan; an edit pins the shot and its prompt is compiled again.
- **OPENING**: open on a keyframe, on the shot before's last frame (chained), or on the references alone.
- The keyframe can be composed again; "add the judge's issues" passes the judge's complaints to the editor.
- A composed keyframe waits for every look its shot shows: with one not drawn or not approved, keyframes are refused with that look named. Draw or approve it first.
- **rewrite** writes the shot's prose and prompt again; **H3 PROMPT** can be written by hand.
- **ADD FROM BIBLE** casts another member; a cast member's look can be amended for this shot (wet clothes, a torn sleeve) and drawn.
- **Approve · next** approves the shot and moves on; **Unpin** gives it back to the director.

Over MCP: `shot` for the full shot with pictures. Then `edit_shot` (`changes` with action, dialogue, seconds, opening…),
`rewrite_shot`, `redo_keyframe` with a `note`, `add_casting` / `edit_casting` / `remove_casting`, `draw_look`
or `draw_shot_looks`, and `approve` with `what: "shot"`.

# Why something is stale
What "stale" means and what to do about it.

Everything made is cached by what it was made from. When an input changes (the story, a member's look, a shot's
plan, a setting), what was made from it goes **stale** and is made again the next time it is needed. Edits answer
with what they made stale. Pinned shots and hand-written prompts stay as they are through a re-plan.

In the page: the STALE banner names what moved; **re-plan** the chapter to bring the shots up to date.
**Re-plan fresh** asks the director for new shots even when nothing changed; a plain re-plan with nothing
changed comes straight from the cache.

Over MCP: every edit tool returns `stale`. `production_view` with `view: "preflight"` says what would stop each
chapter rendering. `plan` re-plans (`fresh: true` for new shots).

# Render the film's shots
Turn a production's planned shots into clips, and deal with flagged ones.

In the page (**Render** stage):
1. **Dry run · CPU preflight** checks every chapter without queueing anything.
2. **Render** the chapter or the production. Each clip is judged; with "auto-retry below gate" a failing clip is retaken on its own.
3. **Pause after this clip** holds the queue; **Resume queue** goes on.
4. A flagged clip can be approved as it is, **re-roll**ed on a new seed (the shots chained after it follow), or sent **back to keyframe**.

Rendering is the expensive stage: `production_view` with `view: "timings"` has this machine's seconds per second of film.

Over MCP: `render` first answers with how many clips and roughly how long; call it again with `confirm: true`.
`production_view` `render_queue` shows progress and ETA. `steer_render` pauses or sets auto-retry. `reroll_shot`
(also gated by `confirm`) or `approve` with `what: "clip"` and the shot id settles a flagged clip.

# Assemble and finish the film
Join the clips into chapters and the film, then the 4K finish.

In the page (**Assemble** stage): **Assemble chapter** or **Assemble film** joins the clips there are, levels the
loudness, adds crossfades at scene changes, subtitles and chapter markers; nothing renders. **Preview** plays it.
**Finish** enlarges to 4K and retimes to 60 fps; it is the longest pass after render, so review the native cut first.

Over MCP: `assemble` (optional `chapter`), `production_view` with `view: "assembled"` for the results,
then `finish` with `confirm: true`.

# Change models, LoRAs and settings
Pick the checkpoints, add LoRAs, and set knobs for the machine or one production.

In the page: **Settings**. **This machine** changes the defaults every job starts from; **A production** overrides
them for one production only. Models and LoRAs come from Hugging Face or Civitai; the tokens for gated or private
files are saved on the same page. Each change shows what it would make stale before it is saved.

The VLM's **model** field (**Settings**, **Writing**) lists three models of difflab's own: **Huihui-Qwen3.8-27B
abliterated**, the default; **Qwen4-35B-A3B**, newer and faster to answer, better at agent work and as good at
pictures (39 GB download, 8-35 s to load); and **Qwen3.8-Flash-Next 125B**, larger and slower to load (85 GB
download, about 27 GB of RAM free). Click the field and pick one. It also takes any other EXL3 repo with a vision
tower: paste the repo's Hugging Face link and press **Use**. A mixture-of-experts model larger than the card loads
too: the experts that do not fit run on the CPU from host RAM, so it needs their size and 3.5 GB more free, with 5 GB
left over for the desktop (27 GB for the 125B), and takes about 30 s to load. If the chat fails saying it is short,
close other programs and ask again.

Over MCP: `take_settings` lists every field of the Take jobs with this machine's value; a single job can override
any of them through its `settings` argument. Saving machine or production settings is done in the page.

# Stop the VLM refusing
The VLM declines a request, or softens it, and you want the model to answer as asked.

In the page: **Settings**, **Writing**, under the VLM's **model** field, tick **Remove refusals**. It is ticked for
a stock model unless you untick it, and greyed out for weights whose repo says they are abliterated already. The
first load with it asks the model 256 requests and finds the directions it refuses along, takes them out of what each
middle layer writes, and checks 32 requests it has not seen, raising the strength until no more than 2 are refused:
about a minute more for Qwen4, three for the 125B, once. The result is kept under `output/abliteration/`, so later loads take as long as without
it. A model written `org/repo@<commit>+org/adapter@<commit>` from before still loads with its downloaded adapter.

Over MCP: a job's `settings` take the model as `org/repo@<commit>+abliterate`.

# Free disk space
See what takes space besides the models, and clear the caches.

In the page: **Settings**, then **Disk**. Each row is one kind of file with its size: **Models**, **Results**,
**Production shots**, **Step cache**, **VLM prompt cache**, **Logs and profiles**, **Database and run records**
and **Other**. **clear**, then **free … ?** to confirm, empties the step cache (renders nothing shown points at),
the VLM prompt cache, or the old logs. A clear waits for the job in flight and says **after this job** until then.
Models are deleted one by one under **Downloads**; results in the **Gallery**. **Other** includes
`output/converted`, Ideogram 4.6's weights converted to int8 on its first use (about 9 GB): deleting it is safe, and
the next Ideogram picture converts them again, about 3 minutes.

Every 6 hours, before the next job, difflab deletes on its own: quick runs (a page or MCP render outside a
film) 3 days after they were made, step-cache files unused for 7 days or past 15 GB, films idle for 7 days beyond
the newest 15 and not marked keep, and all but the 5 newest database backups. Finished pictures and videos stay
in the **Gallery** forever; a film's runs go only with the film.

Over MCP: none; clearing is done in the page.

# Have the chat make pictures, clips and changes
Ask in the Chat tab in plain words, and the model does the work with difflab's own tools. Queue a message while it is working.

In the page:
1. Open **Chat**, then **New chat**. To work on a film, name it in your message, by its title or its number.
2. Ask: "make a picture of…", "a clip from this photo where…", "make shot 3 two seconds shorter", "find a reference
   photo of … on the web". Attach photos with **＋**, by pasting, or by dropping them; a picture dragged from
   another browser tab is fetched by its address.
3. Each tool call is a card under the reply: the tool and its arguments, **result** to open what it returned, and
   the picture or clip it made. A picture or clip the reply names by its path, such as an assembled film, plays
   under the reply. A render in it says **waiting for the card** until it runs,
   then shows its stage, a progress bar, the job, chunk and time so far, and its newest preview frame. Click a picture to
   see it full screen: ← and → step through every picture in the chat, **download** saves it, Esc closes.
4. Rendering a production's chapters, rerolling a shot, finishing, cancelling a run and deleting wait for you:
   **Allow** or **Decline**. Sending a new message instead declines it.
5. **Stop** cancels the reply and any render the chat queued; a run the chat was only following goes on.
6. While the model works, write the next message and press **Queue** (or Enter): it waits under the thread, dashed,
   and is sent by itself once the reply and its tool calls are over. Several queued messages go one at a time, in order:
   each gets its own reply and tool calls, and the next is sent when those are over. **edit** takes one back into
   the box and **×** drops it. They survive closing the page. A reply you stopped, or one that failed, leaves them
   waiting: **send now** sends the first and the rest follow, and so does sending a new message, which joins the
   end of the queue. A call waiting for **Allow** holds them until you answer it.
7. **context** under the title is how full the model's memory of the chat is. Past the mark, the next reply first
   summarises the chat, keeping your newest two messages and what followed them as they were; **compact** asks for
   that now, for example before changing subject. Older messages stay on the page, dimmed above a divider that
   holds the summary, and the model can still see an old picture again by its path. When your newest messages
   alone carry more pictures than it holds, about 100 at 1 MP, it gets their paths instead of seeing them; send big
   batches in parts of 40 or so to have each one seen.
8. On a phone, **☰** beside the title opens the list of chats. Enter there makes a new line and **Send** sends;
   swipe left or right on a full-screen picture to step through them.

The model makes pictures and clips without asking, looks at each result and says what is wrong with it, and makes
one again only when told to. The same call with the same arguments (the same photos and prompt, say) runs at most twice after one of your messages; a third stops the chat, which then waits for you to say how to go on. Web search goes through the search engines'
own pages; when they refuse, the chat gives a link to search in your browser, and you drop what you pick into it.

Over MCP: the same tools, called by your own agent; `search_images`, `fetch_image` and `search_web` are the chat's only.

# Change how much the chat thinks
Each chat keeps its own thinking settings, so two chats can be compared side by side.

In the page:
1. Open the chat, then **thinking** under the title. It shows the effort, the budget, and whether past thinking is
   dropped.
2. **effort**: **off**, **low** (the default), **medium** or **xhigh**. Changing it in a chat that is under way makes
   the next reply read the whole chat again, which is slow on a long one.
3. **budget**: the most tokens one thought may run to, 512 to 32,768, 4,096 by default. A thought that reaches it is
   closed there and the reply is written. The budget is held out of the context on every reply.
4. **keep past thinking**: on by default. Off, a finished turn's thought leaves the prompt once you send your next
   message; a turn still calling tools keeps its own. The chat fills more slowly, and the first reply after each of
   your messages reads that turn's tool results again.

Changes apply from the next reply. Over the OpenAI-compatible endpoint, `reasoning_effort` in the request sets the
effort instead.

# Use the VLM from other tools
Chat with the VLM (talk to the model), or reach difflab from another program.

- **Chat** tab: a conversation with the VLM, pictures included, that acts through difflab's tools; its reply waits
  its turn on the card.
- A model pushed off the card by another stays in the computer's memory while there is room, keeping 8 GB free
  (`DIFFLAB_HOST_RESERVE_GB`), and loads back from there, **from RAM** in its loading step. The VLM is not kept.
  The copy is dropped as soon as anything else needs the memory, and none is kept for 10 minutes after.
- After 10 minutes with no job, every model leaves the card and memory (`DIFFLAB_IDLE_RELEASE_MINUTES`), so the
  first reply or job after a pause loads its model again, about 8 s for the VLM.
- 2 GB of the card is never used, so a desktop drawn on it keeps room for its own buffers
  (`DIFFLAB_DISPLAY_RESERVE_GB`; 0 on a card with no monitor attached).
- **OpenAI-compatible API** at `/v1/chat/completions` and `/v1/models`: streaming, tool calls and reasoning
  content. The API key is the server's token, when it has one.
- **MCP** at `/mcp`: these tools. Same token, as a bearer header.
