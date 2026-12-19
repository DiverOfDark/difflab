"""Paths, the machine, and what is loaded once per process; per-call knobs are in `core/settings.py`."""

import os
from pathlib import Path

from difflab.core.hub import Checkpoint

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"

# Qwen2.5-VL tokenizer for the editor's text encoder (not stored in the AIO file).
TOKENIZER = Checkpoint("Qwen/Qwen-Image", "75e0b4be04f60ec59a75f475837eced720f823b6", ("tokenizer/*",))

DEVICE = "cuda"

# Both video models compress space by 32, so a side that is not a multiple of it cannot be encoded; a
# model that ever wants coarser rounds again in its own pipeline.
CANVAS_ALIGN = 32

# What an edit keeps free beside the transformer blocks it holds resident: the highest card use seen
# across 25 edits run with every block streaming (2026-10-10/11), 7.41 GB in the VAE decode against
# 4.4-6.3 GB while denoising. CUDA context and VAE weights included, so it errs high by those.
EDIT_RESERVE_BYTES = int(7.5 * 1024**3)
# Qwen-Image-Edit 2509's model card: "optimal performance with 1 to 3 input images"; 2511 and the AIO built on it
# were trained the same way.
EDIT_MAX_PICTURES = 3
# The same for Qwen-Image 2.1. A 2 MP edit with a donor held 8.4 GB before the call (26 of 32 blocks resident
# at 10.5 GiB) and still ran out; streaming every block it peaked at 18.5 GB beside a 3.4 GB desktop
# (2026-10-25). Taken from that one edit, not a sweep: the all-streaming retry covers what it misses.
EDIT21_RESERVE_BYTES = 12 * 1024**3
# Qwen-Image 2.1's model card: "Support up to 10 reference images".
EDIT21_MAX_PICTURES = 10
# The area 2.1's references share, edited picture aside: three at a 2 MP output's own area. Their prefix K/V is
# 512 KiB a token, 11.7 GB here, and what does not fit the card waits in host RAM: three at 2 MP spilled 14 of 32
# layers (+6 GB RSS) and drew in 29 s against 30 s at 4 MP with nothing spilled; at cfg 4 the second cache spilled
# 46 of 64 layers and the worker peaked at 33.7 GB RSS (2026-10-29).
EDIT21_REFERENCE_MEGAPIXELS = 6.0
# What a block's K/V leaves free on the card for the rest of the prefill, per prefix token. Chosen, not derived:
# with it, 1 to 10 references at a 2 MP output peaked at 17.0-17.6 GB allocated, cfg 1 and 4 (2026-10-29).
EDIT21_PREFILL_BYTES_PER_TOKEN = 160 * 1024
# H3's chunk (`minimax_h3.config.MATMUL_CHUNK_TOKENS`); measured bit-identical to the unchunked SwiGLU.
EDIT21_MLP_CHUNK_TOKENS = 8192
# Ideogram 4.6's card sets no count, only 20,480 reference tokens (21 MP); ten is 2.1's, chosen for parity.
EDIT46_MAX_PICTURES = 10
# The area Ideogram 4.6's references share beside the edited picture, 2.1's. Measured 2026-12-11 at a 2 MP edit, 32 of
# 34 blocks resident: 1, 3 and 10 pictures denoised in 25, 30 and 43 s and peaked at 15.4, 16.5 and 18.5 GB. At ten,
# 0.6 MP each, "the cat from image 2" came back as the penguin from image 4.
EDIT46_REFERENCE_MEGAPIXELS = 6.0
# 2.1's; with it Ideogram held 32 of 34 blocks and peaked at 18.5 GB at most, ten pictures included (2026-12-11).
EDIT46_RESERVE_BYTES = 12 * 1024**3

FINISH_FPS = 60  # what RIFE retimes a finished chapter to; H3 draws 24
FINISH_MEGAPIXELS = 3840 * 2160 / 1e6  # what the ESRGAN enlarges it to


# The VLM (`models/exl3vl.py`): 16 full-attention layers of 4 KV heads at 256. Measured 2026-10-03: a plan repair
# peaks near 11k tokens on a 60 s take of five clips, and its answer grows ~640 tokens a clip; the clip judge takes a
# frame every half second (`judge.SAMPLED_EVERY`), and a chat grows by its tool rounds. At 8 bits a token is 34 KiB of
# cache and 2.1 KiB of draft cache, and ExLlamaV3 stages the window as fp16 for a long prefill, 4 KiB a token more
# (`Attention.autosplit_extra_measure`): 432 pages fill the 4.25 GiB a 64k fp16 cache and its draft did, loaded at
# 17.8 GB against fp16's 18.2. Greedy and unthinking against fp16 (2026-10-26): two tool choices, two facts hidden at
# 40.6k tokens and an 80-word picture description came out identical; a summary of the 40.6k first differed at
# character 485 of 601, one word for another. Rulings measured before then were measured on fp16.
VLM_KV_BITS = 8
VLM_CONTEXT_TOKENS = 432 * 256
# A tool round adds 1.8-2.3k tokens (a search with its sheet, a fetch, a picture or a five-frame clip with its run's
# summary) and one message allows 8 of them: past 70% a chat is summarised before its next reply, the newest two
# messages from the person and what followed them kept as said.
CHAT_COMPACT_TOKENS = VLM_CONTEXT_TOKENS * 7 // 10
CHAT_KEPT_TURNS = 2
# MTP proposals per step. Measured on the 3090 (tok/s, sampled at 0.7/0.8/20; a card call with one
# photo, a survey with two, 2k tokens of prose): none 36 / 36 / 36, 2 drafts 71 / 75 / 67, 3 drafts
# 80 / 88 / 74, 4 drafts 85 / 97 / 70, 5 drafts 96 / 114 / 68. JSON, which is all the director
# asks for, keeps accepting further out; prose stops gaining at 3. Each draft is another
# linear-attention state held per slot, ~150 MB.
VLM_DRAFT_TOKENS = 4
# The template's default is xhigh. Chat and free questions think at low; the director's JSON and every
# ruling do not think at all (`direct.ask`), and the writers of prose a model draws from think at medium.
# A thought that reaches VLM_THINK_TOKENS is closed there: asked for 60-80 words, it counted its draft
# word by word past 4,096 tokens and never answered (an opening frame, 2026-10-11).
VLM_REASONING_EFFORT = "low"
VLM_WRITING_EFFORT = "medium"
VLM_THINK_TOKENS = 4096
VLM_RECURRENT_CACHE_BYTES = 1024**3  # host RAM, for reusing a prefix's linear-attention state
# A mixture-of-experts VLM too large for the card keeps what experts fit beside this, the rest computed on the
# CPU from host RAM. Measured on a 125B one of 512 experts a layer at 2.18 bpw, 192 of them on a 24 GB card:
# 20.8 GiB with the KV cache above and the MTP head, before any picture.
VLM_MOE_RESERVE_BYTES = 6 * 1024**3
# Host RAM for images already embedded. A picture embedded afresh gets new placeholder token ids, so no
# prompt holding it ever matches the paged cache past it; a repair re-read the whole plan or clip. A
# 1280x736 frame is 920 tokens, ~9.4 MB: this holds one judged clip of 26 frames twice over.
VLM_EMBEDDING_CACHE_BYTES = 512 * 1024**2
# On NVMe, not RAM: only the openings prompts share (`Exl3VL.ask`'s system and steady images), each a
# ~150 MB linear-attention checkpoint plus 16 MB of KV a page. Read through the page cache, dropped after.
VLM_DISK_CACHE_DIR = OUTPUT_DIR / "kvcache"
# Each `+abliterate` model's refusal directions, found on its first load: 0.7 MB for a 40-layer model.
VLM_ABLITERATION_DIR = OUTPUT_DIR / "abliteration"
# fp8 checkpoints requantized to int8 once instead of on every load: 9.3 GB for Ideogram 4.6, whose conversion
# takes 158-163 s on the CPU (2026-12-11).
CONVERTED_DIR = OUTPUT_DIR / "converted"
VLM_DISK_CACHE_BYTES = 40 * 1024**3

# What a chat hands the VLM of its attachments. A photo at 1 MP is ~1k vision tokens; a video is a frame
# every CHAT_VIDEO_EVERY seconds, at most CHAT_VIDEO_FRAMES of them at ~400 tokens each.
CHAT_PHOTO_PIXELS = 1024 * 1024
CHAT_FRAME_PIXELS = 400_000
CHAT_VIDEO_EVERY = 1.0
CHAT_VIDEO_FRAMES = 24

# ComfyUI Image Saver Simple.
OUT_DIR = OUTPUT_DIR / "images"
VIDEO_DIR = OUTPUT_DIR / "videos"

DASHBOARD = True  # serve it whenever something runs; runs are recorded under RUNS_DIR either way
# These two read the environment, because a container is configured by its environment and nothing else -
# but the defaults are the same values, so pressing Run changes nothing.
DASHBOARD_HOST = os.environ.get("DIFFLAB_HOST", "0.0.0.0")  # LAN-reachable; "127.0.0.1" for this machine only
DASHBOARD_PORT = int(os.environ.get("DIFFLAB_PORT", "8765"))
RUNS_DIR = OUTPUT_DIR / "runs"
# Every request needs it once set, as a bearer header or the cookie `/auth` hands out: a pod's proxy URL
# is public.
TOKEN = os.environ.get("DIFFLAB_TOKEN", "")

# `work/watchdog.py`. RunPod sets RUNPOD_* on every pod; the desktop app sets the rest on the pod it
# creates. Off RunPod POD_ID is empty and nothing watches. The app passes the user's own key as well:
# RunPod does not document whether the pod-scoped key it injects may delete its own pod.
POD_ID = os.environ.get("RUNPOD_POD_ID", "")
POD_API_KEY = os.environ.get("DIFFLAB_RUNPOD_API_KEY") or os.environ.get("RUNPOD_API_KEY", "")
POD_IDLE_MINUTES = float(os.environ.get("DIFFLAB_IDLE_MINUTES", "5"))
POD_STUCK_MINUTES = float(os.environ.get("DIFFLAB_STUCK_MINUTES", "15"))
POD_USD_PER_HOUR = float(os.environ.get("DIFFLAB_USD_PER_HOUR", "0"))  # 0: unknown, so no spend limit
POD_SPEND_LIMIT_USD = float(os.environ.get("DIFFLAB_SPEND_LIMIT_USD", "5"))
POD_EXIT_WHEN_DONE = os.environ.get("DIFFLAB_EXIT_WHEN_DONE", "") == "1"
POD_ENDED = OUTPUT_DIR / "pod-ended.json"  # on the network volume, where the app reads why the last pod went
RUNS_KEEP = 10  # newest run directories kept whatever their age; final images and videos are kept
# `work/cleanup.py`, run by the worker between jobs. Blobs on 2026-10-11 were 22 G, 12 G of it handoff
# tails at ~37 MB a shot, and 28 G on 2026-10-23, all of it under a week old; a cache hit, or a job naming
# a blob, refreshes its mtime, so the age is since last use and the budget evicts least recently used.
CLEANUP_EVERY_HOURS = 6
# With no job for this long every model leaves the card and host RAM; the next job pays a cold load
# (the VLM's 16.5 GB averaged 8.0 s, read off NVMe at 1.9 GB/s).
IDLE_RELEASE_MINUTES = float(os.environ.get("DIFFLAB_IDLE_RELEASE_MINUTES", "10"))
# `core/hostcache.py`: evicted models stay in host RAM while this much more stays free for the desktop.
# Idle and through a VLM job (2026-10-26) the machine swapped out 0 pages in 10 s and memory PSI some
# avg10 read 0.00-0.01, so either limit is crossed only by real pressure.
HOST_RESERVE_BYTES = int(float(os.environ.get("DIFFLAB_HOST_RESERVE_GB", "8")) * 1024**3)
# A model a job needs, not a copy kept on the chance, may take RAM down to this. Measured loading a 125B MoE
# with 320 of 512 experts a layer on the CPU (2026-11-22): its 18.6 GB of experts took 22.1 GB of MemAvailable,
# the rest the expert workers' own processes; at the 5.6 GB left, memory PSI some avg10 peaked at 37% and was
# 7% a minute later as the desktop swapped. The zram swap was already 93% full, so its pages went to NVMe.
HOST_LOAD_RESERVE_BYTES = int(float(os.environ.get("DIFFLAB_HOST_LOAD_RESERVE_GB", "5")) * 1024**3)
VLM_MOE_HOST_OVERHEAD_BYTES = int(3.5 * 1024**3)
# Kept off-limits to torch on the card: with the monitors wired to it, KWin's scanout buffers live there even
# when it composites on another GPU. At 24,009 of 24,576 MiB taken (2026-12-16) every buffer allocation failed
# and the desktop froze until this process let go.
DISPLAY_RESERVE_BYTES = int(float(os.environ.get("DIFFLAB_DISPLAY_RESERVE_GB", "2")) * 1024**3)
HOST_WATCH_SECONDS = 1.0
HOST_SWAP_PAGES = 4096  # swapped out within one watch, 16 MB
HOST_CALM_SECONDS = 600.0
HOST_PRESSURE = 2.0  # memory PSI some avg10, percent
BLOB_KEEP_DAYS = 7
BLOB_KEEP_GB = float(os.environ.get("DIFFLAB_BLOB_KEEP_GB", "15"))
BLOB_KEEP_TOOLS = ("given", "director", "ruling")  # uploads, and VLM answers: small and slow to ask again
RUNS_KEEP_DAYS = 14
PRODUCTIONS_KEEP = 15  # newest by last edit or run, whatever their age
PRODUCTIONS_IDLE_DAYS = 7
BACKUPS_KEEP = 5
