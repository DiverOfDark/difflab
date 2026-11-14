"""Speech to timed text, and how much of a scripted line a transcript says."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np

from difflab.core import hub
from difflab.core.settings import SpeechSettings

RATE = 16_000
_held: dict[str, Any] = {}
_guard = threading.Lock()


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


def audio(path: Path) -> np.ndarray:
    """The file's sound as 16 kHz mono float32; empty when it has no sound."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        chunks = [
            out.to_ndarray().reshape(-1) for frame in container.decode(audio=0) for out in resampler.resample(frame)
        ]
        chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def _pipe(settings: SpeechSettings) -> Any:
    import torch
    from transformers import pipeline

    with _guard:
        held = _held.get(settings.checkpoint)
        if held is None:
            folder = hub.Checkpoint.parse(settings.checkpoint).fetch()
            dtype = torch.float16 if settings.device == "cuda" else torch.float32
            held = pipeline(
                "automatic-speech-recognition", model=str(folder), torch_dtype=dtype, device=settings.device
            )
            _held.clear()
            _held[settings.checkpoint] = held
        return held


def transcribe(path: Path, settings: SpeechSettings) -> list[Segment]:
    sound = audio(path)
    if sound.size < RATE // 10 or float(np.abs(sound).max(initial=0.0)) < 1e-4:
        return []
    found = _pipe(settings)({"raw": sound, "sampling_rate": RATE}, return_timestamps=True, chunk_length_s=30)
    out = []
    for chunk in found.get("chunks") or [{"timestamp": (0.0, sound.size / RATE), "text": found.get("text", "")}]:
        start, end = chunk["timestamp"]
        text = " ".join(str(chunk["text"]).split())
        if text:
            out.append(Segment(float(start or 0.0), float(end if end is not None else sound.size / RATE), text))
    return out


def words(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def share(line: str, heard: str) -> float:
    """The share of a line's words found in order in what was heard: 1.0 when every word was said."""
    wanted, said = words(line), words(heard)
    if not wanted:
        return 1.0
    at, found = 0, 0
    for word in wanted:
        try:
            at = said.index(word, at) + 1
            found += 1
        except ValueError:
            continue
    return found / len(wanted)
