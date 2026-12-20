"""Chats as data, for the process that serves the page. A reply is queued as a run; the worker writes it."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from difflab import config, prompts, store
from difflab.api import harness, runs
from difflab.store import chats
from difflab.work import queue

TITLE_WORDS = 8


def listing() -> list[dict[str, Any]]:
    with store.connect() as connection:
        return [_summary(one) for one in chats.chats(connection)]


def start() -> dict[str, Any]:
    with store.connect() as connection:
        made = chats.add_chat(connection)
    return one(made.id) or {}


def one(chat_id: int, after: int = 0) -> dict[str, Any] | None:
    """With `after`, only the messages from that id on, and `before` counts the ones left out."""
    with store.connect() as connection:
        found = chats.chat(connection, chat_id)
        if found is None:
            return None
        said = chats.messages(connection, chat_id)
        # A run that ended without settling its answer (the process died, or it was cancelled before it began)
        # never will: the answer is closed here rather than left waiting.
        for message in said:
            if message.role == chats.TOOL:
                continue  # `harness.advance` answers a call once its run has settled
            if message.state in chats.PENDING and (message.run_id is None or runs.gone(message.run_id)):
                chats.write(connection, message.id, state=chats.FAILED, error="the run ended without an answer")
        said = chats.messages(connection, chat_id)
        queued = chats.queued(connection, chat_id)
    return {
        **_summary(found),
        "system": found.system,
        "summary": found.summary,
        "summary_through": found.summary_through,
        "compact_next": found.compact_next,
        "effort": found.effort,
        "think_tokens": found.think_tokens,
        "keep_thinking": found.keep_thinking,
        "context": {
            "used": next((m.tokens for m in reversed(said) if m.tokens and m.id > found.summary_through), 0),
            "total": config.VLM_CONTEXT_TOKENS,
            "compacts_at": config.CHAT_COMPACT_TOKENS,
        },
        "default_system": prompts.CHAT_SYSTEM_PROMPT,
        "messages": [message.data() for message in said if message.id >= after],
        "before": sum(message.id < after for message in said),
        "queued": [waiting.data() for waiting in queued],
    }


EFFORTS = ("", "low", "medium", "xhigh")  # the template's three; '' does not think
THINK_TOKENS = (512, 32768)


def update(chat_id: int, fields: dict[str, Any]) -> dict[str, Any]:
    changes: dict[str, str | int] = {name: str(fields[name]) for name in ("title", "system") if name in fields}
    if "effort" in fields:
        if fields["effort"] not in EFFORTS:
            raise ValueError(f"effort {fields['effort']!r}: one of {', '.join(map(repr, EFFORTS))}")
        changes["effort"] = fields["effort"]
    if "think_tokens" in fields:
        tokens = int(fields["think_tokens"])
        if not THINK_TOKENS[0] <= tokens <= THINK_TOKENS[1]:
            raise ValueError(f"thinking budget {tokens}: between {THINK_TOKENS[0]} and {THINK_TOKENS[1]} tokens")
        changes["think_tokens"] = tokens
    if "keep_thinking" in fields:
        changes["keep_thinking"] = int(bool(fields["keep_thinking"]))
    with store.connect() as connection:
        chats.update_chat(connection, chat_id, **changes)
    return _found(chat_id)


def delete(chat_id: int) -> None:
    stop(chat_id)
    with store.connect() as connection:
        chats.delete_chat(connection, chat_id)


def say(chat_id: int, text: str, media: list[str], queue: bool = False) -> dict[str, Any]:
    """The person's message, and a reply to it queued. With `queue`, a chat still working keeps the message until
    it is done, where it would otherwise refuse it; so does one with messages still queued, whose oldest is said
    instead."""
    text = text.strip()
    if not text and not media:
        raise ValueError("say something, or attach something")
    files = [_under_output(name) for name in media]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise ValueError(f"no such file: {', '.join(missing)}")
    paths = [str(path) for path in files]
    with store.connect() as connection, store.transaction(connection):
        kept = queue and _working(connection, chat_id)
        if kept:
            chats.queue(connection, chat_id, text, paths)
        else:
            harness.decline(connection, chat_id)
            found = _open(connection, chat_id)
            if chats.queued(connection, chat_id):
                chats.queue(connection, chat_id, text, paths)
                chats.say_queued(connection, chat_id)
            else:
                chats.add_message(connection, chat_id, chats.USER, text, paths)
            if not found.title:
                title = " ".join(text.split()[:TITLE_WORDS]) or files[0].name
                chats.update_chat(connection, chat_id, title=title)
    return _found(chat_id) if kept else _answer(chat_id)


def unqueue(chat_id: int, queued_id: int) -> dict[str, Any]:
    with store.connect() as connection:
        chats.unqueue(connection, chat_id, queued_id)
    return _found(chat_id)


def send_queued(chat_id: int) -> dict[str, Any]:
    """The oldest queued message said now, for a chat that was stopped or failed with them still waiting."""
    with store.connect() as connection, store.transaction(connection):
        _open(connection, chat_id)
        harness.decline(connection, chat_id)
        if not harness.deliver(connection, chat_id):
            raise ValueError("nothing is queued")
    return _found(chat_id)


def again(chat_id: int) -> dict[str, Any]:
    """The last answer, written afresh."""
    with store.connect() as connection, store.transaction(connection):
        _open(connection, chat_id)
        said = chats.messages(connection, chat_id)
        if not said or said[-1].role != chats.ASSISTANT:
            raise ValueError("there is no answer to write again")
        chats.delete_after(connection, chat_id, said[-1].id)
    return _answer(chat_id)


def rewind(chat_id: int, message_id: int) -> dict[str, Any]:
    """The conversation as it was before this message, so it can be said differently."""
    with store.connect() as connection, store.transaction(connection):
        _open(connection, chat_id)
        chats.delete_after(connection, chat_id, message_id)
    return _found(chat_id)


def stop(chat_id: int) -> None:
    """A run a tool call only follows goes on; one it queued is cancelled."""
    with store.connect() as connection:
        pending = [one for one in chats.messages(connection, chat_id) if one.state in (*chats.PENDING, chats.ASKING)]
    for message in pending:
        follows = message.role == chats.TOOL and message.calls and message.calls[0].get("follows")
        if message.run_id and not follows:
            runs.control(message.run_id, {"cmd": "cancel"})
        if message.state in (chats.QUEUED, chats.ASKING) or message.role == chats.TOOL:
            with store.connect() as connection:
                chats.write(connection, message.id, state=chats.STOPPED)


def compact(chat_id: int) -> dict[str, Any]:
    """The next reply summarises the chat first, keeping its newest messages as said."""
    with store.connect() as connection:
        if chats.chat(connection, chat_id) is None:
            raise LookupError("no such chat")
        chats.update_chat(connection, chat_id, compact_next=1)
    return _found(chat_id)


def allow(chat_id: int, message_id: int, allowed: bool) -> dict[str, Any]:
    harness.allow(chat_id, message_id, allowed)
    return _found(chat_id)


def _answer(chat_id: int) -> dict[str, Any]:
    with store.connect() as connection, store.transaction(connection):
        found = _open(connection, chat_id)
        answer = chats.add_message(connection, chat_id, chats.ASSISTANT, state=chats.QUEUED)
        chats.write(connection, answer.id, run_id=queue.enqueue_chat(connection, answer.id, found.title))
    return _found(chat_id)


def _open(connection: sqlite3.Connection, chat_id: int) -> chats.Chat:
    found = chats.chat(connection, chat_id)
    if found is None:
        raise LookupError("no such chat")
    if _working(connection, chat_id):
        raise ValueError("a reply is still being written: stop it first")
    return found


def _working(connection: sqlite3.Connection, chat_id: int) -> bool:
    return any(one.state in chats.PENDING for one in chats.messages(connection, chat_id))


def _found(chat_id: int) -> dict[str, Any]:
    found = one(chat_id)
    if found is None:
        raise LookupError("no such chat")
    return found


def _summary(chat: chats.Chat) -> dict[str, Any]:
    return {
        "id": chat.id,
        "title": chat.title,
        "created": chat.created_at,
        "updated": chat.updated_at,
    }


def _under_output(name: str) -> Path:
    given = Path(name)
    return given if given.is_absolute() else config.OUTPUT_DIR / given
