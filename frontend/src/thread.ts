import { onBeforeUnmount, type Ref } from 'vue'
import { readChat, type Chat, type ChatMessage } from './api'

const UNSETTLED = ['queued', 'writing', 'asking']

const same = (a: ChatMessage, b: ChatMessage) =>
  a.text === b.text &&
  a.thinking === b.thinking &&
  a.state === b.state &&
  a.error === b.error &&
  a.run === b.run &&
  a.tokens === b.tokens &&
  JSON.stringify([a.media, a.calls]) === JSON.stringify([b.media, b.calls])

/** `found` with every message that did not change kept as the object `was` held: a thread memoised on its
 *  messages then redraws only the others. On a 258-message chat at a quarter of a desktop's speed a keystroke
 *  cost 105 ms and a streamed reply 440 ms of every second while every message was redrawn. */
export function kept(was: Chat | null, found: Chat): Chat {
  if (was?.id !== found.id) return found
  const old = new Map(was.messages.map((m) => [m.id, m]))
  return {
    ...found,
    messages: found.messages.map((m) => {
      const held = old.get(m.id)
      return held && same(held, m) ? held : m
    }),
  }
}

/** The chat read again. While a reply is written only the newest answer and what follows it can change (a
 *  rewind is refused until it is over), so only those are asked for: the whole of a 258-message chat is 674 KB. */
export async function reread(was: Chat): Promise<Chat> {
  const moving = was.messages.filter((m) => UNSETTLED.includes(m.state)).map((m) => m.id)
  const answer = was.messages.filter((m) => m.role === 'assistant').at(-1)?.id
  const working = was.messages.some((m) => m.state === 'queued' || m.state === 'writing')
  const from = Math.min(...moving, answer ?? Infinity)
  if (!working || !Number.isFinite(from)) return kept(was, await readChat(was.id))
  const tail = await readChat(was.id, from)
  const head = was.messages.filter((m) => m.id < from)
  if (tail.before !== head.length) return kept(was, await readChat(was.id))
  return kept(was, { ...tail, before: 0, messages: [...head, ...tail.messages] })
}

const STILL_FRAMES = 3
const SETTLE_FRAMES = 30
const OWN_SCROLL_MS = 200
const NEAR_PX = 120

/** Keeps a thread at its end while it is read there. A picture that loads late grows it under the reader, and a
 *  message skipped off screen (`content-visibility`) is drawn at its real height a frame after a jump brings it
 *  near, which moves the end again: the jump is repeated until the end holds still. */
export function endOf(thread: Ref<HTMLElement | null>) {
  let atEnd = true
  let jumpedAt = 0
  let settling = 0
  function toEnd(still = 0, left = SETTLE_FRAMES) {
    cancelAnimationFrame(settling)
    const el = thread.value
    if (!atEnd || !el) return
    const off = el.scrollHeight - el.scrollTop - el.clientHeight > 1
    if (off) el.scrollTo({ top: el.scrollHeight })
    jumpedAt = performance.now()
    const quiet = off ? 0 : still + 1
    if (quiet < STILL_FRAMES && left > 0) settling = requestAnimationFrame(() => toEnd(quiet, left - 1))
  }
  onBeforeUnmount(() => cancelAnimationFrame(settling))
  return {
    scrolled() {
      const el = thread.value
      if (el && performance.now() - jumpedAt > OWN_SCROLL_MS) atEnd = el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_PX
    },
    toEnd: () => toEnd(),
    follow() {
      atEnd = true
    },
  }
}
