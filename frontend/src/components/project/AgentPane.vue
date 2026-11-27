<script setup lang="ts">
import DOMPurify from 'dompurify'
import { marked } from 'marked'
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { useRouter } from 'vue-router'
import {
  chatAllow,
  chatStop,
  chatUndoReply,
  listChats,
  outputUrl,
  projectFile,
  projectVersionOf,
  readChat,
  sayInChat,
  startProjectChat,
  thumbUrl,
  upload,
  type Asset,
  type Chat,
  type ChatMessage,
  type ChatSummary,
} from '../../api'
import { diff, type DiffLine } from '../../diff'
import { endOf, kept, reread } from '../../thread'

const props = defineProps<{ slug: string; open: string; selection: () => string }>()
const emit = defineEmits<{ changed: [] }>()
const router = useRouter()

const POLL_MS = 400
const CONTEXT_END = '\n\n---\n\n'
const chats = ref<ChatSummary[]>([])
const chat = shallowRef<Chat | null>(null)
const text = ref('')
const attached = ref<Asset[]>([])
const failure = ref('')
const busy = ref(false)
const thread = ref<HTMLElement | null>(null)
const diffs = ref<Record<string, DiffLine[] | string>>({})
let timer: ReturnType<typeof setTimeout> | undefined
const end = endOf(thread)

const pending = computed(() => chat.value?.messages.some((m) => ['queued', 'writing'].includes(m.state)) ?? false)
const rendered = (s: string) => DOMPurify.sanitize(marked.parse(s, { async: false, gfm: true, breaks: true }))
const said = (m: ChatMessage) => (m.role === 'user' ? (m.text.split(CONTEXT_END).at(-1) ?? m.text) : m.text)
const context = (m: ChatMessage) => (m.role === 'user' && m.text.includes(CONTEXT_END) ? m.text.split(CONTEXT_END)[0] : '')

async function act<T>(work: () => Promise<T>): Promise<T | undefined> {
  failure.value = ''
  busy.value = true
  try {
    return await work()
  } catch (error) {
    failure.value = String(error instanceof Error ? error.message : error)
    return undefined
  } finally {
    busy.value = false
  }
}

async function load() {
  chats.value = await listChats(props.slug).catch(() => [])
  if (chats.value.length) await choose(chats.value[0].id)
  else chat.value = null
}

async function choose(id: number) {
  const found = await readChat(id).catch(() => null)
  if (found) show(found)
}

let changedSeen = ''
function show(read: Chat) {
  const found = kept(chat.value, read)
  if (found.id !== chat.value?.id) end.follow()
  const grew = found.messages.length !== chat.value?.messages.length || found.messages.at(-1)?.text !== chat.value?.messages.at(-1)?.text
  chat.value = found
  if (grew) void nextTick(end.toEnd)
  const stamp = JSON.stringify(found.steps)
  if (stamp !== changedSeen) {
    changedSeen = stamp
    emit('changed')
  }
  clearTimeout(timer)
  if (pending.value || found.messages.some((m) => m.state === 'writing')) timer = setTimeout(poll, POLL_MS)
}

async function poll() {
  if (!chat.value) return
  const id = chat.value.id
  const found = await reread(chat.value).catch(() => null)
  if (found && chat.value?.id === id) show(found)
  else timer = setTimeout(poll, POLL_MS * 3)
}

watch(() => props.slug, load, { immediate: true })
onBeforeUnmount(() => clearTimeout(timer))

const fresh = () =>
  act(async () => {
    const made = await startProjectChat(props.slug)
    chats.value = [made, ...chats.value]
    show(made)
  })

async function send() {
  const words = text.value.trim()
  if ((!words && !attached.value.length) || busy.value) return
  await act(async () => {
    if (!chat.value) show(await startProjectChat(props.slug))
    const id = chat.value!.id
    const found = await sayInChat(id, words, attached.value.map((a) => a.path), pending.value, props.open, props.selection())
    text.value = ''
    attached.value = []
    end.follow()
    show(found)
  })
}

function keyed(event: KeyboardEvent) {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    void send()
  }
}

async function attach(event: Event) {
  const chosen = [...((event.target as HTMLInputElement).files ?? [])]
  if (!chosen.length) return
  await act(async () => {
    attached.value = [...attached.value, ...(await upload(chosen))]
  })
}

const allow = (message: ChatMessage, allowed: boolean) =>
  act(async () => {
    if (chat.value) show(await chatAllow(chat.value.id, message.id, allowed))
  })
const stop = () =>
  act(async () => {
    if (chat.value) show(await chatStop(chat.value.id))
  })
const undo = (reply: ChatMessage) =>
  act(async () => {
    if (!chat.value) return
    const found = await chatUndoReply(chat.value.id, reply.id)
    show(found)
    emit('changed')
  })

/** The reply a tool message belongs to: the newest answer before it. */
function replyOf(message: ChatMessage): ChatMessage | undefined {
  return [...(chat.value?.messages ?? [])].reverse().find((m) => m.role === 'assistant' && m.id < message.id)
}

const WRITES = new Set(['write', 'edit'])
async function showDiff(message: ChatMessage) {
  const path = String(message.calls[0]?.arguments.path ?? '')
  const key = `${message.id}`
  if (diffs.value[key]) {
    const next = { ...diffs.value }
    delete next[key]
    diffs.value = next
    return
  }
  const reply = replyOf(message)
  const step = reply && chat.value?.steps[String(reply.id)]?.step
  try {
    const before = step ? (await projectVersionOf(props.slug, step, path)).text ?? '' : ''
    const after = (await projectFile(props.slug, path)).text
    diffs.value = { ...diffs.value, [key]: diff(before, after) }
  } catch (error) {
    diffs.value = { ...diffs.value, [key]: String(error instanceof Error ? error.message : error) }
  }
}

const argsOf = (m: ChatMessage) => {
  const given = { ...(m.calls[0]?.arguments ?? {}) }
  delete given.content
  return Object.entries(given)
    .map(([k, v]) => `${k}: ${typeof v === 'string' ? (v.length > 60 ? `${v.slice(0, 60)}…` : v) : JSON.stringify(v)}`)
    .join(' · ')
}
const mediaUrl = (path: string) => (path.startsWith('/') ? `/uploads/${path.split('/').pop()}` : outputUrl(path))
const isVideo = (path: string) => /\.(mp4|mov|webm)$/i.test(path)

/** What a message is drawn from besides itself: `v-memo` skips the ones where none of it moved. */
function drawnFrom(m: ChatMessage): unknown[] {
  const step = chat.value?.steps[String(m.id)]
  return [m, diffs.value[String(m.id)], step?.step, step?.files.length, (!!step || m.state === 'asking') && busy.value]
}
const openPath = (path: string) => router.push(`/projects/${props.slug}/${path}`)
</script>

<template>
  <section class="agent">
    <header class="head">
      <strong>Agent</strong>
      <select v-if="chats.length > 1" :value="chat?.id" @change="choose(Number(($event.target as HTMLSelectElement).value))">
        <option v-for="c in chats" :key="c.id" :value="c.id">{{ c.title || `chat ${c.id}` }}</option>
      </select>
      <button class="quiet" :disabled="busy" @click="fresh">New chat</button>
    </header>
    <div ref="thread" class="thread" @scroll.passive="end.scrolled" @load.capture="end.toEnd" @loadedmetadata.capture="end.toEnd">
      <p v-if="!chat?.messages.length" class="muted">
        The project's agent drafts, edits, makes and checks through the files. Ask it to prepare the film, or point at
        what is off.
      </p>
      <div v-for="m in chat?.messages ?? []" :key="m.id" v-memo="drawnFrom(m)" class="turn">
        <div v-if="m.role === 'user'" class="user">
          <div class="said">{{ said(m) }}</div>
          <div v-if="context(m)" class="context mono">{{ context(m).split('\n')[0] }}</div>
          <div v-if="m.media.length" class="media"><img v-for="p in m.media" :key="p" :src="thumbUrl(p)" alt="" loading="lazy" decoding="async" /></div>
        </div>
        <div v-else-if="m.role === 'assistant'" class="assistant">
          <details v-if="m.thinking" class="thought"><summary class="muted">thought</summary><pre>{{ m.thinking }}</pre></details>
          <div v-if="m.text" class="words" v-html="rendered(m.text)" />
          <span v-if="m.state === 'queued'" class="muted">waiting for the card…</span>
          <span v-else-if="m.state === 'writing' && !m.text" class="muted">writing…</span>
          <span v-if="m.state === 'failed'" class="fail">{{ m.error }}</span>
          <div v-if="chat?.steps[String(m.id)]" class="changed">
            <span class="muted">changed {{ chat.steps[String(m.id)].files.length }} file(s)</span>
            <button class="quiet" :disabled="busy" title="put back every file this reply changed" @click="undo(m)">Undo</button>
          </div>
        </div>
        <div v-else class="tool" :class="m.state">
          <div class="call mono">
            <strong>{{ m.calls[0]?.name }}</strong>
            <a
              v-if="m.calls[0]?.arguments.path && WRITES.has(m.calls[0].name)"
              href="#"
              @click.prevent="openPath(String(m.calls[0].arguments.path))"
              >{{ m.calls[0].arguments.path }}</a
            >
            <span v-else class="muted">{{ argsOf(m) }}</span>
            <button v-if="WRITES.has(m.calls[0]?.name ?? '') && m.state === 'done'" class="quiet" @click="showDiff(m)">diff</button>
          </div>
          <template v-if="diffs[String(m.id)]">
            <pre v-if="typeof diffs[String(m.id)] === 'string'" class="fail">{{ diffs[String(m.id)] }}</pre>
            <pre v-else class="diff mono"><span v-for="(l, i) in diffs[String(m.id)] as DiffLine[]" :key="i" :class="l.kind === '+' ? 'add' : l.kind === '-' ? 'cut' : ''">{{ l.kind }} {{ l.text }}
</span></pre>
          </template>
          <details v-if="m.text && m.state !== 'asking'"><summary class="muted">{{ m.state === 'writing' ? 'waiting on its run…' : 'answer' }}</summary><pre>{{ m.text }}</pre></details>
          <div v-if="m.state === 'asking'" class="ask">
            <span>{{ m.text }}</span>
            <button class="primary" :disabled="busy" @click="allow(m, true)">Allow</button>
            <button :disabled="busy" @click="allow(m, false)">Decline</button>
          </div>
          <span v-if="m.state === 'failed'" class="fail">{{ m.error }}</span>
          <div v-if="m.media.length" class="media">
            <template v-for="p in m.media" :key="p">
              <video v-if="isVideo(p)" :src="mediaUrl(p)" :poster="thumbUrl(p)" controls preload="none" />
              <img v-else :src="thumbUrl(p)" alt="" loading="lazy" decoding="async" />
            </template>
          </div>
        </div>
      </div>
    </div>
    <p v-if="failure" class="fail pad">{{ failure }}</p>
    <footer class="composer">
      <div v-if="attached.length" class="attached muted">{{ attached.map((a) => a.name).join(', ') }}</div>
      <textarea v-model="text" rows="3" :placeholder="open ? `about ${open}…` : 'message…'" @keydown="keyed" />
      <div class="row">
        <label class="quiet attach">attach<input type="file" multiple accept="image/*,video/*" @change="attach" /></label>
        <span class="muted">{{ pending ? 'working…' : '' }}</span>
        <button v-if="pending" :disabled="busy" @click="stop">Stop</button>
        <button class="primary" :disabled="busy || (!text.trim() && !attached.length)" @click="send">{{ pending ? 'Queue' : 'Send' }}</button>
      </div>
    </footer>
  </section>
</template>

<style scoped>
.agent {
  display: flex;
  flex-direction: column;
  min-height: 0;
  height: 100%;
  border-left: 1px solid var(--line);
}
.head {
  display: flex;
  gap: var(--space-1);
  align-items: center;
  padding: var(--space-1) var(--space-2);
  border-bottom: 1px solid var(--line);
  min-height: 40px;
  font-size: var(--text-sm);
}
.head select {
  max-width: 50%;
}
.head button {
  margin-left: auto;
}
.thread {
  flex: 1;
  overflow: auto;
  padding: var(--space-2);
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  font-size: var(--text-sm);
}
.turn {
  display: contents;
}
.turn > * {
  content-visibility: auto;
  contain-intrinsic-size: auto 80px;
  /* A skipped message has no content to hold its height, and the column shrank it to nothing. */
  flex-shrink: 0;
}
.user {
  align-self: flex-end;
  max-width: 90%;
  background: var(--raised);
  border-radius: var(--radius-card);
  padding: var(--space-1) var(--space-2);
}
.said {
  white-space: pre-wrap;
}
.context {
  font-size: var(--text-xs);
  color: var(--dim);
  margin-top: 4px;
}
.words :deep(p) {
  margin: 0 0 6px;
}
.tool {
  border: 1px solid var(--line);
  border-radius: var(--radius-card);
  padding: 6px var(--space-1);
  font-size: var(--text-xs);
}
.tool.failed {
  border-color: var(--fail);
}
.tool.asking {
  border-color: var(--warn);
}
.call {
  display: flex;
  gap: var(--space-1);
  align-items: baseline;
  flex-wrap: wrap;
}
.call button {
  margin-left: auto;
  padding: 0 6px;
}
.tool pre,
.thought pre {
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 260px;
  overflow: auto;
  margin: 4px 0 0;
}
.diff .add {
  color: var(--done);
  display: block;
}
.diff .cut {
  color: var(--fail);
  display: block;
}
.ask {
  display: flex;
  gap: var(--space-1);
  align-items: center;
  flex-wrap: wrap;
  margin-top: 4px;
}
.changed {
  display: flex;
  gap: var(--space-1);
  align-items: center;
  font-size: var(--text-xs);
}
.media {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
  margin-top: 4px;
}
.media img,
.media video {
  max-width: 180px;
  max-height: 140px;
  border-radius: 4px;
}
.composer {
  border-top: 1px solid var(--line);
  padding: var(--space-1) var(--space-2);
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.composer textarea {
  resize: vertical;
  font-size: var(--text-sm);
}
.row {
  display: flex;
  gap: var(--space-1);
  align-items: center;
}
.row .primary {
  margin-left: auto;
}
.attach {
  cursor: pointer;
  font-size: var(--text-xs);
}
.attach input {
  display: none;
}
.fail {
  color: var(--fail);
}
.pad {
  padding: 0 var(--space-2);
}
</style>
