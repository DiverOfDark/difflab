<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { noteProject, outputUrl, projectTimeline, type ProjectTimeline } from '../../api'
import { mmss, timecode } from '../../production'
import ShotTimeline, { type Zoom } from '../shots/ShotTimeline.vue'

const props = defineProps<{
  slug: string
  /** A chapter's stem, or '' for the whole film. */
  chapter: string
  /** The open shot file, selected on the timeline. */
  focus: string
  /** Whether the viewer shows above the timeline; docked under a shot's file, the timeline alone. */
  viewer: boolean
  version: string
}>()
const emit = defineEmits<{ open: [path: string]; noted: [said: string] }>()

const timeline = ref<ProjectTimeline | null>(null)
const failed = ref('')
async function load() {
  try {
    const found = await projectTimeline(props.slug, props.chapter)
    if (JSON.stringify(found) !== JSON.stringify(timeline.value)) timeline.value = found
    failed.value = ''
  } catch (error) {
    failed.value = String(error instanceof Error ? error.message : error)
  }
}
watch(() => [props.slug, props.chapter, props.version], load, { immediate: true })

const shots = computed(() => timeline.value?.shots ?? [])
const starts = computed(() => {
  let at = 0
  return shots.value.map((s) => {
    const here = at
    at += s.seconds
    return here
  })
})
const total = computed(() => shots.value.reduce((n, s) => n + s.seconds, 0))
const index = ref(0)
watch(
  () => [props.focus, shots.value.length],
  () => {
    const i = shots.value.findIndex((s) => s.path === props.focus)
    if (i >= 0 && i !== index.value) select(i)
  },
  { immediate: true },
)
const light = computed(() => shots.value[index.value])
const zoom = ref<Zoom>('fit')
const playT = ref(0)
const clock = { get t() { return playT.value } }
const playing = ref(false)
const video = ref<HTMLVideoElement | null>(null)
const start = computed(() => starts.value[index.value] ?? 0)
/** Shots whose clip is stale: what the edits since it was made will render again. */
const stale = computed(() => new Set(shots.value.filter((s) => s.pipe[2] === 'stale').map((s) => s.id)))
const summary = computed(() => {
  const again = stale.value.size ? ` · ${stale.value.size} to render again` : ''
  return `${shots.value.length} shots · ${mmss(total.value)}${again}`
})

function select(i: number, t = starts.value[i]) {
  if (!shots.value[i]) return
  index.value = i
  playT.value = t ?? 0
}
let raf = 0
let last = 0
const clipEnd = (v: HTMLVideoElement, length: number) => Math.min(v.duration || length, length) - 0.02
function tick(now: number) {
  const dt = last ? (now - last) / 1000 : 0
  last = now
  const s = light.value
  if (!playing.value || !s) return
  const v = video.value
  const live = !!s.clip && !!v && v.readyState >= 2 && !v.error
  const t = live ? start.value + v!.currentTime : playT.value + dt
  const ended = live ? v!.ended || v!.currentTime >= clipEnd(v!, s.seconds) : t >= start.value + s.seconds
  if (ended) {
    if (index.value + 1 >= shots.value.length) {
      playing.value = false
      return
    }
    select(index.value + 1)
  } else if (Math.floor(t * 24) !== Math.floor(playT.value * 24)) playT.value = t
  raf = requestAnimationFrame(tick)
}
function toggle() {
  if (playing.value) {
    playing.value = false
    video.value?.pause()
    return
  }
  if (playT.value >= total.value - 0.05) select(0)
  playing.value = true
  last = 0
  void video.value?.play().catch(() => undefined)
  raf = requestAnimationFrame(tick)
}
onUnmounted(() => cancelAnimationFrame(raf))
function loaded() {
  const v = video.value
  if (!v) return
  v.currentTime = Math.max(0, playT.value - start.value)
  if (playing.value) void v.play().catch(() => undefined)
}
function seek(t: number) {
  const i = shots.value.findIndex((s, k) => t >= starts.value[k] && t < starts.value[k] + s.seconds)
  const k = i < 0 ? shots.value.length - 1 : i
  const same = k === index.value
  select(k, t)
  if (same && video.value && light.value?.clip) video.value.currentTime = t - starts.value[k]
  if (!props.viewer && shots.value[k]) emit('open', shots.value[k].path)
}

// --- off here ------------------------------------------------------------------------------------
const noting = ref(false)
const words = ref('')
const box = ref<number[] | null>(null)
const dragging = ref<number[] | null>(null)
const frame = ref<HTMLElement | null>(null)
const sending = ref(false)

function offHere() {
  playing.value = false
  video.value?.pause()
  noting.value = true
  box.value = null
}
function point(event: MouseEvent): number[] {
  const area = frame.value!.getBoundingClientRect()
  return [(event.clientX - area.left) / area.width, (event.clientY - area.top) / area.height].map((v) => Math.min(1, Math.max(0, v)))
}
function down(event: MouseEvent) {
  if (!noting.value) return
  dragging.value = point(event)
}
function move(event: MouseEvent) {
  if (!dragging.value) return
  const [x, y] = point(event)
  const [a, b] = dragging.value
  box.value = [Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)]
}
function up() {
  dragging.value = null
  if (box.value && (box.value[2] - box.value[0] < 0.02 || box.value[3] - box.value[1] < 0.02)) box.value = null
}
async function send() {
  const s = light.value
  if (!s?.clip || !words.value.trim()) return
  sending.value = true
  try {
    await noteProject(props.slug, s.path.replace('.shot.md', '.clip.mp4'), Math.max(0, playT.value - start.value), box.value, words.value)
    emit('noted', `noted on ${s.path} at ${(playT.value - start.value).toFixed(1)} s`)
    noting.value = false
    words.value = ''
    box.value = null
  } catch (error) {
    failed.value = String(error instanceof Error ? error.message : error)
  }
  sending.value = false
}
</script>

<template>
  <div class="film" :class="{ docked: !viewer }">
    <section v-if="viewer && light" class="viewer">
      <div ref="frame" class="frame" @mousedown.prevent="down" @mousemove="move" @mouseup="up" @mouseleave="up">
        <video v-if="light.clip" ref="video" :key="light.clip" :src="outputUrl(light.clip)" playsinline @loadeddata="loaded" />
        <img v-else-if="light.still" :src="outputUrl(light.still)" alt="" />
        <p v-else class="muted empty">nothing made for this shot yet</p>
        <div v-if="box" class="box" :style="{ left: `${box[0] * 100}%`, top: `${box[1] * 100}%`, width: `${(box[2] - box[0]) * 100}%`, height: `${(box[3] - box[1]) * 100}%` }" />
      </div>
      <div class="controls">
        <button @click="toggle">{{ playing ? 'Pause' : 'Play' }}</button>
        <a href="#" class="mono" @click.prevent="emit('open', light.path)">{{ light.path }}</a>
        <span class="mono muted">{{ timecode(playT) }} / {{ mmss(total) }}</span>
        <button v-if="light.clip && !noting" class="quiet off" title="pause and tell the agent what is off at this moment" @click="offHere">Off here</button>
      </div>
      <div v-if="noting" class="note">
        <span class="muted">what is off at {{ (playT - start).toFixed(1) }} s? drag a box on the frame to point at it</span>
        <input v-model="words" placeholder="the dog vanishes" @keydown.enter="send" />
        <button class="primary" :disabled="sending || !words.trim()" @click="send">Tell the agent</button>
        <button class="quiet" @click="noting = false">Cancel</button>
      </div>
    </section>
    <p v-if="failed" class="fail">{{ failed }}</p>
    <ShotTimeline
      v-if="timeline && shots.length"
      :shots="shots"
      :tracks="timeline.tracks"
      :starts="starts"
      :total="total"
      :open="index"
      :focus="null"
      :clock="clock"
      :summary="summary"
      :marked="stale"
      :zoom="zoom"
      @seek="seek"
      @zoom="zoom = $event"
    />
  </div>
</template>

<style scoped>
.film {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  padding: var(--space-2);
}
.film.docked {
  border-top: 1px solid var(--line);
  padding: var(--space-1) var(--space-2);
  max-height: 40vh;
  overflow: auto;
}
.frame {
  position: relative;
  background: #000;
  align-self: flex-start;
  max-width: 100%;
  user-select: none;
}
.frame video,
.frame img {
  display: block;
  max-width: 100%;
  max-height: 52vh;
}
.empty {
  padding: var(--space-4);
}
.box {
  position: absolute;
  border: 2px solid var(--warn);
  pointer-events: none;
}
.controls,
.note {
  display: flex;
  gap: var(--space-2);
  align-items: center;
  font-size: var(--text-sm);
  flex-wrap: wrap;
}
.controls button,
.note button {
  padding: 3px 12px;
}
.off {
  margin-left: auto;
}
.note input {
  flex: 1;
  min-width: 200px;
}
.fail {
  color: var(--fail);
}
</style>
