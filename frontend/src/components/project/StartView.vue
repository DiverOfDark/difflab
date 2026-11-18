<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  deleteProjectFile,
  describeProject,
  draftProject,
  framesOf,
  labelPhoto,
  prepareProject,
  projectFile,
  projectFormat,
  projectMedia,
  projectStart,
  projectVersionOf,
  saveProjectFile,
  uploadToProject,
  type ProjectStart,
} from '../../api'
import { aspectsWith } from '../../production'

const props = defineProps<{ slug: string; version: string }>()
const emit = defineEmits<{ prepared: [] }>()

const start = ref<ProjectStart | null>(null)
const idea = ref('')
const ideaBase = ref('')
const feedback = ref('')
const failure = ref('')
const note = ref('')
const busy = ref(false)
const dragging = ref(false)
const KINDS = ['character', 'location', 'prop', 'style']

async function load() {
  try {
    const found = await projectStart(props.slug)
    const dirty = start.value && idea.value !== start.value.idea
    start.value = found
    if (!dirty) {
      idea.value = found.idea
      ideaBase.value = await projectFile(props.slug, 'idea.md').then((f) => f.sha).catch(() => '')
    }
  } catch (error) {
    failure.value = String(error instanceof Error ? error.message : error)
  }
}
watch(() => [props.slug, props.version], load, { immediate: true })

async function act(work: () => Promise<unknown>, said = '') {
  busy.value = true
  failure.value = ''
  try {
    await work()
    note.value = said
    await load()
  } catch (error) {
    failure.value = String(error instanceof Error ? error.message : error)
  }
  busy.value = false
}

const format = (field: string, value: unknown) => act(() => projectFormat(props.slug, { [field]: value }))
const label = (path: string, kind: string, name: string) => act(() => labelPhoto(props.slug, path, kind, name))
const remove = (path: string) => act(() => deleteProjectFile(props.slug, path))
const guess = () => act(() => describeProject(props.slug), 'the director is looking at the photos; the guesses fill in when it is done')
/** Every unlabelled photo labelled as the VLM guessed it: its kind, and the member it likely shows. */
const useGuesses = () =>
  act(async () => {
    for (const p of start.value?.photos ?? []) {
      if (p.kind || !p.guess.kind || !KINDS.includes(p.guess.kind)) continue
      await labelPhoto(props.slug, p.path, p.guess.kind, p.guess.likely?.[0] ?? '')
    }
  })
const guessed = computed(() => (start.value?.photos ?? []).some((p) => !p.kind && p.guess.kind && KINDS.includes(p.guess.kind)))
const frames = (path: string) => act(() => framesOf(props.slug, path), 'the video is in sharp frames beside it')
async function dropped(event: DragEvent) {
  dragging.value = false
  const chosen = [...(event.dataTransfer?.files ?? [])]
  if (chosen.length) await act(() => uploadToProject(props.slug, 'inbox', chosen))
}
async function picked(event: Event) {
  const chosen = [...((event.target as HTMLInputElement).files ?? [])]
  if (chosen.length) await act(() => uploadToProject(props.slug, 'inbox', chosen))
}

const dirty = computed(() => !!start.value && idea.value !== start.value.idea)
const saveIdea = () =>
  act(async () => {
    const saved = await saveProjectFile(props.slug, 'idea.md', idea.value, ideaBase.value)
    ideaBase.value = saved.sha
  })
async function round(withFeedback: boolean) {
  if (dirty.value) await saveIdea()
  await act(
    () => draftProject(props.slug, 'idea', '', false, withFeedback ? feedback.value : ''),
    'the director is rewriting the idea; the new version replaces the text when it is done',
  )
  feedback.value = ''
}
/** The text a round left: what the next step changed from, or the file now for the newest. */
async function use(step: string) {
  const rounds = start.value?.rounds ?? []
  const at = rounds.findIndex((r) => r.step === step)
  const newer = at > 0 ? rounds[at - 1] : null
  const text = newer ? (await projectVersionOf(props.slug, newer.step, 'idea.md')).text : start.value?.idea
  if (text != null) {
    idea.value = text
    await saveIdea()
  }
}
const questions = computed(() => start.value?.rounds[0]?.questions ?? [])
const labelled = computed(() => (start.value?.photos ?? []).filter((p) => p.kind && p.name).length + (start.value?.placed.length ?? 0))
const canPrepare = computed(() => !!idea.value.trim() && labelled.value > 0 && !busy.value)
const prepare = () =>
  act(async () => {
    if (dirty.value) await saveIdea()
    await prepareProject(props.slug)
    emit('prepared')
  }, 'prepared: the agent has been asked to prepare the film')
</script>

<template>
  <div v-if="start" class="start">
    <section class="card">
      <div class="head"><h5>Format</h5></div>
      <div class="body stacked">
        <label>title<input :value="start.format.title" @change="format('title', ($event.target as HTMLInputElement).value)" /></label>
        <label
          >engine
          <select :value="start.format.engine" @change="format('engine', ($event.target as HTMLSelectElement).value)">
            <option value="minimax-h3">MiniMax H3</option>
            <option value="ltx-2.5">LTX</option>
          </select>
        </label>
        <label
          >aspect
          <select :value="start.format.aspect" @change="format('aspect', ($event.target as HTMLSelectElement).value)">
            <option v-for="a in aspectsWith(start.format.aspect)" :key="a" :value="a">{{ a }}</option>
          </select>
        </label>
        <label
          >length (s)<input type="number" min="6" :value="start.format.target_seconds" @change="format('target_seconds', Number(($event.target as HTMLInputElement).value))"
        /></label>
        <label
          >shortest shot<input
            type="number"
            min="3"
            :value="start.format.shot_seconds[0]"
            @change="format('shot_seconds', [Number(($event.target as HTMLInputElement).value), start.format.shot_seconds[1]])"
        /></label>
        <label
          >longest shot<input
            type="number"
            max="15"
            :value="start.format.shot_seconds[1]"
            @change="format('shot_seconds', [start.format.shot_seconds[0], Number(($event.target as HTMLInputElement).value)])"
        /></label>
      </div>
    </section>

    <section class="card" :class="{ over: dragging }" @dragover.prevent="dragging = true" @dragleave="dragging = false" @drop.prevent="dropped">
      <div class="head">
        <h5>Photos</h5>
        <span class="muted">drop pictures or a video here; say what each shows</span>
        <button class="quiet" :disabled="busy || !start.photos.length" @click="guess">Guess</button>
        <button v-if="guessed" class="quiet" :disabled="busy" @click="useGuesses">Use the guesses</button>
        <label class="quiet pick">add<input type="file" multiple accept="image/*,video/*" @change="picked" /></label>
      </div>
      <div class="body">
        <div v-for="p in start.photos" :key="p.path" class="photo">
          <img v-if="p.type === 'picture'" :src="projectMedia(slug, p.path)" alt="" />
          <span v-else class="mono">{{ p.path }}</span>
          <template v-if="p.type === 'picture'">
            <select :value="p.kind ?? ''" @change="label(p.path, ($event.target as HTMLSelectElement).value, p.name ?? '')">
              <option value="">kind…</option>
              <option v-for="k in KINDS" :key="k" :value="k">{{ k }}</option>
            </select>
            <input :value="p.name ?? ''" placeholder="who or what: keeper" @change="label(p.path, p.kind ?? '', ($event.target as HTMLInputElement).value)" />
            <span v-if="p.guess.about" class="muted guess">{{ p.guess.kind }} · {{ p.guess.about }}{{ p.guess.likely?.length ? ` · likely ${p.guess.likely.join(', ')}` : '' }}</span>
          </template>
          <button v-else :disabled="busy" @click="frames(p.path)">Frames</button>
          <button class="quiet" :disabled="busy" @click="remove(p.path)">remove</button>
        </div>
        <p v-for="p in start.placed" :key="p.path" class="muted placed">{{ p.kind }} · {{ p.name }} · {{ p.path }}</p>
        <p v-if="!start.photos.length && !start.placed.length" class="muted">No photos yet. A draft needs at least one: chapter 1 opens on it.</p>
      </div>
    </section>

    <section class="card">
      <div class="head"><h5>Idea</h5><span class="muted">a rough idea, or a story with headings that become chapters</span></div>
      <div class="body">
        <textarea v-model="idea" rows="12" class="mono" />
        <ul v-if="questions.length" class="questions">
          <li v-for="(q, i) in questions" :key="i">{{ q }}</li>
        </ul>
        <div class="row">
          <button :disabled="busy || !dirty" @click="saveIdea">Save</button>
          <button :disabled="busy || !idea.trim()" @click="round(false)">Improve with director</button>
          <input v-model="feedback" placeholder="feedback for another round" />
          <button :disabled="busy || !feedback.trim() || !start.rounds.length" @click="round(true)">Again with feedback</button>
        </div>
        <div v-if="start.rounds.length" class="rounds">
          <button v-for="(r, i) in start.rounds" :key="r.step" class="chip" :title="(r.changes ?? []).join('\n')" @click="use(r.step)">
            {{ r.by === 'director' ? `round ${start.rounds.length - i}` : 'your edit' }}{{ r.feedback ? ` · ${r.feedback}` : '' }}
          </button>
          <span class="muted">click a version to use it</span>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="head"><h5>Estimate</h5></div>
      <div class="body">
        <span>{{ start.estimate.chapters }} chapter(s) · about {{ start.estimate.shots }} shots · {{ start.estimate.seconds }} s</span>
        <span class="muted">preparing about {{ start.estimate.prepare_minutes }} min; Run about {{ start.estimate.run_minutes }} min of clips</span>
        <div class="row">
          <button class="primary" :disabled="!canPrepare" @click="prepare">Prepare</button>
          <span class="muted">{{ canPrepare ? 'files the photos, splits the idea into chapters, and asks the agent to prepare the film' : 'needs an idea and one labelled photo' }}</span>
        </div>
      </div>
    </section>
    <p v-if="note" class="muted">{{ note }}</p>
    <p v-if="failure" class="fail">{{ failure }}</p>
  </div>
</template>

<style scoped>
.start {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  padding: var(--space-2);
}
.card.over {
  outline: 1px dashed var(--accent);
}
.head .quiet,
.head .pick {
  margin-left: auto;
}
.pick {
  cursor: pointer;
  font-size: var(--text-sm);
}
.pick input {
  display: none;
}
.photo {
  display: flex;
  gap: var(--space-1);
  align-items: center;
  flex-wrap: wrap;
}
.photo img {
  width: 72px;
  height: 72px;
  object-fit: cover;
  border-radius: 4px;
}
.guess {
  font-size: var(--text-xs);
  flex-basis: 100%;
}
.placed {
  font-size: var(--text-xs);
  margin: 0;
}
.row {
  display: flex;
  gap: var(--space-1);
  align-items: center;
  flex-wrap: wrap;
}
.row input {
  flex: 1;
  min-width: 180px;
}
.rounds {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
  align-items: center;
}
.questions {
  margin: 0;
  color: var(--warn);
  font-size: var(--text-sm);
}
textarea {
  width: 100%;
  resize: vertical;
}
.fail {
  color: var(--fail);
}
</style>
