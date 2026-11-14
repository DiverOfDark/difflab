<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  describeProject,
  makeProject,
  moveProjectFile,
  projectMedia,
  projectModel,
  projectStart,
  type ProjectModel,
  type ProjectNode,
  type ProjectStart,
  type ProjectTarget,
} from '../../api'

const props = defineProps<{ slug: string; path: string; nodes: ProjectNode[]; targets: Record<string, ProjectTarget>; version: string }>()
const emit = defineEmits<{ open: [path: string]; changed: [] }>()

const model = ref<ProjectModel | null>(null)
const start = ref<ProjectStart | null>(null)
const note = ref('')
watch(
  () => [props.slug, props.version],
  async () => {
    model.value = await projectModel(props.slug).catch(() => model.value)
    if (props.path.startsWith('inbox')) start.value = await projectStart(props.slug).catch(() => start.value)
  },
  { immediate: true },
)

const kind = computed(() => (['characters', 'locations', 'props', 'style'].includes(props.path) ? 'bible' : props.path.startsWith('inbox') ? 'inbox' : props.path === 'film' ? 'film' : ''))
const members = computed(() => model.value?.members.filter((m) => m.folder === props.path) ?? [])
const shotsOf = (id: string) => model.value?.chapters.flatMap((c) => c.shots.filter((s) => s.cast.includes(id)).map((s) => s.path)) ?? []
const stateOf = (path: string) => props.targets[path]?.state ?? 'given'

// --- inbox -------------------------------------------------------------------------------------------
const pictures = computed(() => props.nodes.filter((n) => n.path.startsWith('inbox/') && n.path.split('/').length === 2 && n.type === 'picture'))
const guessOf = (path: string) => start.value?.photos.find((p) => p.path === path)?.guess ?? {}
const placing = ref<Record<string, string>>({})
const targets = computed(() => [
  ...(model.value?.members.filter((m) => m.folder !== 'style').map((m) => ({ value: `${m.folder}/${m.id}/photos`, label: `${m.id}: a photo of it` })) ?? []),
  ...(model.value?.members.filter((m) => m.folder === 'characters').map((m) => ({ value: `${m.folder}/${m.id}/wardrobe`, label: `${m.id}: a garment it wears` })) ?? []),
  { value: 'inbox/ignored', label: 'set aside' },
])
async function attach(path: string) {
  const where = placing.value[path]
  if (!where) return
  await moveProjectFile(props.slug, path, `${where}/${path.split('/').pop()}`)
  note.value = `moved to ${where}`
  emit('changed')
}
async function describe() {
  await describeProject(props.slug)
  note.value = 'describing: the guesses fill in when the run is done'
}

// --- film --------------------------------------------------------------------------------------------
const films = computed(() => props.nodes.filter((n) => n.path.startsWith('film/') && n.path.endsWith('.mp4')))
const subtitles = (path: string) => {
  const vtt = path.replace(/\.mp4$/, '.vtt')
  return props.nodes.some((n) => n.path === vtt) ? projectMedia(props.slug, vtt) : ''
}
async function assemble() {
  const made = await makeProject(props.slug, [''], 'film').catch((e) => ({ queued: [], minutes: 0, error: String(e) }))
  note.value = 'error' in made ? String(made.error) : made.queued.length ? `queued ${made.queued.length}, about ${made.minutes} min` : 'nothing to make: everything is current'
  emit('changed')
}
</script>

<template>
  <div class="folder">
    <template v-if="kind === 'bible'">
      <div class="grid">
        <article v-for="m in members" :key="m.id" class="card" @click="emit('open', m.path || `${m.folder}/${m.id}`)">
          <div class="head"><h5>{{ m.id }}</h5><span class="muted">{{ m.noun }}</span></div>
          <div class="body">
            <div class="pictures">
              <img v-for="p in m.pictures" :key="p.path" :src="projectMedia(slug, p.plate ?? p.path)" :class="stateOf(p.path)" alt="" />
              <span v-if="!m.pictures.length" class="muted">no picture yet: drawn from its words by make</span>
            </div>
            <span v-if="m.looks.length" class="muted">looks: {{ m.looks.map((l) => l.name).join(', ') }}</span>
            <span class="muted">in {{ shotsOf(m.id).length }} shot(s)</span>
          </div>
        </article>
      </div>
    </template>

    <template v-else-if="kind === 'inbox'">
      <div class="row">
        <button @click="describe">Describe</button>
        <span class="muted">what each shows and who it likely is</span>
      </div>
      <div v-for="p in pictures" :key="p.path" class="photo">
        <img :src="projectMedia(slug, p.path)" alt="" @click="emit('open', p.path)" />
        <div class="about">
          <span class="mono">{{ p.path }}</span>
          <span class="muted">{{ guessOf(p.path).kind }} {{ guessOf(p.path).about }}{{ guessOf(p.path).likely?.length ? ` · likely ${guessOf(p.path).likely?.join(', ')}` : '' }}</span>
          <div class="row">
            <select v-model="placing[p.path]">
              <option value="">attach to…</option>
              <option v-for="t in targets" :key="t.value" :value="t.value">{{ t.label }}</option>
            </select>
            <button :disabled="!placing[p.path]" @click="attach(p.path)">Attach</button>
          </div>
        </div>
      </div>
      <p v-if="!pictures.length" class="muted">Nothing waits in inbox/.</p>
    </template>

    <template v-else-if="kind === 'film'">
      <div class="row">
        <button class="primary" @click="assemble">Assemble</button>
        <span class="muted">joins every chapter whose clips are made, and the film; the 4K finish is on the Render page</span>
      </div>
      <div v-for="f in films" :key="f.path" class="film">
        <span class="mono">{{ f.path }}</span>
        <video :src="projectMedia(slug, f.path)" controls preload="metadata">
          <track v-if="subtitles(f.path)" kind="subtitles" :src="subtitles(f.path)" default />
        </video>
      </div>
      <p v-if="!films.length" class="muted">No chapter is assembled yet.</p>
    </template>
    <p v-if="note" class="muted">{{ note }}</p>
  </div>
</template>

<style scoped>
.folder {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  padding: var(--space-2);
  font-size: var(--text-sm);
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: var(--space-2);
}
.grid .card {
  cursor: pointer;
}
.pictures {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.pictures img {
  height: 90px;
  border-radius: 4px;
}
.pictures img.flagged {
  outline: 2px solid var(--warn);
}
.pictures img.stale,
.pictures img.missing {
  outline: 2px solid var(--fail);
}
.photo {
  display: flex;
  gap: var(--space-2);
  align-items: flex-start;
}
.photo img {
  width: 140px;
  border-radius: 4px;
  cursor: pointer;
}
.about {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.row {
  display: flex;
  gap: var(--space-1);
  align-items: center;
}
.film video {
  max-width: 100%;
  max-height: 50vh;
}
.film {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
</style>
