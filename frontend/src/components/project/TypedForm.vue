<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  approveProject,
  makeProject,
  projectHistory,
  projectMedia,
  projectModel,
  projectUndo,
  projectVersionOf,
  saveProjectData,
  type ProjectFile,
  type ProjectModel,
  type ProjectProblem,
} from '../../api'
import { diff, type DiffLine } from '../../diff'
import { aspectsWith } from '../../production'
import MemberForm from './MemberForm.vue'
import ShotForm from './ShotForm.vue'

const props = defineProps<{ slug: string; file: ProjectFile; version: string }>()
const emit = defineEmits<{ saved: []; reload: [] }>()

const data = ref<Record<string, any>>(JSON.parse(JSON.stringify(props.file.data ?? {})))
const base = ref(props.file.sha)
const dirty = ref(false)
const problems = ref<ProjectProblem[]>(props.file.problems)
const failure = ref('')
const saving = ref(false)
const model = ref<ProjectModel | null>(null)
watch(
  () => props.file,
  (now) => {
    if (dirty.value) return
    data.value = JSON.parse(JSON.stringify(now.data ?? {}))
    base.value = now.sha
    problems.value = now.problems
  },
)
watch(() => [props.slug, props.version], async () => (model.value = await projectModel(props.slug).catch(() => model.value)), { immediate: true })

function change(next: Record<string, any>) {
  data.value = next
  dirty.value = true
}
async function save() {
  saving.value = true
  failure.value = ''
  try {
    const answer = await saveProjectData(props.slug, props.file.path, data.value, base.value)
    base.value = answer.sha
    problems.value = answer.problems
    dirty.value = false
    emit('saved')
  } catch (error) {
    failure.value = String(error instanceof Error ? error.message : error)
  }
  saving.value = false
}
function keyed(event: KeyboardEvent) {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
    event.preventDefault()
    void save()
  }
}

const memberKind = computed(() => (['character', 'location', 'prop', 'style'].includes(props.file.type) ? props.file.type : ''))
const lookOwner = computed(() => props.file.path.split('/').slice(0, 2).join('/'))
const lookMember = computed(() => model.value?.members.find((m) => `${m.folder}/${m.id}` === lookOwner.value))
const lookPicture = computed(() => props.file.path.replace(/\.look\.md$/, '.png'))
const note = ref('')
async function lookMake(fresh: boolean) {
  const made = await makeProject(props.slug, [lookPicture.value], '', fresh).catch((e) => ({ queued: [], minutes: 0, error: String(e) }))
  note.value = 'error' in made ? String(made.error) : made.queued.length ? `queued, about ${made.minutes} min` : 'nothing to make'
}
async function lookApprove() {
  await approveProject(props.slug, [lookPicture.value]).catch((e) => (note.value = String(e)))
  note.value = 'approved'
}

// --- a plot's versions ------------------------------------------------------------------------------
const versions = ref<{ step: string; by: string; at: number }[]>([])
const shown = ref<DiffLine[] | null>(null)
const showing = ref('')
watch(
  () => [props.file.path, props.version],
  async () => {
    versions.value = props.file.type === 'plot' ? await projectHistory(props.slug, props.file.path).catch(() => []) : []
  },
  { immediate: true },
)
async function compare(step: string) {
  const before = (await projectVersionOf(props.slug, step, props.file.path)).text ?? ''
  shown.value = diff(before, props.file.text)
  showing.value = step
}
async function restore(step: string) {
  await projectUndo(props.slug, step, props.file.path)
  emit('reload')
}
const when = (t: number) => new Date(t * 1000).toLocaleString()
</script>

<template>
  <div class="typed" @keydown="keyed">
    <div class="bar">
      <button class="primary" :disabled="saving || !dirty" @click="save">{{ saving ? 'Saving…' : 'Save' }}</button>
      <span class="muted">{{ dirty ? 'unsaved · Ctrl+S' : 'saved' }}</span>
      <span v-if="failure" class="fail">{{ failure }} <button v-if="failure.includes('changed')" @click="dirty = false; emit('reload')">Reload</button></span>
    </div>

    <ShotForm v-if="file.type === 'shot'" :slug="slug" :path="file.path" :data="data" :model="model" @change="change" />
    <MemberForm v-else-if="memberKind" :slug="slug" :path="file.path" :kind="memberKind" :data="data" :model="model" @change="change" @changed="emit('reload')" />

    <div v-else-if="file.type === 'look'" class="form">
      <div class="split">
        <div class="fields">
          <label>name<input v-model="data.name" @change="change(data)" /></label>
          <label
            >from<select v-model="data.source" @change="change(data)">
              <option value="">the look the member has when it starts</option>
              <option value="base">base</option>
              <option v-for="l in lookMember?.looks.filter((l) => !file.path.endsWith(`${l.stem}.look.md`)) ?? []" :key="l.stem" :value="l.stem">{{ l.name }}</option>
            </select></label
          >
          <label>becomes<input v-model="data.becomes" placeholder="only when it turns into something else" @change="change(data)" /></label>
          <label v-if="data.becomes"
            >kind<select v-model="data.kind" @change="change(data)"><option>person</option><option>animal</option><option>object</option></select></label
          >
          <label>garment<input v-model="data.garment" placeholder="a picture's name in wardrobe/" @change="change(data)" /></label>
          <label>words (what it has beyond the look it comes from, at most 15)<textarea v-model="data.words" rows="3" @change="change(data)" /></label>
        </div>
        <aside>
          <img :src="`${projectMedia(slug, lookPicture)}?v=${version}`" alt="" class="look" @error="($event.target as HTMLImageElement).style.display = 'none'" />
          <div class="row">
            <button @click="lookMake(false)">Draw</button>
            <button @click="lookMake(true)">Redo</button>
            <button @click="lookApprove">Approve</button>
          </div>
          <span class="muted">{{ note }}</span>
        </aside>
      </div>
    </div>

    <div v-else-if="file.type === 'plot'" class="form">
      <div class="stacked">
        <label>title<input v-model="data.title" @change="change(data)" /></label>
        <label>ambience<input v-model="data.ambience" @change="change(data)" /></label>
        <label
          >seconds<input :value="data.seconds ?? ''" type="number" placeholder="spread from the target" @change="data.seconds = ($event.target as HTMLInputElement).value ? Number(($event.target as HTMLInputElement).value) : null; change(data)"
        /></label>
      </div>
      <label>story · {{ (data.story ?? '').split(/\s+/).filter(Boolean).length }} words<textarea v-model="data.story" rows="16" @change="change(data)" /></label>
      <div v-if="versions.length" class="versions">
        <span class="label">Versions</span>
        <div v-for="v in versions" :key="v.step" class="version">
          <span class="muted">{{ when(v.at) }} · {{ v.by }}</span>
          <button class="quiet" @click="compare(v.step)">what it was before, against now</button>
          <button class="quiet" @click="restore(v.step)">Restore what it was before</button>
        </div>
        <pre v-if="shown" class="diff mono"><span v-for="(l, i) in shown" :key="i" :class="l.kind === '+' ? 'add' : l.kind === '-' ? 'cut' : ''">{{ l.kind }} {{ l.text }}
</span></pre>
      </div>
    </div>

    <div v-else-if="file.type === 'project'" class="form">
      <div class="stacked">
        <label>title<input v-model="data.title" @change="change(data)" /></label>
        <label
          >engine<select v-model="data.engine" @change="change(data)"><option value="minimax-h3">MiniMax H3</option><option value="ltx-2.5">LTX</option></select></label
        >
        <label
          >aspect<select v-model="data.aspect_said" @change="change(data)"><option v-for="a in aspectsWith(data.aspect_said)" :key="a" :value="a">{{ a }}</option></select></label
        >
        <label>length (s)<input v-model.number="data.target_seconds" type="number" @change="change(data)" /></label>
        <label>shortest shot<input v-model.number="data.shot_seconds[0]" type="number" @change="change(data)" /></label>
        <label>longest shot<input v-model.number="data.shot_seconds[1]" type="number" @change="change(data)" /></label>
        <label
          >stops<select v-model="data.stops" @change="change(data)"><option value="run">run: one stop, before clips</option><option value="all">all: also at the bible and the keyframes</option></select></label
        >
        <label>fix budget (min)<input v-model.number="data.gpu_minutes" type="number" @change="change(data)" /></label>
        <label class="check"><input v-model="data.judge" type="checkbox" @change="change(data)" /> judge every picture and clip</label>
      </div>
      <label>notes on the film<textarea v-model="data.notes" rows="4" @change="change(data)" /></label>
      <p class="muted">Settings overrides (per tool, as the Settings page names them) are edited in Source.</p>
    </div>

    <ul v-if="problems.length" class="problems">
      <li v-for="(p, i) in problems" :key="i" :class="p.severity"><span class="mono">{{ p.line }}</span> <strong>{{ p.code }}</strong> {{ p.message }}</li>
    </ul>
  </div>
</template>

<style scoped>
.typed {
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.bar {
  display: flex;
  gap: var(--space-2);
  align-items: center;
  padding: var(--space-1) var(--space-2);
  font-size: var(--text-sm);
}
.bar button {
  padding: 3px 12px;
}
.form {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  padding: var(--space-2);
  font-size: var(--text-sm);
}
.split {
  display: grid;
  grid-template-columns: 1fr 260px;
  gap: var(--space-2);
}
.fields {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
}
label {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
label.check {
  flex-direction: row;
  align-items: center;
}
.look {
  width: 100%;
  border-radius: 4px;
}
.row {
  display: flex;
  gap: 4px;
}
.versions {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.version {
  display: flex;
  gap: var(--space-1);
  align-items: center;
}
.diff .add {
  color: var(--done);
  display: block;
}
.diff .cut {
  color: var(--fail);
  display: block;
}
.diff {
  white-space: pre-wrap;
  font-size: var(--text-xs);
}
.problems {
  border-top: 1px solid var(--line);
  margin: 0;
  padding: var(--space-1) var(--space-2);
  list-style: none;
  font-size: var(--text-sm);
}
.problems .error strong {
  color: var(--fail);
}
.problems .warning strong {
  color: var(--warn);
}
.fail {
  color: var(--fail);
}
@media (max-width: 760px) {
  .split {
    grid-template-columns: 1fr;
  }
}
</style>
