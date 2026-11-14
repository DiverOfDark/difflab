<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { projectFile, projectMedia, type ProjectModel } from '../../api'

const props = defineProps<{ slug: string; path: string; data: Record<string, any>; model: ProjectModel | null }>()
const emit = defineEmits<{ change: [data: Record<string, any>] }>()

const CAMERA = ['hold', 'push_in', 'pull_out', 'reveal_left', 'reveal_right', 'pan_left', 'pan_right', 'truck_left', 'truck_right', 'tilt_down', 'follow', 'stay', 'crane_up']
const PHASES = ['airlock', 'carry', 'build', 'primary', 'handoff', 'reaction', 'settle']
const tab = ref<'refs' | 'shot' | 'prompt'>('shot')
const d = ref<Record<string, any>>(JSON.parse(JSON.stringify(props.data)))
watch(
  () => props.data,
  (now) => (d.value = JSON.parse(JSON.stringify(now))),
)
const changed = () => emit('change', d.value)
const members = computed(() => props.model?.members.filter((m) => m.folder !== 'style') ?? [])
const cast = computed(() => members.value.filter((m) => d.value.cast.includes(m.id)))

function toggleCast(id: string) {
  d.value.cast = d.value.cast.includes(id) ? d.value.cast.filter((m: string) => m !== id) : [...d.value.cast, id]
  changed()
}
function setLook(member: string, stem: string) {
  const looks = { ...d.value.looks }
  if (stem) looks[member] = stem
  else delete looks[member]
  d.value.looks = looks
  changed()
}
function addBeat() {
  const last = d.value.beats.at(-1)
  d.value.beats.push({ start: last ? last.end : 0, end: d.value.seconds, phase: 'build', who: [], text: '', line: 0 })
  changed()
}
const removeBeat = (i: number) => {
  d.value.beats.splice(i, 1)
  changed()
}
function addLine() {
  d.value.dialogue.push({ who: d.value.cast[0] ?? '', start: 2, language: 'English', line: '', at: 0 })
  changed()
}
const lines = (key: string) => (d.value[key] as string[]).join('\n')
function setLines(key: string, value: string) {
  d.value[key] = value.split('\n').map((s) => s.trim()).filter(Boolean)
  changed()
}

const prompt = ref('')
watch(
  [() => props.path, tab],
  async () => {
    if (tab.value !== 'prompt') return
    prompt.value = await projectFile(props.slug, props.path.replace('.shot.md', '.prompt.md'))
      .then((f) => f.text)
      .catch(() => 'not compiled yet: the shot does not compile, or the chapter has lint errors')
  },
  { immediate: true },
)
</script>

<template>
  <div class="form">
    <nav class="seg">
      <button :class="{ on: tab === 'refs' }" @click="tab = 'refs'">References</button>
      <button :class="{ on: tab === 'shot' }" @click="tab = 'shot'">Shot</button>
      <button :class="{ on: tab === 'prompt' }" @click="tab = 'prompt'">Prompt</button>
    </nav>

    <section v-if="tab === 'refs'" class="refs">
      <div v-for="m in cast" :key="m.id" class="member">
        <strong>{{ m.id }}</strong> <span class="muted">{{ m.noun }}</span>
        <div class="pictures">
          <img v-for="p in m.pictures" :key="p.path" :src="projectMedia(slug, p.plate ?? p.path)" :title="p.path" alt="" />
        </div>
        <label v-if="m.looks.length" class="look"
          >look starting here
          <select :value="d.looks[m.id] ?? ''" @change="setLook(m.id, ($event.target as HTMLSelectElement).value)">
            <option value="">as it was</option>
            <option value="base">base (the bible's)</option>
            <option v-for="l in m.looks" :key="l.stem" :value="l.stem">{{ l.name }}</option>
          </select>
        </label>
      </div>
      <p class="muted">Cast:</p>
      <div class="chips">
        <button v-for="m in members" :key="m.id" class="chip" :class="{ on: d.cast.includes(m.id) }" @click="toggleCast(m.id)">{{ m.id }}</button>
      </div>
    </section>

    <section v-else-if="tab === 'shot'" class="shot">
      <div class="stacked">
        <label>seconds<input v-model.number="d.seconds" type="number" step="0.5" min="1" @change="changed" /></label>
        <label
          >camera<select v-model="d.camera" @change="changed"><option v-for="c in CAMERA" :key="c">{{ c }}</option></select></label
        >
        <label
          >toward<select v-model="d.toward" @change="changed"><option v-for="m in d.cast" :key="m">{{ m }}</option></select></label
        >
        <label
          >opening<select v-model="d.opening" @change="changed">
            <option value="keyframe">keyframe</option>
            <option value="chain">chain</option>
            <option value="refs">refs</option>
          </select></label
        >
        <label
          >cut<select v-model="d.cut" @change="changed">
            <option value="">continues</option>
            <option value="back">back</option>
            <option value="new">new</option>
          </select></label
        >
        <label>scene<input v-model="d.scene" placeholder="INT lantern room · dusk" @change="changed" /></label>
        <label class="check"><input v-model="d.landed" type="checkbox" @change="changed" /> landed on</label>
        <label>seed<input :value="d.seed ?? ''" type="number" placeholder="kept by the ledger" @change="d.seed = ($event.target as HTMLInputElement).value ? Number(($event.target as HTMLInputElement).value) : null; changed()" /></label>
      </div>
      <label>Purpose<textarea v-model="d.purpose" rows="2" @change="changed" /></label>
      <label v-if="d.cut === 'new' || d.opening_words">Opening<textarea v-model="d.opening_words" rows="3" @change="changed" /></label>
      <div class="beats">
        <span class="label">Beats</span>
        <div v-for="(b, i) in (d.beats as any[])" :key="i" class="beat">
          <input v-model.number="b.start" type="number" step="0.25" @change="changed" />
          <input v-model.number="b.end" type="number" step="0.25" @change="changed" />
          <select v-model="b.phase" @change="changed"><option v-for="p in PHASES" :key="p">{{ p }}</option></select>
          <input :value="b.who.join(', ')" placeholder="who" @change="b.who = ($event.target as HTMLInputElement).value.split(',').map((w) => w.trim()).filter(Boolean); changed()" />
          <textarea v-model="b.text" rows="2" @change="changed" />
          <button class="quiet" @click="removeBeat(i)">×</button>
        </div>
        <button class="quiet" @click="addBeat">+ beat</button>
      </div>
      <div class="beats">
        <span class="label">Dialogue</span>
        <div v-for="(l, i) in (d.dialogue as any[])" :key="i" class="line">
          <select v-model="l.who" @change="changed"><option v-for="m in d.cast" :key="m">{{ m }}</option></select>
          <input v-model.number="l.start" type="number" step="0.25" @change="changed" />
          <input v-model="l.language" @change="changed" />
          <input v-model="l.line" class="grow" @change="changed" />
          <button class="quiet" @click="d.dialogue.splice(i, 1); changed()">×</button>
        </div>
        <button class="quiet" @click="addLine">+ line</button>
      </div>
      <label>Mouths, one a line<textarea :value="lines('mouths')" rows="2" @change="setLines('mouths', ($event.target as HTMLTextAreaElement).value)" /></label>
      <label>Summary<textarea v-model="d.summary" rows="2" @change="changed" /></label>
      <label>Sound<textarea v-model="d.sound" rows="2" @change="changed" /></label>
      <label>Closing<textarea v-model="d.closing" rows="3" @change="changed" /></label>
      <label>Change<input v-model="d.change" @change="changed" /></label>
      <label>Note, for the keyframe editor<input v-model="d.note" @change="changed" /></label>
      <label>Prompt written by hand (used instead of the compiled one)<textarea v-model="d.prompt" rows="3" @change="changed" /></label>
    </section>

    <section v-else class="prompt">
      <pre class="mono">{{ prompt }}</pre>
    </section>
  </div>
</template>

<style scoped>
.form {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  padding: var(--space-2);
  font-size: var(--text-sm);
}
.form > nav {
  align-self: flex-start;
}
.shot,
.refs {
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
.beats {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.beat,
.line {
  display: grid;
  grid-template-columns: 64px 64px 96px 140px 1fr 28px;
  gap: 4px;
  align-items: start;
}
.line {
  grid-template-columns: 120px 64px 96px 1fr 28px;
}
.member {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.pictures {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.pictures img {
  height: 96px;
  border-radius: 4px;
}
.chips {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.prompt pre {
  white-space: pre-wrap;
  font-size: var(--text-xs);
}
@media (max-width: 760px) {
  .beat {
    grid-template-columns: 1fr 1fr 1fr;
  }
}
</style>
