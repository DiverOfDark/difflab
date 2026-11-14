<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { makeProject, memberConflicts, projectMedia, settleConflict, uploadToProject, type ProjectModel } from '../../api'

const props = defineProps<{ slug: string; path: string; kind: string; data: Record<string, any>; model: ProjectModel | null }>()
const emit = defineEmits<{ change: [data: Record<string, any>]; changed: [] }>()

const PARTS = ['hair', 'coat', 'markings', 'face', 'top', 'bottom', 'footwear', 'accessory', 'tail', 'ears', 'component', 'material', 'landmark', 'furniture', 'surface']
const d = ref<Record<string, any>>(JSON.parse(JSON.stringify(props.data)))
watch(
  () => props.data,
  (now) => (d.value = JSON.parse(JSON.stringify(now))),
)
const changed = () => emit('change', d.value)
const folder = computed(() => props.path.split('/').slice(0, 2).join('/'))
const id = computed(() => props.path.split('/')[1])
const member = computed(() => props.model?.members.find((m) => m.id === id.value))
const conflicts = ref<{ notes?: string[]; texts?: { novel_says: string; reference_shows: string; lines: string[][]; novel_trait: Record<string, string> }[] }>({})
const note = ref('')
async function loadConflicts() {
  conflicts.value = await memberConflicts(props.slug, id.value).catch(() => ({}))
}
watch(() => props.path, loadConflicts, { immediate: true })

function addTrait() {
  d.value.traits.push({ part: PARTS[0], phrase: '', short: '', name: '' })
  changed()
}
async function settle(says: string, keep: 'picture' | 'story' | 'leave') {
  const done = await settleConflict(props.slug, id.value, says, keep)
  note.value = `settled: ${done.changed.join(', ')}`
  await loadConflicts()
  emit('changed')
}
async function dropped(event: DragEvent, where: string) {
  const chosen = [...(event.dataTransfer?.files ?? [])]
  if (chosen.length) {
    await uploadToProject(props.slug, where, chosen)
    emit('changed')
  }
}
async function draw() {
  const made = await makeProject(props.slug, [folder.value], 'pictures')
  note.value = made.queued.length ? `queued ${made.queued.length}, about ${made.minutes} min` : 'nothing to make'
  emit('changed')
}
const aliases = computed({
  get: () => (d.value.aliases as string[]).join(', '),
  set: (v: string) => (d.value.aliases = v.split(',').map((a) => a.trim()).filter(Boolean)),
})
</script>

<template>
  <div class="form">
    <div class="split">
      <div class="fields">
        <template v-if="kind !== 'style'">
          <div class="stacked">
            <label v-if="kind === 'character'"
              >kind<select v-model="d.kind" @change="changed"><option>person</option><option>animal</option></select></label
            >
            <label>noun<input v-model="d.noun" @change="changed" /></label>
            <label
              >possessive<select v-model="d.possessive" @change="changed"><option v-for="p in ['his', 'her', 'its', 'their']" :key="p">{{ p }}</option></select></label
            >
            <label>find<input v-model="d.find" placeholder="how the VLM finds it in a photo" @change="changed" /></label>
            <label>aliases<input v-model="aliases" @change="changed" /></label>
            <label v-if="kind === 'character'">voice<input v-model="d.voice" @change="changed" /></label>
            <label v-if="kind === 'character'">delivery<input v-model="d.delivery" @change="changed" /></label>
            <label class="check"><input v-model="d.plate" type="checkbox" @change="changed" /> plate its pictures</label>
          </div>
          <label v-if="kind === 'location'">lights<input :value="d.lights.join(', ')" @change="d.lights = ($event.target as HTMLInputElement).value.split(',').map((l) => l.trim()).filter(Boolean); changed()" /></label>
          <div class="traits">
            <span class="label">Traits</span>
            <div class="trait head muted"><span>part</span><span>phrase</span><span>short</span><span>name</span><span /></div>
            <div v-for="(t, i) in (d.traits as any[])" :key="i" class="trait">
              <select v-model="t.part" @change="changed"><option v-for="p in PARTS" :key="p">{{ p }}</option></select>
              <input v-model="t.phrase" @change="changed" />
              <input v-model="t.short" @change="changed" />
              <input v-model="t.name" @change="changed" />
              <button class="quiet" @click="d.traits.splice(i, 1); changed()">×</button>
            </div>
            <button class="quiet" @click="addTrait">+ trait</button>
          </div>
          <label>Appearance (stands in for every trait when written)<textarea v-model="d.appearance" rows="2" @change="changed" /></label>
          <label>May change<textarea v-model="d.allowed" rows="2" @change="changed" /></label>
        </template>
        <label v-else>The look in words<textarea v-model="d.appearance" rows="4" @change="changed" /></label>
      </div>

      <aside class="aside" @dragover.prevent @drop.prevent="dropped($event, folder)">
        <span class="label">Pictures</span>
        <div class="pictures">
          <img v-for="p in member?.pictures ?? []" :key="p.path" :src="projectMedia(slug, p.plate ?? p.path)" :title="p.path" alt="" />
        </div>
        <span class="muted small">drop a picture here, named by role: face.png, body.png, view.png…</span>
        <button class="quiet" @click="draw">Make its pictures</button>
        <template v-if="member?.looks.length">
          <span class="label">Looks</span>
          <div v-for="l in member.looks" :key="l.stem" class="look">
            <img v-if="l.picture" :src="projectMedia(slug, l.picture)" alt="" />
            <span>{{ l.name }}</span>
          </div>
        </template>
        <div class="drop" @dragover.prevent @drop.prevent.stop="dropped($event, `${folder}/photos`)">drop photographs to photos/</div>
      </aside>
    </div>

    <section v-if="conflicts.texts?.length || conflicts.notes?.length" class="conflicts card">
      <div class="head"><h5>Where the story and the pictures disagree</h5></div>
      <div class="body">
        <p v-for="(n, i) in conflicts.notes ?? []" :key="`n${i}`" class="muted">Between photographs: {{ n }}</p>
        <div v-for="c in conflicts.texts ?? []" :key="c.novel_says" class="conflict">
          <span>The story says “{{ c.novel_says }}”; the picture shows {{ c.reference_shows }}.</span>
          <div class="row">
            <button @click="settle(c.novel_says, 'picture')">Keep the picture</button>
            <button @click="settle(c.novel_says, 'story')">Keep the story</button>
            <button class="quiet" @click="settle(c.novel_says, 'leave')">Leave it</button>
          </div>
        </div>
      </div>
    </section>
    <p v-if="note" class="muted">{{ note }}</p>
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
.split {
  display: grid;
  grid-template-columns: 1fr 240px;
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
.traits {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.trait {
  display: grid;
  grid-template-columns: 110px 2fr 1fr 90px 28px;
  gap: 4px;
}
.trait.head {
  font-size: var(--text-xs);
}
.aside {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.pictures {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.pictures img,
.look img {
  width: 110px;
  border-radius: 4px;
}
.look {
  display: flex;
  flex-direction: column;
  font-size: var(--text-xs);
}
.drop {
  border: 1px dashed var(--line);
  padding: var(--space-2);
  text-align: center;
  color: var(--dim);
  font-size: var(--text-xs);
}
.small {
  font-size: var(--text-xs);
}
.conflict {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.row {
  display: flex;
  gap: 4px;
}
@media (max-width: 760px) {
  .split {
    grid-template-columns: 1fr;
  }
  .trait {
    grid-template-columns: 1fr 1fr;
  }
}
</style>
