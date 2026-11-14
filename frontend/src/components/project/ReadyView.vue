<script setup lang="ts">
import { ref, watch } from 'vue'
import { approveProject, projectMedia, projectReady, runProject, type ProjectReady, type ReadyPicture } from '../../api'

const props = defineProps<{ slug: string; version: string }>()
const emit = defineEmits<{ open: [path: string]; start: [] }>()

const ready = ref<ProjectReady | null>(null)
const failure = ref('')
const note = ref('')
const busy = ref(false)

async function load() {
  try {
    ready.value = await projectReady(props.slug)
  } catch (error) {
    failure.value = String(error instanceof Error ? error.message : error)
  }
}
watch(() => [props.slug, props.version], load, { immediate: true })

const chip = (p: ReadyPicture) =>
  p.score != null ? `${p.state} · ${p.score.toFixed(2)}${p.gate != null ? `/${p.gate.toFixed(2)}` : ''}` : p.state

async function run(approveAll: boolean) {
  busy.value = true
  failure.value = ''
  try {
    if (approveAll && ready.value) {
      const paths = [
        ...ready.value.bible.flatMap((m) => m.pictures),
        ...ready.value.chapters.flatMap((c) => c.keyframes),
      ]
        .filter((p) => ['made', 'flagged', 'approved'].includes(p.state))
        .map((p) => p.path)
      if (paths.length) await approveProject(props.slug, paths)
    }
    const ran = await runProject(props.slug)
    const refused = Object.entries(ran.refused)
    note.value = `${ran.runs.length} run(s) queued${refused.length ? `; not ready: ${refused.map(([c, why]) => `${c}: ${why}`).join('; ')}` : ''}`
    await load()
  } catch (error) {
    failure.value = String(error instanceof Error ? error.message : error)
  }
  busy.value = false
}
</script>

<template>
  <div v-if="ready" class="ready">
    <header class="top">
      <div>
        <strong>{{ ready.run.clips }} clips · {{ ready.run.seconds }} s of film · about {{ ready.run.minutes }} min on the card</strong>
        <span class="muted"> · the 4K finish is not part of Run</span>
      </div>
      <button v-if="ready.stops === 'all'" class="primary" :disabled="busy || ready.lint.errors > 0" @click="run(true)">Approve all and run</button>
      <button v-else class="primary" :disabled="busy || ready.lint.errors > 0" @click="run(false)">Run</button>
      <button class="quiet" @click="emit('start')">Start view</button>
    </header>
    <p v-if="note" class="muted">{{ note }}</p>
    <p v-if="failure" class="fail">{{ failure }}</p>

    <section class="checks">
      <span :class="ready.lint.errors ? 'fail' : 'ok'">lint {{ ready.lint.errors ? `${ready.lint.errors} errors` : 'clean' }}</span>
      <span v-for="c in ready.chapters" :key="c.stem" :class="c.rulings === null ? 'muted' : c.rulings ? 'warn' : 'ok'">
        {{ c.stem }}: {{ c.rulings === null ? 'not checked' : c.rulings ? `${c.rulings} rulings` : 'rulings clean' }}
      </span>
      <span v-for="m in ready.bible.filter((m) => m.conflicts)" :key="m.id" class="warn">{{ m.id }}: {{ m.conflicts }} conflict(s)</span>
    </section>

    <section v-if="ready.unsure.length" class="card">
      <div class="head"><h5>The agent is unsure of</h5></div>
      <ul class="body unsure">
        <li v-for="(u, i) in ready.unsure" :key="i">
          <a v-if="u.path" href="#" class="mono" @click.prevent="emit('open', u.path)">{{ u.path }}</a> {{ u.said }}
        </li>
      </ul>
    </section>
    <p v-else-if="!ready.report" class="muted">No REPORT.md yet: the agent writes it when it has prepared the film.</p>

    <section class="card">
      <div class="head"><h5>Bible</h5></div>
      <div class="body sheet">
        <div v-for="m in ready.bible" :key="m.id" class="member">
          <a href="#" class="mono" @click.prevent="emit('open', `${m.folder}/${m.id}`)">{{ m.id }}</a>
          <span class="muted">{{ m.noun }}</span>
          <div class="pictures">
            <figure v-for="p in m.pictures" :key="p.path" :class="p.state" @click="emit('open', p.path)">
              <img v-if="p.state !== 'missing'" :src="projectMedia(slug, p.path)" alt="" loading="lazy" />
              <span v-else class="hole">missing</span>
              <figcaption>{{ p.look ?? p.path.split('/').pop() }} · {{ chip(p) }}</figcaption>
            </figure>
          </div>
        </div>
      </div>
    </section>

    <section v-for="c in ready.chapters" :key="c.stem" class="card">
      <div class="head"><h5>{{ c.stem }}{{ c.title ? ` · ${c.title}` : '' }}</h5><span class="muted">keyframes, flagged first</span></div>
      <div class="body pictures">
        <figure v-for="k in c.keyframes" :key="k.path" :class="k.state" @click="emit('open', k.shot ?? k.path)">
          <img v-if="k.state !== 'missing'" :src="projectMedia(slug, k.path)" alt="" loading="lazy" />
          <span v-else class="hole">missing</span>
          <figcaption>{{ k.path.split('/').pop() }} · {{ chip(k) }}</figcaption>
          <small v-if="k.issues.length" class="warn">{{ k.issues.join('; ') }}</small>
        </figure>
      </div>
    </section>
  </div>
</template>

<style scoped>
.ready {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  padding: var(--space-2);
}
.top {
  display: flex;
  gap: var(--space-2);
  align-items: center;
  flex-wrap: wrap;
}
.top > div {
  flex: 1;
}
.checks {
  display: flex;
  gap: var(--space-3);
  flex-wrap: wrap;
  font-size: var(--text-sm);
}
.ok {
  color: var(--done);
}
.warn {
  color: var(--warn);
}
.fail {
  color: var(--fail);
}
.unsure {
  margin: 0;
  font-size: var(--text-sm);
}
.member {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.pictures {
  display: flex;
  gap: var(--space-1);
  flex-wrap: wrap;
}
figure {
  margin: 0;
  width: 132px;
  cursor: pointer;
  font-size: var(--text-xs);
}
figure img,
.hole {
  width: 132px;
  height: 100px;
  object-fit: cover;
  border-radius: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--raised);
}
figure.flagged img {
  outline: 2px solid var(--warn);
}
figure.stale img,
figure.failed img {
  outline: 2px solid var(--fail);
}
figcaption {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
