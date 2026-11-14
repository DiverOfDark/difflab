<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { saveProjectFile, type ProjectFile, type ProjectProblem } from '../../api'

const props = defineProps<{ slug: string; file: ProjectFile }>()
const emit = defineEmits<{ saved: [sha: string]; reload: [] }>()

const text = ref(props.file.text)
const saved = ref(props.file.text)
const base = ref(props.file.sha)
const problems = ref<ProjectProblem[]>(props.file.problems)
const saving = ref(false)
const failure = ref('')
const conflict = ref(false)
const area = ref<HTMLTextAreaElement | null>(null)

watch(
  () => props.file,
  (now) => {
    if (dirty.value && now.sha !== base.value) {
      conflict.value = true
      return
    }
    text.value = now.text
    saved.value = now.text
    base.value = now.sha
    problems.value = now.problems
    conflict.value = false
  },
)

const dirty = computed(() => text.value !== saved.value)
const lineCount = computed(() => text.value.split('\n').length)
const marked = computed(() => {
  const out = new Map<number, string>()
  for (const p of problems.value) if (!out.has(p.line) || p.severity === 'error') out.set(p.line, p.severity)
  return out
})

async function save() {
  if (props.file.made || saving.value || !dirty.value) return
  saving.value = true
  failure.value = ''
  try {
    const answer = await saveProjectFile(props.slug, props.file.path, text.value, base.value)
    base.value = answer.sha
    saved.value = text.value
    problems.value = answer.problems
    conflict.value = false
    emit('saved', answer.sha)
  } catch (error) {
    const said = String(error instanceof Error ? error.message : error)
    if (said.includes('changed since it was read')) conflict.value = true
    failure.value = said
  }
  saving.value = false
}

function keyed(event: KeyboardEvent) {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
    event.preventDefault()
    void save()
  }
}

async function goTo(line: number) {
  const box = area.value
  if (!box) return
  const lines = text.value.split('\n')
  const start = lines.slice(0, line - 1).reduce((sum, l) => sum + l.length + 1, 0)
  box.focus()
  box.setSelectionRange(start, start + (lines[line - 1]?.length ?? 0))
  await nextTick()
  box.scrollTop = Math.max(0, (line - 4) * 21)
}

const gutter = ref<HTMLElement | null>(null)
function scrolled() {
  if (gutter.value && area.value) gutter.value.scrollTop = area.value.scrollTop
}
</script>

<template>
  <div class="source" @keydown="keyed">
    <div class="bar">
      <span v-if="file.made" class="muted">written by the engine from the files it is made of: edit those</span>
      <template v-else>
        <button class="primary" :disabled="saving || !dirty" @click="save">{{ saving ? 'Saving…' : 'Save' }}</button>
        <span class="muted">{{ dirty ? 'unsaved · Ctrl+S' : 'saved' }}</span>
      </template>
      <span v-if="conflict" class="fail">
        changed underneath since you opened it.
        <button @click="emit('reload')">Reload</button>
      </span>
      <span v-else-if="failure" class="fail">{{ failure }}</span>
    </div>
    <div class="body">
      <div ref="gutter" class="gutter mono" aria-hidden="true">
        <span v-for="n in lineCount" :key="n" :class="marked.get(n)">{{ n }}</span>
      </div>
      <textarea ref="area" v-model="text" class="mono" spellcheck="false" :readonly="file.made" @scroll="scrolled" />
    </div>
    <ul v-if="problems.length" class="problems">
      <li v-for="(p, i) in problems" :key="i" :class="p.severity" @click="goTo(p.line)">
        <span class="mono">{{ p.line }}</span> <strong>{{ p.code }}</strong> {{ p.message }}
      </li>
    </ul>
  </div>
</template>

<style scoped>
.source {
  display: flex;
  flex-direction: column;
  min-height: 0;
  flex: 1;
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
.body {
  display: flex;
  flex: 1;
  min-height: 240px;
  border-top: 1px solid var(--line);
}
.gutter {
  overflow: hidden;
  padding: 8px 0;
  width: 44px;
  flex-shrink: 0;
  text-align: right;
  color: var(--dim);
  font-size: var(--text-sm);
  line-height: 21px;
}
.gutter span {
  display: block;
  padding-right: 8px;
}
.gutter .error {
  background: var(--fail-back);
  color: var(--fail);
}
.gutter .warning {
  background: var(--warn-back);
  color: var(--warn);
}
textarea {
  flex: 1;
  border: 0;
  border-radius: 0;
  resize: none;
  padding: 8px;
  font-size: var(--text-sm);
  line-height: 21px;
  white-space: pre;
  overflow: auto;
  background: transparent;
}
.problems {
  border-top: 1px solid var(--line);
  margin: 0;
  padding: var(--space-1) var(--space-2);
  list-style: none;
  font-size: var(--text-sm);
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-height: 30vh;
  overflow: auto;
}
.problems li {
  cursor: pointer;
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
</style>
