<script setup lang="ts">
import { computed, ref } from 'vue'
import { RouterLink } from 'vue-router'
import type { ProjectNode } from '../../api'

const props = defineProps<{
  slug: string
  nodes: ProjectNode[]
  /** Made things not on disk yet, with their state. */
  missing: { path: string; state: string }[]
  here: string
  /** Show only what needs attention: problems, and anything not made, stale, flagged or failed. */
  attention: boolean
}>()
const emit = defineEmits<{ open: [path: string]; drop: [folder: string, files: File[]] }>()

interface Row {
  path: string
  name: string
  depth: number
  folder: boolean
  problems: number
  dots?: string[]
  children?: string[]
}

const SHOT = /^(.*\/)?(\d+)\.(shot\.md|keyframe\.png|prompt\.md|clip\.mp4|review\.md)$/
const CALM = new Set(['', 'made', 'approved', 'given'])
const closed = ref(new Set<string>())
const expanded = ref(new Set<string>())

const states = computed(() => {
  const out = new Map<string, string>()
  for (const n of props.nodes) if (n.state) out.set(n.path, n.state)
  for (const m of props.missing) out.set(m.path, m.state)
  return out
})

/** A dot's class: the old page's colours for done, review, stale and pending. */
function dot(path: string, present: boolean): string {
  const state = states.value.get(path) ?? (present ? 'given' : '')
  if (!state) return 'none'
  if (state === 'approved' || state === 'given' || state === 'made') return 'done'
  if (state === 'flagged') return 'review'
  if (state === 'stale' || state === 'failed') return 'stale'
  if (state === 'queued' || state === 'running') return 'live'
  return 'pending'
}

const rows = computed<Row[]>(() => {
  const out: Row[] = []
  const byParent = new Map<string, ProjectNode[]>()
  for (const node of props.nodes) {
    const parent = node.path.includes('/') ? node.path.slice(0, node.path.lastIndexOf('/')) : ''
    byParent.set(parent, [...(byParent.get(parent) ?? []), node])
  }
  const count = (prefix: string) =>
    props.nodes.filter((n) => n.path === prefix || n.path.startsWith(`${prefix}/`)).reduce((sum, n) => sum + n.problems, 0)
  const walk = (parent: string, depth: number) => {
    const children = byParent.get(parent) ?? []
    const shots = new Map<string, ProjectNode[]>()
    for (const node of children) {
      const found = node.type !== 'folder' && SHOT.exec(node.path)
      if (found) {
        const key = `${found[1] ?? ''}${found[2]}`
        shots.set(key, [...(shots.get(key) ?? []), node])
      }
    }
    const folders = children.filter((n) => n.type === 'folder')
    const plain = children.filter((n) => n.type !== 'folder' && !SHOT.test(n.path))
    for (const node of plain) {
      const row = { path: node.path, name: node.path.split('/').pop() ?? '', depth, folder: false, problems: node.problems }
      if (!props.attention || node.problems || !CALM.has(node.state)) out.push(row)
    }
    for (const [key, group] of shots) {
      const main = group.find((n) => n.path.endsWith('.shot.md')) ?? group[0]
      const has = (suffix: string) => group.some((n) => n.path.endsWith(suffix))
      const dots = [dot(`${key}.keyframe.png`, has('.keyframe.png')), has('.prompt.md') ? 'done' : 'pending', dot(`${key}.clip.mp4`, has('.clip.mp4'))]
      const problems = group.reduce((sum, n) => sum + n.problems, 0)
      if (props.attention && !problems && dots.every((d) => d === 'done' || d === 'none')) continue
      out.push({ path: main.path, name: key.split('/').pop() ?? key, depth, folder: false, problems, dots, children: group.filter((n) => n !== main).map((n) => n.path) })
      if (expanded.value.has(main.path))
        for (const child of group.filter((n) => n !== main))
          out.push({ path: child.path, name: child.path.split('/').pop() ?? '', depth: depth + 1, folder: false, problems: child.problems })
    }
    for (const node of folders) {
      const member = /^(characters|locations|props|style)\/[^/]+$/.test(node.path)
      const pictures = member ? props.nodes.filter((n) => n.path.startsWith(`${node.path}/`) && n.type === 'picture' && !n.path.includes('/photos/')) : []
      const memberDot = member ? (pictures.length ? (pictures.every((p) => dot(p.path, true) === 'done') ? 'done' : 'review') : 'pending') : ''
      out.push({ path: node.path, name: node.path.split('/').pop() ?? '', depth, folder: true, problems: count(node.path), dots: memberDot ? [memberDot] : undefined })
      if (!closed.value.has(node.path)) walk(node.path, depth + 1)
    }
  }
  walk('', 0)
  return out
})

function toggle(row: Row) {
  const set = row.folder ? closed : expanded
  const next = new Set(set.value)
  if (next.has(row.path)) next.delete(row.path)
  else next.add(row.path)
  set.value = next
}

const target = ref('')
function over(row: Row, event: DragEvent) {
  if (!row.folder || !event.dataTransfer?.types.includes('Files')) return
  event.preventDefault()
  target.value = row.path
}
function dropped(row: Row, event: DragEvent) {
  target.value = ''
  const chosen = [...(event.dataTransfer?.files ?? [])]
  if (row.folder && chosen.length) {
    event.preventDefault()
    emit('drop', row.path, chosen)
  }
}
</script>

<template>
  <ul class="tree mono">
    <li
      v-for="row in rows"
      :key="row.path"
      :class="{ here: row.path === here, target: row.path === target }"
      :style="{ paddingLeft: `${8 + row.depth * 14}px` }"
      @dragover="over(row, $event)"
      @dragleave="target = ''"
      @drop="dropped(row, $event)"
    >
      <button v-if="row.folder || row.children?.length" class="quiet fold" @click="toggle(row)">
        {{ row.folder ? (closed.has(row.path) ? '▸' : '▾') : expanded.has(row.path) ? '▾' : '▸' }}
      </button>
      <span v-else class="fold" />
      <RouterLink :to="`/projects/${slug}/${row.path}`" @click="emit('open', row.path)">{{ row.name }}{{ row.folder ? '/' : '' }}</RouterLink>
      <span v-if="row.dots" class="dots" :title="row.folder ? 'its pictures' : 'keyframe · prompt · clip'">
        <i v-for="(d, i) in row.dots" :key="i" :class="d" />
      </span>
      <span v-if="row.problems" class="count">{{ row.problems }}</span>
    </li>
  </ul>
</template>

<style scoped>
.tree {
  list-style: none;
  margin: 0;
  padding: var(--space-1) 0;
  font-size: var(--text-sm);
}
.tree li {
  display: flex;
  align-items: center;
  gap: 4px;
  padding-right: var(--space-1);
  white-space: nowrap;
}
.tree li.here {
  background: var(--raised);
}
.tree li.target {
  outline: 1px dashed var(--accent);
}
.tree a {
  color: var(--text);
  text-decoration: none;
  overflow: hidden;
  text-overflow: ellipsis;
}
.fold {
  width: 16px;
  padding: 0;
  border: 0;
  flex-shrink: 0;
  text-align: center;
}
.dots {
  display: inline-flex;
  gap: 3px;
  margin-left: auto;
}
.dots i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  border: 1px solid var(--dim);
}
.dots i.done {
  background: var(--done);
  border-color: var(--done);
}
.dots i.review {
  background: var(--warn);
  border-color: var(--warn);
}
.dots i.stale {
  background: var(--fail);
  border-color: var(--fail);
}
.dots i.live {
  background: var(--live);
  border-color: var(--live);
}
.dots i.none {
  visibility: hidden;
}
.count {
  margin-left: auto;
  color: var(--fail);
  font-size: var(--text-xs);
}
.dots + .count {
  margin-left: 4px;
}
</style>
