<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import {
  createProject,
  draftProject,
  listProjects,
  projectFile,
  projectMedia,
  projectStatus,
  projectTree,
  projectVersion,
  type ProjectFile,
  type ProjectNode,
  type ProjectStatus,
  type ProjectSummary,
} from '../api'

const route = useRoute()
const router = useRouter()

const slug = computed(() => (typeof route.params.slug === 'string' ? route.params.slug : ''))
const path = computed(() => {
  const given = route.params.path
  return Array.isArray(given) ? given.join('/') : typeof given === 'string' ? given : ''
})

// --- the list ------------------------------------------------------------------------------------
const projects = ref<ProjectSummary[]>([])
const title = ref('')
const problem = ref('')

async function loadList() {
  try {
    projects.value = await listProjects()
    problem.value = ''
  } catch (failure) {
    problem.value = String(failure instanceof Error ? failure.message : failure)
  }
}

async function make() {
  if (!title.value.trim()) return
  try {
    const made = await createProject(title.value.trim())
    title.value = ''
    await router.push(`/projects/${made.slug}/project.md`)
  } catch (failure) {
    problem.value = String(failure instanceof Error ? failure.message : failure)
  }
}

// --- one project ---------------------------------------------------------------------------------
const nodes = ref<ProjectNode[]>([])
const version = ref('')
const open = ref<ProjectFile | null>(null)
const status = ref<ProjectStatus | null>(null)
const tab = ref<'files' | 'editor'>('editor')
const expanded = ref(new Set<string>())
let poll: ReturnType<typeof setInterval> | undefined

const MEDIA = new Set(['picture', 'clip', 'sound', 'file'])
const kindOf = (p: string) => nodes.value.find((n) => n.path === p)?.type ?? ''

async function loadProject() {
  if (!slug.value) return
  try {
    const tree = await projectTree(slug.value)
    nodes.value = tree.nodes
    version.value = tree.version
    status.value = await projectStatus(slug.value)
    await loadFile()
    problem.value = ''
  } catch (failure) {
    problem.value = String(failure instanceof Error ? failure.message : failure)
  }
}

async function loadFile() {
  open.value = null
  const p = path.value
  if (!p || MEDIA.has(kindOf(p)) || kindOf(p) === 'folder') return
  open.value = await projectFile(slug.value, p)
}

async function tick() {
  if (!slug.value || document.hidden) return
  try {
    const now = await projectVersion(slug.value)
    if (now.version !== version.value) await loadProject()
  } catch {
    // the next tick asks again
  }
}

watch(
  slug,
  (now) => {
    clearInterval(poll)
    if (now) {
      void loadProject()
      poll = setInterval(tick, 1000)
    } else void loadList()
  },
  { immediate: true },
)
watch(path, () => {
  tab.value = 'editor'
  void loadFile().catch((failure) => (problem.value = String(failure instanceof Error ? failure.message : failure)))
})
onBeforeUnmount(() => clearInterval(poll))

/** One row of the tree: a folder, a file, or a shot whose siblings fold under its number. */
interface Row {
  path: string
  name: string
  depth: number
  folder: boolean
  problems: number
  shot?: { keyframe: boolean; prompt: boolean; clip: boolean }
  children?: string[]
}

const SHOT = /^(.*\/)?(\d+)\.(shot\.md|keyframe\.png|prompt\.md|clip\.mp4|review\.md)$/

const rows = computed<Row[]>(() => {
  const out: Row[] = []
  const byParent = new Map<string, ProjectNode[]>()
  for (const node of nodes.value) {
    const parent = node.path.includes('/') ? node.path.slice(0, node.path.lastIndexOf('/')) : ''
    byParent.set(parent, [...(byParent.get(parent) ?? []), node])
  }
  const count = (prefix: string) =>
    nodes.value.filter((n) => n.path === prefix || n.path.startsWith(`${prefix}/`)).reduce((sum, n) => sum + n.problems, 0)
  const walk = (parent: string, depth: number) => {
    const children = byParent.get(parent) ?? []
    const shots = new Map<string, ProjectNode[]>()
    for (const node of children) {
      const found = !node.type.startsWith('folder') && SHOT.exec(node.path)
      if (found) {
        const key = `${found[1] ?? ''}${found[2]}`
        shots.set(key, [...(shots.get(key) ?? []), node])
      }
    }
    const folders = children.filter((n) => n.type === 'folder')
    const plain = children.filter((n) => n.type !== 'folder' && !SHOT.test(n.path))
    for (const node of plain) out.push({ path: node.path, name: node.path.split('/').pop() ?? '', depth, folder: false, problems: node.problems })
    for (const [key, group] of shots) {
      const has = (suffix: string) => group.some((n) => n.path.endsWith(suffix))
      const main = group.find((n) => n.path.endsWith('.shot.md')) ?? group[0]
      out.push({
        path: main.path,
        name: key.split('/').pop() ?? key,
        depth,
        folder: false,
        problems: group.reduce((sum, n) => sum + n.problems, 0),
        shot: { keyframe: has('.keyframe.png'), prompt: has('.prompt.md'), clip: has('.clip.mp4') },
        children: group.filter((n) => n !== main).map((n) => n.path),
      })
      if (expanded.value.has(main.path)) {
        for (const child of group.filter((n) => n !== main))
          out.push({ path: child.path, name: child.path.split('/').pop() ?? '', depth: depth + 1, folder: false, problems: child.problems })
      }
    }
    for (const node of folders) {
      out.push({ path: node.path, name: node.path.split('/').pop() ?? '', depth, folder: true, problems: count(node.path) })
      if (!closed.value.has(node.path)) walk(node.path, depth + 1)
    }
  }
  walk('', 0)
  return out
})

const closed = ref(new Set<string>())
function toggle(row: Row) {
  const set = row.folder ? closed : expanded
  const next = new Set(set.value)
  const key = row.path
  if (next.has(key)) next.delete(key)
  else next.add(key)
  set.value = next
}

const to = (p: string) => `/projects/${slug.value}/${p}`
const lines = computed(() => (open.value?.text ?? '').split('\n'))
const problemsAt = computed(() => {
  const out = new Map<number, string>()
  for (const p of open.value?.problems ?? []) out.set(p.line, p.severity)
  return out
})
const media = computed(() => (path.value && MEDIA.has(kindOf(path.value)) ? kindOf(path.value) : ''))
const errors = computed(() => status.value?.errors ?? 0)

/** What can be drafted from the open path: the bible and every chapter from project.md, one chapter from its plot
 *  or its shots folder. */
const drafts = computed(() => {
  const p = path.value
  if (p === 'project.md') return [{ label: 'Draft bible', what: 'bible' as const, chapter: '' }, { label: 'Draft all shots', what: 'shots' as const, chapter: '' }]
  const plot = /^plot\/(.+)\.plot\.md$/.exec(p) ?? /^shots\/([^/]+)\/?$/.exec(p)
  return plot ? [{ label: 'Draft shots', what: 'shots' as const, chapter: plot[1] }] : []
})
const fresh = ref(false)
const drafting = ref(false)
async function draft(what: 'bible' | 'shots', chapter: string) {
  drafting.value = true
  try {
    await draftProject(slug.value, what, chapter, fresh.value)
    status.value = await projectStatus(slug.value)
    problem.value = ''
  } catch (failure) {
    problem.value = String(failure instanceof Error ? failure.message : failure)
  }
  drafting.value = false
}
const live = computed(() => status.value?.runs ?? [])
watch(live, (now, before) => {
  if (before?.length && !now.length) void loadProject()
})
let statusPoll: ReturnType<typeof setInterval> | undefined
watch(
  slug,
  (now) => {
    clearInterval(statusPoll)
    if (now)
      statusPoll = setInterval(async () => {
        if (!document.hidden && slug.value) status.value = await projectStatus(slug.value).catch(() => status.value)
      }, 5000)
  },
  { immediate: true },
)
onBeforeUnmount(() => clearInterval(statusPoll))
</script>

<template>
  <main v-if="!slug" class="list">
    <header class="head">
      <h1>Projects</h1>
      <form class="new" @submit.prevent="make">
        <input v-model="title" placeholder="a title for a new project" aria-label="title" />
        <button class="primary" :disabled="!title.trim()">New project</button>
      </form>
    </header>
    <p v-if="problem" class="fail">{{ problem }}</p>
    <p v-if="!projects.length" class="muted">No projects yet. A project is a folder under output/projects/: every decision is a text file in it.</p>
    <ul class="cards">
      <li v-for="p in projects" :key="p.slug" class="card">
        <RouterLink :to="`/projects/${p.slug}/project.md`" class="body">
          <strong>{{ p.title }}</strong>
          <span class="muted mono">{{ p.slug }} · {{ p.engine }}</span>
          <span v-if="p.error" class="fail">{{ p.error }}</span>
          <span v-else class="muted">{{ p.chapters }} chapters · {{ p.shots }} shots · {{ p.members }} members</span>
        </RouterLink>
      </li>
    </ul>
  </main>

  <main v-else class="project" :class="`on-${tab}`">
    <nav class="tabs seg">
      <button :class="{ on: tab === 'files' }" @click="tab = 'files'">Files</button>
      <button :class="{ on: tab === 'editor' }" @click="tab = 'editor'">Editor</button>
    </nav>
    <aside class="files">
      <header class="pane-head">
        <RouterLink to="/projects" class="muted">Projects</RouterLink>
        <strong>{{ status?.title || slug }}</strong>
      </header>
      <ul class="tree mono">
        <li v-for="row in rows" :key="row.path" :class="{ here: row.path === path }" :style="{ paddingLeft: `${8 + row.depth * 14}px` }">
          <button v-if="row.folder || row.children?.length" class="quiet fold" @click="toggle(row)">
            {{ row.folder ? (closed.has(row.path) ? '▸' : '▾') : expanded.has(row.path) ? '▾' : '▸' }}
          </button>
          <span v-else class="fold" />
          <RouterLink :to="to(row.path)" @click="tab = 'editor'">{{ row.name }}{{ row.folder ? '/' : '' }}</RouterLink>
          <span v-if="row.shot" class="dots" title="keyframe · prompt · clip">
            <i :class="{ on: row.shot.keyframe }" /><i :class="{ on: row.shot.prompt }" /><i :class="{ on: row.shot.clip }" />
          </span>
          <span v-if="row.problems" class="count">{{ row.problems }}</span>
        </li>
      </ul>
    </aside>

    <section class="editor">
      <header class="pane-head">
        <span class="mono">{{ path || 'nothing open' }}</span>
        <span v-if="open?.made" class="muted">written by the engine</span>
        <span class="muted">{{ errors ? `${errors} error${errors === 1 ? '' : 's'} in the project` : 'lint clean' }}</span>
        <span v-if="drafts.length" class="actions">
          <label class="muted" title="ask the planner again instead of reusing its answers"><input v-model="fresh" type="checkbox" /> fresh</label>
          <button v-for="d in drafts" :key="d.label" :disabled="drafting || live.length > 0" @click="draft(d.what, d.chapter)">{{ d.label }}</button>
        </span>
      </header>
      <p v-if="problem" class="fail">{{ problem }}</p>
      <div v-if="media === 'picture'" class="media"><img :src="projectMedia(slug, path)" :alt="path" /></div>
      <div v-else-if="media === 'clip'" class="media"><video :src="projectMedia(slug, path)" controls /></div>
      <div v-else-if="media === 'sound'" class="media"><audio :src="projectMedia(slug, path)" controls /></div>
      <template v-else-if="open">
        <pre class="source mono"><code><span v-for="(text, i) in lines" :key="i" class="line" :class="problemsAt.get(i + 1)"><i>{{ i + 1 }}</i>{{ text }}
</span></code></pre>
        <ul v-if="open.problems.length" class="problems">
          <li v-for="(p, i) in open.problems" :key="i" :class="p.severity">
            <span class="mono">{{ p.line }}</span> <strong>{{ p.code }}</strong> {{ p.message }}
          </li>
        </ul>
      </template>
      <p v-else class="muted">Pick a file in the tree.</p>
    </section>
    <footer class="activity mono">
      <template v-if="live.length">
        <RouterLink v-for="r in live" :key="r.id" :to="`/runs/${r.id}`">{{ r.title }} · {{ r.done }}/{{ r.total }}{{ r.now ? ` · ${r.now}` : '' }}</RouterLink>
      </template>
      <span v-else class="muted">nothing of this project is queued</span>
    </footer>
  </main>
</template>

<style scoped>
.list {
  padding: var(--space-4);
  max-width: 1100px;
  margin: 0 auto;
  width: 100%;
}
.list .head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: var(--space-2);
  flex-wrap: wrap;
}
.new {
  display: flex;
  gap: var(--space-1);
}
.new input {
  min-width: 260px;
}
.cards {
  list-style: none;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: var(--space-2);
}
.cards a {
  text-decoration: none;
  color: inherit;
}
.fail {
  color: var(--fail);
}

.project {
  display: grid;
  grid-template-columns: minmax(220px, 280px) 1fr;
  grid-template-rows: 1fr auto;
  height: calc(100dvh - 56px);
  min-height: 0;
}
.activity {
  grid-column: 1 / -1;
  border-top: 1px solid var(--line);
  padding: 6px var(--space-2);
  font-size: var(--text-xs);
  display: flex;
  gap: var(--space-3);
  overflow-x: auto;
  white-space: nowrap;
}
.actions {
  margin-left: auto;
  display: flex;
  gap: var(--space-1);
  align-items: center;
}
.actions button {
  padding: 3px 10px;
}
.tabs {
  display: none;
}
.pane-head {
  display: flex;
  gap: var(--space-2);
  align-items: baseline;
  padding: var(--space-1) var(--space-2);
  border-bottom: 1px solid var(--line);
  font-size: var(--text-sm);
  min-height: 36px;
}
.files {
  border-right: 1px solid var(--line);
  overflow: auto;
  min-height: 0;
}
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
.dots i.on {
  background: var(--done);
  border-color: var(--done);
}
.count {
  margin-left: auto;
  color: var(--fail);
  font-size: var(--text-xs);
}
.dots + .count {
  margin-left: 4px;
}
.editor {
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: auto;
}
.source {
  margin: 0;
  padding: var(--space-2) 0;
  font-size: var(--text-sm);
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
}
.line {
  display: block;
  padding: 0 var(--space-2) 0 52px;
  text-indent: -44px;
}
.line i {
  display: inline-block;
  width: 36px;
  margin-right: 8px;
  text-align: right;
  color: var(--dim);
  font-style: normal;
  text-indent: 0;
}
.line.error {
  background: var(--fail-back);
}
.line.warning {
  background: var(--warn-back);
}
.problems {
  border-top: 1px solid var(--line);
  margin: 0;
  padding: var(--space-2);
  list-style: none;
  font-size: var(--text-sm);
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.problems .error strong {
  color: var(--fail);
}
.problems .warning strong {
  color: var(--warn);
}
.media {
  padding: var(--space-2);
}
.media img,
.media video {
  max-width: 100%;
  max-height: 70vh;
}

@media (max-width: 760px) {
  .project {
    grid-template-columns: 1fr;
    grid-template-rows: auto 1fr auto;
  }
  .tabs {
    display: flex;
    margin: var(--space-1);
  }
  .project.on-files .editor,
  .project.on-editor .files {
    display: none;
  }
}
</style>
