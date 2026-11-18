<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import {
  createProject,
  deleteProject,
  draftProject,
  importProject,
  listProjects,
  makeProject,
  projectFile,
  projectStatus,
  projectTree,
  projectVersion,
  projectZip,
  runProject,
  uploadToProject,
  type ProjectFile,
  type ProjectNode,
  type ProjectStatus,
  type ProjectSummary,
} from '../api'
import DeleteButton from '../components/DeleteButton.vue'
import AgentPane from '../components/project/AgentPane.vue'
import FileTree from '../components/project/FileTree.vue'
import FolderView from '../components/project/FolderView.vue'
import TypedForm from '../components/project/TypedForm.vue'
import MediaViewer from '../components/project/MediaViewer.vue'
import ProjectFilm from '../components/project/ProjectFilm.vue'
import ReadyView from '../components/project/ReadyView.vue'
import StartView from '../components/project/StartView.vue'
import SourceEditor from '../components/project/SourceEditor.vue'

const route = useRoute()
const router = useRouter()

const slug = computed(() => (typeof route.params.slug === 'string' ? route.params.slug : ''))
const path = computed(() => {
  const given = route.params.path
  return Array.isArray(given) ? given.join('/') : typeof given === 'string' ? given : ''
})
const said = (failure: unknown) => String(failure instanceof Error ? failure.message : failure)

// --- the list ------------------------------------------------------------------------------------
const projects = ref<ProjectSummary[]>([])
const title = ref('')
const problem = ref('')

async function loadList() {
  try {
    projects.value = await listProjects()
    problem.value = ''
  } catch (failure) {
    problem.value = said(failure)
  }
}

async function make() {
  if (!title.value.trim()) return
  try {
    const made = await createProject(title.value.trim())
    title.value = ''
    await router.push(`/projects/${made.slug}/project.md`)
  } catch (failure) {
    problem.value = said(failure)
  }
}

const importing = ref(false)
async function upload(event: Event) {
  const input = event.target as HTMLInputElement
  const zip = input.files?.[0]
  input.value = ''
  if (!zip) return
  importing.value = true
  try {
    const made = await importProject(zip)
    await router.push(`/projects/${made.slug}/project.md`)
  } catch (failure) {
    problem.value = said(failure)
  }
  importing.value = false
}

// --- one project ---------------------------------------------------------------------------------
const nodes = ref<ProjectNode[]>([])
const missing = ref<{ path: string; state: string }[]>([])
const version = ref('')
const open = ref<ProjectFile | null>(null)
const status = ref<ProjectStatus | null>(null)
const tab = ref<'files' | 'editor' | 'agent'>('editor')

/** What is selected where the person is reading: it rides along with a message to the agent. */
function selection(): string {
  const active = document.activeElement
  if (active instanceof HTMLTextAreaElement && active.closest('.editor')) return active.value.slice(active.selectionStart, active.selectionEnd)
  return window.getSelection()?.toString() ?? ''
}
const attention = ref(false)
let poll: ReturnType<typeof setInterval> | undefined
let statusPoll: ReturnType<typeof setInterval> | undefined

const MEDIA = new Set(['picture', 'clip', 'sound', 'file'])
const kindOf = (p: string) => nodes.value.find((n) => n.path === p)?.type ?? ''

async function loadProject() {
  if (!slug.value) return
  try {
    const tree = await projectTree(slug.value)
    nodes.value = tree.nodes
    missing.value = tree.missing
    version.value = tree.version
    status.value = await projectStatus(slug.value)
    await loadFile()
    problem.value = ''
  } catch (failure) {
    problem.value = said(failure)
  }
}

async function loadFile() {
  const p = path.value
  if (!p || MEDIA.has(kindOf(p)) || kindOf(p) === 'folder' || !kindOf(p)) {
    open.value = null
    return
  }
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
    clearInterval(statusPoll)
    if (now) {
      void loadProject()
      poll = setInterval(tick, 1000)
      statusPoll = setInterval(async () => {
        if (!document.hidden && slug.value) status.value = await projectStatus(slug.value).catch(() => status.value)
      }, 5000)
    } else void loadList()
  },
  { immediate: true },
)
watch(path, () => {
  tab.value = 'editor'
  void loadFile().catch((failure) => (problem.value = said(failure)))
})
onBeforeUnmount(() => {
  clearInterval(poll)
  clearInterval(statusPoll)
})

const media = computed(() => (path.value && MEDIA.has(kindOf(path.value)) ? kindOf(path.value) : ''))

/** What the open path is shown as: the start or readiness view for project.md, the film for shots/ and a
 *  chapter's folder, the timeline docked under any file of a shot. */
const projectView = ref<'view' | 'source' | 'start'>('view')
watch(path, () => (projectView.value = 'view'))
/** A typed file opens as its form; Source is the exact text the agent reads and writes. */
const editAs = ref<'form' | 'source'>('form')
const folderView = computed(() => (['characters', 'locations', 'props', 'style', 'inbox', 'film'].includes(path.value.replace(/\/$/, '')) ? path.value.replace(/\/$/, '') : ''))
const prepared = computed(() => (status.value?.chapters.length ?? 0) > 0)
const film = computed(() => {
  const found = /^shots(?:\/([^/]+))?\/?$/.exec(path.value)
  return found ? { chapter: found[1] ?? '' } : null
})
const shotOf = computed(() => {
  const found = /^shots\/([^/]+)\/(\d+)\.(shot\.md|keyframe\.png|prompt\.md|clip\.mp4|review\.md)$/.exec(path.value)
  return found ? { chapter: found[1], shot: `shots/${found[1]}/${found[2]}.shot.md`, suffix: found[3] } : null
})
function openShot(shot: string) {
  const suffix = shotOf.value?.suffix ?? 'shot.md'
  const wanted = shot.replace(/shot\.md$/, suffix)
  const exists = nodes.value.some((n) => n.path === wanted)
  void router.push(`/projects/${slug.value}/${exists ? wanted : shot}`)
}
const openPath = (p: string) => router.push(`/projects/${slug.value}/${p}`)
const errors = computed(() => status.value?.errors ?? 0)
const target = computed(() => status.value?.made?.targets[path.value] ?? null)

// --- drafting, making, running -------------------------------------------------------------------
const drafts = computed(() => {
  const p = path.value
  if (p === 'project.md')
    return [
      { label: 'Draft bible', what: 'bible' as const, chapter: '' },
      { label: 'Draft all shots', what: 'shots' as const, chapter: '' },
    ]
  const plot = /^plot\/(.+)\.plot\.md$/.exec(p) ?? /^shots\/([^/]+)\/?$/.exec(p)
  return plot ? [{ label: 'Draft shots', what: 'shots' as const, chapter: plot[1] }] : []
})
const makes = computed(() => {
  const p = path.value
  if (/^(characters|locations|props|style)\/[^/]+\/?$/.test(p)) return [{ label: 'Make pictures', what: 'pictures' }]
  if (/^plot\/.+\.plot\.md$/.test(p) || /^shots\/[^/]+\/?$/.test(p)) return [{ label: 'Make pictures', what: 'pictures' }]
  if (p === 'project.md') return [{ label: 'Make all pictures', what: 'pictures' }]
  return []
})
const fresh = ref(false)
const busy = ref(false)
const note = ref('')

async function act(work: () => Promise<string>) {
  busy.value = true
  try {
    note.value = await work()
    status.value = await projectStatus(slug.value)
    problem.value = ''
  } catch (failure) {
    problem.value = said(failure)
  }
  busy.value = false
}
const draft = (what: 'bible' | 'shots', chapter: string) =>
  act(async () => {
    const queued = await draftProject(slug.value, what, chapter, fresh.value)
    return `drafting in ${queued.runs.length} run${queued.runs.length === 1 ? '' : 's'}`
  })
const makeHere = (what: string) =>
  act(async () => {
    const made = await makeProject(slug.value, [path.value === 'project.md' ? '' : path.value], what, fresh.value)
    return made.queued.length ? `${made.queued.length} queued, about ${made.minutes} min${made.waiting.length ? ` · ${made.waiting.length} wait` : ''}` : 'nothing to make'
  })
const run = () =>
  act(async () => {
    const ran = await runProject(slug.value)
    const refused = Object.entries(ran.refused)
    return `${ran.runs.length} runs queued${refused.length ? ` · not ready: ${refused.map(([c, why]) => `${c} (${why})`).join('; ')}` : ''}`
  })

async function dropped(folder: string, chosen: File[]) {
  await act(async () => {
    const placed = await uploadToProject(slug.value, folder, chosen)
    return `${placed.placed.length} file${placed.placed.length === 1 ? '' : 's'} into ${folder}`
  })
  await loadProject()
}

const live = computed(() => status.value?.runs ?? [])
watch(live, (now, before) => {
  if (before?.length && !now.length) void loadProject()
})
</script>

<template>
  <main v-if="!slug" class="list">
    <header class="head">
      <h1>Projects</h1>
      <form class="new" @submit.prevent="make">
        <input v-model="title" placeholder="a title for a new project" aria-label="title" />
        <button class="primary" :disabled="!title.trim()">New project</button>
        <label class="button" :class="{ busy: importing }" title="a zip a project's download made, as a new project">
          {{ importing ? 'uploading…' : 'Upload .zip' }}
          <input type="file" accept=".zip,application/zip" hidden :disabled="importing" @change="upload" />
        </label>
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
          <span v-else class="muted">{{ p.chapters }} chapters · {{ p.shots }} shots · {{ p.members }} members{{ p.live ? ` · ${p.live} running` : '' }}</span>
        </RouterLink>
        <footer class="foot">
          <a class="button" :href="projectZip(p.slug)" :download="`${p.slug}.zip`" title="the whole folder as a zip">download .zip</a>
          <DeleteButton
            :remove="() => deleteProject(p.slug, p.title)"
            :what="`${p.title} and everything made in it`"
            :disabled="!!p.live"
            why="cancel its runs first"
            @deleted="loadList"
            @failed="problem = $event"
          />
        </footer>
      </li>
    </ul>
  </main>

  <main v-else class="project" :class="`on-${tab}`">
    <nav class="tabs seg">
      <button :class="{ on: tab === 'files' }" @click="tab = 'files'">Files</button>
      <button :class="{ on: tab === 'editor' }" @click="tab = 'editor'">Editor</button>
      <button :class="{ on: tab === 'agent' }" @click="tab = 'agent'">Agent</button>
    </nav>
    <aside class="files">
      <header class="pane-head">
        <RouterLink to="/projects" class="muted">Projects</RouterLink>
        <strong>{{ status?.title || slug }}</strong>
        <label class="muted filter" title="only what has problems or is not made"><input v-model="attention" type="checkbox" /> attention</label>
      </header>
      <FileTree :slug="slug" :nodes="nodes" :missing="missing" :here="path" :attention="attention" @open="tab = 'editor'" @drop="dropped" />
    </aside>

    <section class="editor">
      <header class="pane-head">
        <span class="mono">{{ path || 'nothing open' }}</span>
        <span class="muted">{{ errors ? `${errors} error${errors === 1 ? '' : 's'} in the project` : 'lint clean' }}</span>
        <span v-if="drafts.length || makes.length" class="actions">
          <label class="muted" title="ask again: the planner's answers, or new seeds"><input v-model="fresh" type="checkbox" /> fresh</label>
          <button v-for="d in drafts" :key="d.label" :disabled="busy || live.length > 0" @click="draft(d.what, d.chapter)">{{ d.label }}</button>
          <button v-for="m in makes" :key="m.label" :disabled="busy" @click="makeHere(m.what)">{{ m.label }}</button>
        </span>
      </header>
      <p v-if="problem" class="fail pad">{{ problem }}</p>
      <template v-if="path === 'project.md' && projectView !== 'source'">
        <nav class="views seg">
          <button :class="{ on: true }">{{ prepared && projectView !== 'start' ? 'Ready' : 'Start' }}</button>
          <button @click="projectView = 'source'">Source</button>
        </nav>
        <ReadyView v-if="prepared && projectView !== 'start'" :slug="slug" :version="version" @open="openPath" @start="projectView = 'start'" />
        <StartView v-else :slug="slug" :version="version" @prepared="loadProject" />
      </template>
      <nav v-else-if="path === 'project.md'" class="views seg">
        <button @click="projectView = 'view'">{{ prepared ? 'Ready' : 'Start' }}</button>
        <button class="on">Source</button>
      </nav>
      <template v-if="path !== 'project.md' || projectView === 'source'">
        <ProjectFilm v-if="film" :slug="slug" :chapter="film.chapter" focus="" :viewer="true" :version="version" @open="openPath" @noted="note = $event" />
        <MediaViewer v-else-if="media" :slug="slug" :path="path" :kind="media" :target="target" :version="version" @changed="loadProject" />
        <FolderView
          v-else-if="folderView"
          :slug="slug"
          :path="folderView"
          :nodes="nodes"
          :targets="status?.made?.targets ?? {}"
          :version="version"
          @open="openPath"
          @changed="loadProject"
        />
        <template v-else-if="open">
          <nav v-if="open.data" class="views seg">
            <button :class="{ on: editAs === 'form' }" @click="editAs = 'form'">Form</button>
            <button :class="{ on: editAs === 'source' }" @click="editAs = 'source'">Source</button>
          </nav>
          <TypedForm v-if="open.data && editAs === 'form'" :key="`form-${open.path}`" :slug="slug" :file="open" :version="version" @saved="loadProject" @reload="loadProject" />
          <SourceEditor v-else :key="open.path" :slug="slug" :file="open" @saved="loadProject" @reload="loadProject" />
        </template>
        <p v-else class="muted pad">Pick a file in the tree.</p>
      </template>
      <ProjectFilm v-if="shotOf" :slug="slug" :chapter="shotOf.chapter" :focus="shotOf.shot" :viewer="false" :version="version" @open="openShot" />
    </section>

    <AgentPane class="agent-pane" :slug="slug" :open="path" :selection="selection" @changed="loadProject" />

    <footer class="activity mono">
      <RouterLink v-for="r in live" :key="r.id" :to="`/runs/${r.id}`">{{ r.title }} · {{ r.done }}/{{ r.total }}{{ r.now ? ` · ${r.now}` : '' }}</RouterLink>
      <span v-if="!live.length" class="muted">nothing of this project is queued</span>
      <span v-if="note" class="muted">{{ note }}</span>
      <span class="spacer" />
      <span v-if="status?.made?.flagged.length" class="warn">{{ status.made?.flagged.length }} flagged</span>
      <button class="primary" :disabled="busy || errors > 0" :title="errors ? 'fix the lint errors first' : 'render every chapter that is ready'" @click="run">
        Run · {{ status?.made?.render_minutes ?? 0 }} min
      </button>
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
.foot {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: var(--space-1);
  padding: var(--space-1) var(--space-2);
  border-top: 1px solid var(--line);
}
.button {
  border: 1px solid var(--line);
  border-radius: var(--radius-btn);
  padding: 2px 8px;
  font-size: var(--text-xs);
  color: var(--muted);
  cursor: pointer;
  white-space: nowrap;
}
.new .button {
  display: inline-flex;
  align-items: center;
  border-color: var(--border-strong);
  color: var(--text);
  font-size: var(--text-sm);
  font-weight: var(--weight-medium);
  padding: 0 15px;
}
.button:hover {
  color: var(--accent);
  border-color: var(--accent);
}
.button.busy {
  opacity: 0.6;
  cursor: progress;
}
.fail {
  color: var(--fail);
}
.warn {
  color: var(--warn);
}
.pad {
  padding: 0 var(--space-2);
}

.project {
  display: grid;
  grid-template-columns: minmax(220px, 280px) 1fr minmax(320px, 420px);
  grid-template-rows: 1fr auto;
  height: calc(100dvh - 56px);
  min-height: 0;
}
.tabs {
  display: none;
}
.pane-head {
  display: flex;
  gap: var(--space-2);
  align-items: center;
  padding: var(--space-1) var(--space-2);
  border-bottom: 1px solid var(--line);
  font-size: var(--text-sm);
  min-height: 40px;
}
.filter {
  margin-left: auto;
  font-size: var(--text-xs);
}
.files {
  border-right: 1px solid var(--line);
  overflow: auto;
  min-height: 0;
}
.editor {
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: auto;
}
.agent-pane {
  min-height: 0;
}
.views {
  margin: var(--space-1) var(--space-2) 0;
  align-self: flex-start;
}
@media (max-width: 1100px) and (min-width: 761px) {
  .project {
    grid-template-columns: minmax(200px, 240px) 1fr minmax(280px, 340px);
  }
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
.activity {
  grid-column: 1 / -1;
  border-top: 1px solid var(--line);
  padding: 6px var(--space-2);
  font-size: var(--text-xs);
  display: flex;
  gap: var(--space-3);
  align-items: center;
  overflow-x: auto;
  white-space: nowrap;
}
.activity .spacer {
  flex: 1;
}
.activity button {
  padding: 3px 12px;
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
  .project.on-files .agent-pane,
  .project.on-editor .files,
  .project.on-editor .agent-pane,
  .project.on-agent .files,
  .project.on-agent .editor {
    display: none;
  }
}
</style>
