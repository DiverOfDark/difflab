<script setup lang="ts">
import { computed, ref } from 'vue'
import { approveProject, makeProject, projectMedia, type ProjectTarget } from '../../api'

const props = defineProps<{ slug: string; path: string; kind: string; target: ProjectTarget | null; version: string }>()
const emit = defineEmits<{ changed: [] }>()

const busy = ref(false)
const said = ref('')
const url = computed(() => `${projectMedia(props.slug, props.path)}?v=${props.version}`)

async function approve() {
  busy.value = true
  try {
    await approveProject(props.slug, [props.path])
    said.value = 'approved'
    emit('changed')
  } catch (error) {
    said.value = String(error instanceof Error ? error.message : error)
  }
  busy.value = false
}

async function redo() {
  busy.value = true
  try {
    const made = await makeProject(props.slug, [props.path], '', true)
    said.value = made.queued.length ? `queued, about ${made.minutes} min` : 'nothing to make'
    emit('changed')
  } catch (error) {
    said.value = String(error instanceof Error ? error.message : error)
  }
  busy.value = false
}
</script>

<template>
  <div class="media">
    <div v-if="target" class="bar">
      <span class="state" :class="target.state">{{ target.state }}</span>
      <span v-if="target.blocked" class="muted">{{ target.blocked }}</span>
      <button :disabled="busy || target.state === 'approved'" @click="approve">Approve</button>
      <button :disabled="busy" @click="redo">Redo</button>
      <span class="muted">{{ said }}</span>
    </div>
    <img v-if="kind === 'picture'" :src="url" :alt="path" />
    <video v-else-if="kind === 'clip'" :src="url" controls />
    <audio v-else-if="kind === 'sound'" :src="url" controls />
    <p v-else class="muted">{{ path }} is not shown here.</p>
  </div>
</template>

<style scoped>
.media {
  padding: var(--space-2);
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
}
.bar {
  display: flex;
  gap: var(--space-2);
  align-items: center;
  font-size: var(--text-sm);
}
.bar button {
  padding: 3px 12px;
}
.state {
  font-family: var(--font-mono);
  text-transform: uppercase;
  font-size: var(--text-xs);
}
.state.approved,
.state.made {
  color: var(--done);
}
.state.flagged {
  color: var(--warn);
}
.state.stale,
.state.failed {
  color: var(--fail);
}
img,
video {
  max-width: 100%;
  max-height: 70vh;
  align-self: flex-start;
}
</style>
