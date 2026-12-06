<template>
  <details class="silhouette-studio">
    <summary>
      Teach the eye a silhouette · Sensory Manifold &amp; Rapid Diplomat Sync ({{ associations.length }})
    </summary>
    <p class="studio-intro">
      Upload an isolated object or select a silhouette synced from the <strong>Rapid Diplomat All-Day Camera Journal</strong>.
      Saving trains the <strong>Wizard Brain</strong>, updates empirical part-collection invariants, and packs a <code>.wbrain</code> v4 shard.
    </p>

    <div class="fields">
      <label>
        Object image
        <input type="file" accept="image/png,image/webp,image/jpeg" @change="load" />
      </label>
      <label>
        Background
        <select v-model="mode" @change="convert">
          <option value="alpha">Transparent cutout</option>
          <option value="border">Flat background</option>
        </select>
      </label>
      <label>
        Threshold {{ threshold }}
        <input v-model.number="threshold" type="range" min="1" max="200" @input="convert" />
      </label>
      <label>
        Concept
        <input v-model="concept" maxlength="120" placeholder="e.g. bird, human, mug" />
      </label>
      <label>
        Specific Sub-Type (optional)
        <input v-model="specificConcept" maxlength="120" placeholder="e.g. perching cardinal, walking pedestrian" />
      </label>
      <label>
        Expression
        <select v-model="expression">
          <option value="affectionate-tired">Affectionate and tired</option>
          <option value="amused">Nearly amused</option>
          <option value="wonder">Wonder</option>
          <option value="neutral">Neutral</option>
        </select>
      </label>
      <label class="journal-field">
        Journal / Context Note
        <input
          v-model="journalNote"
          maxlength="500"
          placeholder="e.g. Morning patio observation, perched quietly near feeder…"
        />
      </label>
    </div>

    <div v-if="silhouette" class="preview-row">
      <svg
        :viewBox="`0 0 ${silhouette.width} ${silhouette.height}`"
        role="img"
        aria-label="Silhouette to review"
      >
        <path :d="silhouette.path" fill="currentColor" fill-rule="evenodd" />
      </svg>
      <div class="preview-meta">
        <div><strong>Grid:</strong> {{ silhouette.width }}×{{ silhouette.height }} · 16-bin occupancy</div>
        <div v-if="activeOriginNode"><strong>Source:</strong> {{ activeOriginNode }}</div>
        <div v-if="lastTraceSummary" class="trace-badge">{{ lastTraceSummary }}</div>
      </div>
    </div>

    <div class="actions">
      <button
        type="button"
        class="btn-train"
        :disabled="!silhouette || !concept.trim() || saving"
        @click="confirm"
      >
        {{ saving ? 'Saving & Training…' : 'Save & Train Wizard Brain' }}
      </button>
      <button type="button" :disabled="syncing" @click="syncFromBackend">
        {{ syncing ? 'Syncing…' : 'Sync Rapid Diplomat Silhouettes' }}
      </button>
      <button type="button" :disabled="!silhouette" @click="downloadSvg">Download SVG</button>
      <button type="button" :disabled="!associations.length" @click="exportExamples">Export confirmed examples</button>
      <button type="button" :disabled="!associations.length" @click="forget">Forget saved associations</button>
    </div>

    <div v-if="associations.length" class="synced-gallery">
      <div class="gallery-header">
        <span>Saved &amp; Synced Silhouettes (click chip to preview live in 3D Eye):</span>
        <select v-model="originFilter" class="origin-filter">
          <option value="all">All sources ({{ associations.length }})</option>
          <option value="mobile">Rapid Diplomat / Peer</option>
          <option value="studio">This Browser / Studio</option>
        </select>
        <button
          v-if="previewedConcept"
          type="button"
          class="btn-clear-preview"
          @click="clearEyePreview"
        >
          Clear Eye Preview
        </button>
      </div>
      <div class="chip-list">
        <button
          v-for="item in filteredAssociations"
          :key="item.id || item.concept"
          type="button"
          class="sil-chip"
          :class="{ active: previewedConcept === item.concept }"
          :title="chipTooltip(item)"
          @click="selectChip(item)"
        >
          <svg :viewBox="`0 0 ${item.silhouette.width} ${item.silhouette.height}`" class="chip-svg">
            <path :d="item.silhouette.path" fill="currentColor" fill-rule="evenodd" />
          </svg>
          <span class="chip-label">
            {{ item.concept }}<small v-if="item.specific_concept"> · {{ item.specific_concept }}</small>
          </span>
          <span v-if="item.origin_node && !item.origin_node.startsWith('revenir')" class="chip-origin">
            📱 {{ item.origin_node }}
          </span>
        </button>
      </div>
    </div>

    <p role="status" class="status-line">{{ status }}</p>
  </details>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { foregroundMask, maskToSilhouette, type Silhouette } from '@/utils/silhouette'
import {
  ASSOCIATION_KEY,
  readAssociations,
  saveAssociation,
  fetchSyncedAssociations,
  publishAssociationToBrain,
  type Expression,
  type EyeAssociation,
} from '@/utils/eyeAssociations'

const emit = defineEmits<{
  changed: [values: EyeAssociation[]]
  preview: [value: EyeAssociation | undefined]
}>()

const mode = ref<'alpha' | 'border'>('alpha')
const threshold = ref(32)
const concept = ref('')
const specificConcept = ref('')
const journalNote = ref('')
const expression = ref<Expression>('affectionate-tired')
const silhouette = ref<Silhouette>()
const activeOriginNode = ref('')
const lastTraceSummary = ref('')
const status = ref('No image loaded. Upload a cutout or sync Rapid Diplomat silhouettes.')
const saving = ref(false)
const syncing = ref(false)
const originFilter = ref<'all' | 'mobile' | 'studio'>('all')
const previewedConcept = ref('')
const associations = ref<EyeAssociation[]>(readAssociations())

let pixels: ImageData | undefined
let loadGeneration = 0

const filteredAssociations = computed(() => {
  if (originFilter.value === 'mobile') {
    return associations.value.filter(a => a.origin_node && !a.origin_node.startsWith('revenir'))
  }
  if (originFilter.value === 'studio') {
    return associations.value.filter(a => !a.origin_node || a.origin_node.startsWith('revenir'))
  }
  return associations.value
})

onMounted(() => {
  syncFromBackend(true)
})

function chipTooltip(item: EyeAssociation): string {
  const parts = [`Concept: ${item.concept}`, `Expression: ${item.expression}`]
  if (item.specific_concept) parts.push(`Sub-type: ${item.specific_concept}`)
  if (item.origin_node) parts.push(`Origin: ${item.origin_node}`)
  if (item.context_summary) parts.push(`Context: ${item.context_summary}`)
  if (item.journal_summary) parts.push(`Note: ${item.journal_summary}`)
  return parts.join(' | ')
}

function selectChip(item: EyeAssociation) {
  silhouette.value = item.silhouette
  concept.value = item.concept
  specificConcept.value = item.specific_concept || ''
  expression.value = item.expression
  journalNote.value = item.journal_summary || ''
  activeOriginNode.value = item.origin_node || 'revenir-studio'
  previewedConcept.value = item.concept
  emit('preview', item)
  status.value = `Previewing '${item.concept}' in the 3D Eye (${item.origin_node || 'local'}${item.journal_summary ? ` — "${item.journal_summary}"` : ''}).`
}

function clearEyePreview() {
  previewedConcept.value = ''
  emit('preview', undefined)
  status.value = 'Live Eye preview cleared; Eye returned to conversational concept recall.'
}

async function syncFromBackend(silent = false) {
  syncing.value = true
  try {
    const merged = await fetchSyncedAssociations()
    associations.value = merged
    emit('changed', merged)
    if (!silent) {
      const mobileCount = merged.filter(a => a.origin_node && !a.origin_node.startsWith('revenir')).length
      status.value = `Synced ${merged.length} silhouette association(s) (${mobileCount} from Rapid Diplomat / peer nodes).`
    }
  } catch (error) {
    if (!silent) {
      status.value = error instanceof Error ? error.message : 'Could not sync silhouettes from server.'
    }
  } finally {
    syncing.value = false
  }
}

async function load(event: Event) {
  const file = (event.target as HTMLInputElement).files?.[0]
  const generation = ++loadGeneration
  pixels = undefined
  silhouette.value = undefined
  activeOriginNode.value = 'revenir-studio'
  if (!file) return
  if (!['image/png', 'image/webp', 'image/jpeg'].includes(file.type) || file.size > 12 * 1024 * 1024) {
    status.value = 'Choose a PNG, WebP, or JPEG smaller than 12 MB.'
    return
  }
  try {
    const bitmap = await createImageBitmap(file)
    if (generation !== loadGeneration) {
      bitmap.close()
      return
    }
    const scale = Math.min(1, 256 / Math.max(bitmap.width, bitmap.height))
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, Math.round(bitmap.width * scale))
    canvas.height = Math.max(1, Math.round(bitmap.height * scale))
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    bitmap.close()
    if (generation !== loadGeneration) return
    pixels = ctx.getImageData(0, 0, canvas.width, canvas.height)
    convert()
  } catch (error) {
    status.value = error instanceof Error ? error.message : 'Image could not be decoded.'
  }
}

function convert() {
  silhouette.value = undefined
  if (!pixels) return
  try {
    silhouette.value = maskToSilhouette(foregroundMask(pixels, mode.value, threshold.value), pixels.width, pixels.height)
    status.value = 'Review the outline before saving & training the Wizard Brain.'
  } catch (error) {
    status.value = error instanceof Error ? error.message : 'Outline extraction failed.'
  }
}

async function confirm() {
  if (!silhouette.value || !concept.value.trim()) return
  saving.value = true
  lastTraceSummary.value = ''
  try {
    const confirmedAt = new Date().toISOString()
    const trimmedConcept = concept.value.trim()
    const trimmedSpec = specificConcept.value.trim()
    const trimmedNote = journalNote.value.trim()

    const localEntry: EyeAssociation = {
      version: 1,
      concept: trimmedConcept,
      specific_concept: trimmedSpec || undefined,
      expression: expression.value,
      silhouette: silhouette.value,
      confirmed_at: confirmedAt,
      origin_node: activeOriginNode.value || 'revenir-studio',
      journal_summary: trimmedNote || undefined,
    }
    const localValues = saveAssociation(localEntry)
    associations.value = localValues
    emit('changed', localValues)
    previewedConcept.value = trimmedConcept
    emit('preview', localEntry)

    const result = await publishAssociationToBrain({
      concept: trimmedConcept,
      specific_concept: trimmedSpec || undefined,
      expression: expression.value,
      silhouette: silhouette.value,
      journal_note: trimmedNote || undefined,
      origin_node: activeOriginNode.value || 'revenir-studio',
      train_brain: true,
    })

    const merged = await fetchSyncedAssociations()
    associations.value = merged
    emit('changed', merged)

    const trace = result.decision_trace || {}
    const certLabel = trace.certainty_100_met
      ? '100% invariant certainty verified'
      : trace.invariant_conditions_satisfied
        ? 'invariants satisfied'
        : 'envelope updated'
    const shardId = result.wbrain_shard?.shard_id ? ` · .wbrain shard ${result.wbrain_shard.shard_id}` : ''
    const nextGrp = trace.predicted_next_group ? ` · next group → ${trace.predicted_next_group}` : ''
    lastTraceSummary.value = `${certLabel}${nextGrp}`
    status.value = `Saved & trained Wizard Brain (${result.brain_trained?.local_corpus_indexed || 1} Q&A neurons indexed, ${certLabel}${shardId}).`
  } catch (error) {
    status.value = error instanceof Error
      ? `Saved locally in browser; backend training note: ${error.message}`
      : 'Saved locally, but backend training request failed.'
  } finally {
    saving.value = false
  }
}

function download(text: string, type: string, name: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function downloadSvg() {
  if (silhouette.value) download(silhouette.value.svg, 'image/svg+xml', 'wizard-silhouette.svg')
}

function exportExamples() {
  const examples = associations.value
    .map(value =>
      JSON.stringify({
        version: 1,
        kind: 'confirmed-concept-silhouette',
        concept: value.concept,
        specific_concept: value.specific_concept || '',
        expression: value.expression,
        origin_node: value.origin_node || 'revenir-studio',
        journal_summary: value.journal_summary || '',
        confirmed_at: value.confirmed_at,
        coordinate_space: 'silhouette-occupancy-4x4-v1',
        vector: value.silhouette.vector,
        path: value.silhouette.path,
        width: value.silhouette.width,
        height: value.silhouette.height,
      }),
    )
    .join('\n')
  download(examples + '\n', 'application/x-ndjson', 'wizard-silhouette-examples.jsonl')
}

async function forget() {
  try {
    localStorage.removeItem(ASSOCIATION_KEY)
    await fetch('/api/wizard-chat/silhouettes/?all=true', { method: 'DELETE' }).catch(() => undefined)
    associations.value = []
    previewedConcept.value = ''
    emit('changed', [])
    emit('preview', undefined)
    status.value = 'Saved & synced silhouette associations cleared.'
  } catch {
    status.value = 'Browser storage could not be cleared.'
  }
}
</script>

<style scoped>
.silhouette-studio { padding: .6rem 1rem; color: #dac7e4; font-size: .75rem; border-top: 1px solid #bda4cd30; max-height: 46vh; overflow: auto; flex-shrink: 0; }
summary { cursor: pointer; font-weight: 600; }
.studio-intro { margin: .35rem 0 .55rem; color: #cbb6d9; line-height: 1.35; }
.fields, .actions { display: flex; flex-wrap: wrap; gap: .6rem; margin-bottom: .45rem; }
label { display: grid; gap: .25rem; }
.journal-field { flex: 1 1 280px; }
.journal-field input { max-width: 100%; width: 100%; }
input, select, button { color: #f0dcef; background: #170f24; border: 1px solid #75617e; border-radius: 6px; padding: .3rem .5rem; max-width: 240px; }
button { cursor: pointer; }
button:disabled { opacity: .45; cursor: default; }
.btn-train { background: #2d1b4e; border-color: #a87be0; font-weight: 600; }
.preview-row { display: flex; align-items: center; gap: .8rem; margin: .45rem 0; }
.preview-row svg { display: block; width: 108px; height: 108px; background: #ada1b31a; color: #e9d9ef; border-radius: 6px; flex-shrink: 0; }
.preview-meta { display: grid; gap: .25rem; font-size: .72rem; color: #cdb9da; }
.trace-badge { color: #9ef0c8; font-weight: 500; }
.synced-gallery { margin-top: .5rem; padding-top: .45rem; border-top: 1px dashed #bda4cd35; }
.gallery-header { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; margin-bottom: .4rem; color: #cbb6d9; }
.origin-filter { padding: .18rem .4rem; font-size: .7rem; }
.btn-clear-preview { padding: .18rem .45rem; font-size: .7rem; border-color: #9e7bb8; }
.chip-list { display: flex; flex-wrap: wrap; gap: .4rem; }
.sil-chip { display: inline-flex; align-items: center; gap: .35rem; max-width: none; padding: .22rem .5rem; border-radius: 999px; background: #1e1330; border: 1px solid #6b5478; font-size: .72rem; }
.sil-chip.active { border-color: #c79bff; background: #341f54; box-shadow: 0 0 8px #a87be055; }
.chip-svg { width: 18px; height: 18px; color: #f2e4fa; flex-shrink: 0; }
.chip-origin { font-size: .65rem; color: #9ad8f5; }
.status-line { margin: .4rem 0 0; color: #dfcde9; }
</style>
