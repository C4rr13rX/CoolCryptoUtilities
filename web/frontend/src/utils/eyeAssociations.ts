import type { Silhouette } from './silhouette'

export type Expression = 'affectionate-tired' | 'amused' | 'wonder' | 'neutral'

export interface EyeAssociation {
  version: 1
  id?: string
  concept: string
  specific_concept?: string
  expression: Expression
  silhouette: Silhouette
  confirmed_at: string
  origin_node?: string
  journal_summary?: string
  certainty_100_met?: boolean
  invariant_count?: number
  context_summary?: string
  observation_count?: number
}

export interface PublishSilhouettePayload {
  concept: string
  specific_concept?: string
  expression: Expression
  silhouette: Silhouette
  part_variables?: Record<string, number>
  context_metadata?: Record<string, string | number | boolean>
  journal_note?: string
  origin_node?: string
  train_brain?: boolean
}

export const ASSOCIATION_KEY = 'wizard-eye-associations-v1'
export const MAX_ASSOCIATIONS = 64

export function conceptKey(value: string): string {
  return value
    .replace(/^(?:txt:word_|silhouette:|concept:)/i, '')
    .normalize('NFKC')
    .trim()
    .toLocaleLowerCase()
    .replace(/\s+/g, ' ')
}

export function isValidAssociation(value: unknown): value is EyeAssociation {
  if (!value || typeof value !== 'object') return false
  const v = value as EyeAssociation
  return (
    v.version === 1
    && typeof v.concept === 'string'
    && v.concept.trim().length > 0
    && v.concept.length <= 120
    && ['affectionate-tired', 'amused', 'wonder', 'neutral'].includes(v.expression)
    && typeof v.silhouette?.path === 'string'
    && v.silhouette.path.length > 0
    && v.silhouette.path.length <= 128000
    && /^[MLZ0-9 .-]+$/.test(v.silhouette.path)
    && Number.isInteger(v.silhouette.width)
    && v.silhouette.width > 0
    && v.silhouette.width <= 512
    && Number.isInteger(v.silhouette.height)
    && v.silhouette.height > 0
    && v.silhouette.height <= 512
    && Array.isArray(v.silhouette.vector)
    && v.silhouette.vector.length === 16
    && v.silhouette.vector.every(
      (number: unknown) => typeof number === 'number' && Number.isFinite(number) && number >= 0 && number <= 1,
    )
  )
}

export function readAssociations(): EyeAssociation[] {
  try {
    const values = JSON.parse(localStorage.getItem(ASSOCIATION_KEY) || '[]')
    if (!Array.isArray(values)) return []
    return values.slice(0, MAX_ASSOCIATIONS).filter(isValidAssociation)
  } catch {
    return []
  }
}

export function mergeAssociations(primary: EyeAssociation[], secondary: EyeAssociation[]): EyeAssociation[] {
  const byKey = new Map<string, EyeAssociation>()
  for (const item of [...primary, ...secondary]) {
    if (!isValidAssociation(item)) continue
    const key = conceptKey(item.concept)
    const prev = byKey.get(key)
    if (!prev) {
      byKey.set(key, item)
    } else {
      const prevTs = Date.parse(prev.confirmed_at || '') || 0
      const itemTs = Date.parse(item.confirmed_at || '') || 0
      if (itemTs > prevTs) {
        byKey.set(key, { ...prev, ...item })
      } else {
        byKey.set(key, { ...item, ...prev })
      }
    }
  }
  return Array.from(byKey.values())
    .sort((a, b) => (Date.parse(b.confirmed_at || '') || 0) - (Date.parse(a.confirmed_at || '') || 0))
    .slice(0, MAX_ASSOCIATIONS)
}

export function saveAssociation(value: EyeAssociation): EyeAssociation[] {
  if (!value.concept || value.concept.length > 120) throw new Error('Enter a concept label of 1–120 characters.')
  if (value.silhouette.path.length > 128000) throw new Error('The outline is too complex. Use a simpler cutout.')
  const values = [
    value,
    ...readAssociations().filter(previous => conceptKey(previous.concept) !== conceptKey(value.concept)),
  ].slice(0, MAX_ASSOCIATIONS)
  try {
    localStorage.setItem(ASSOCIATION_KEY, JSON.stringify(values))
  } catch {
    // Ignore storage quota errors while returning in-memory associations
  }
  return values
}

export async function fetchSyncedAssociations(): Promise<EyeAssociation[]> {
  const local = readAssociations()
  try {
    const resp = await fetch('/api/wizard-chat/silhouettes/', { method: 'GET' })
    if (!resp.ok) return local
    const data = await resp.json()
    const remoteRaw: unknown[] = Array.isArray(data?.associations) ? data.associations : []
    const remote = remoteRaw.filter(isValidAssociation)
    const merged = mergeAssociations(remote, local)
    try {
      localStorage.setItem(ASSOCIATION_KEY, JSON.stringify(merged))
    } catch {
      // Ignore storage quota errors
    }
    return merged
  } catch {
    return local
  }
}

export async function publishAssociationToBrain(payload: PublishSilhouettePayload): Promise<Record<string, any>> {
  const resp = await fetch('/api/wizard-chat/silhouettes/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      ...payload,
      train_brain: payload.train_brain ?? true,
      origin_node: payload.origin_node || 'revenir-studio',
    }),
  })
  const data = await resp.json()
  if (!resp.ok || data?.ok === false) {
    throw new Error(data?.error || `Silhouette training sync failed (HTTP ${resp.status})`)
  }
  if (Array.isArray(data.associations)) {
    const merged = mergeAssociations(data.associations.filter(isValidAssociation), readAssociations())
    try {
      localStorage.setItem(ASSOCIATION_KEY, JSON.stringify(merged))
    } catch {
      // Ignore storage quota errors
    }
  }
  return data
}

export function matchAssociation(concepts: string[], values: EyeAssociation[]): EyeAssociation | undefined {
  const keys = new Set(concepts.map(conceptKey))
  return values.find(value => {
    const cKey = conceptKey(value.concept)
    if (keys.has(cKey)) return true
    if (value.specific_concept) {
      const sKey = conceptKey(value.specific_concept)
      if (keys.has(sKey) || keys.has(`${cKey}:${sKey}`)) return true
    }
    return false
  })
}
