/** Current recovery facts and closed rewind snapshots; positional attachment prices remain a rebuildable cache. */
import { z } from 'zod'
import { assembleAssistantStream } from '@deepseek-ai/dsh-llm'
import type { TokenUsage } from '@deepseek-ai/dsh-llm'
import { deriveEventMessage, SessionSeq } from '@deepseek-ai/dsh-session'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { canonicalHeader } from '@deepseek-ai/dsh-session-store'
import type { ProjectionDefinition } from '@deepseek-ai/dsh-session-projection'
import { estimateContent, estimateMessage, ROLE_OVERHEAD } from './estimate.ts'
import { nextSurfaceLifecycle, resolveRewindSnapshot } from './surface-projection.ts'

const seqSchema = z.number().int().nonnegative().max(Number.MAX_SAFE_INTEGER).transform(SessionSeq)
const countSchema = z.number()
const usageFields = z.looseObject({
  inputTokens: countSchema,
  outputTokens: countSchema,
  totalTokens: countSchema.optional(),
  cacheReadTokens: countSchema.optional(),
  cacheWriteTokens: countSchema.optional(),
  reasoningTokens: countSchema.optional(),
})
// Keep provider fields and optional-property presence exactly as recorded.
const usageSchema = z.custom<TokenUsage>(value => usageFields.safeParse(value).success)

const stepStartSchema = z.object({ turn: z.number(), step: z.number() }).strict()
const anchorSchema = z.object({
  headerSeq: seqSchema.nullable(),
  assistantTokens: countSchema,
  usage: usageSchema.nullable(),
}).strict()

const measurementSnapshotValueSchema = z.object({
  headerSeq: seqSchema.nullable(),
  stepStart: stepStartSchema.nullable(),
  anchor: anchorSchema.nullable(),
  invalidSeq: seqSchema.nullable(),
}).strict()

const measurementSnapshotSchema = z.object({
  seq: seqSchema,
  value: measurementSnapshotValueSchema,
}).strict()

const measurementStateSchema = z.object({
  headerSeq: seqSchema.nullable(),
  stepStart: stepStartSchema.nullable(),
  anchor: anchorSchema.nullable(),
  invalidSeq: seqSchema.nullable(),
  openTurn: z.boolean(),
  openCompaction: z.boolean(),
  dirty: z.boolean(),
  snapshots: z.array(measurementSnapshotSchema),
}).strict()

/** Current header reference, open step, latest usage anchor, and closed rewind snapshots. */
export type MeasurementState = z.infer<typeof measurementStateSchema>
type MeasurementSnapshot = z.infer<typeof measurementSnapshotSchema>

/**
 * Advance one measurement prefix without mutating its previous state.
 * @param state - measurement facts before the candidate event.
 * @param event - next committed journal event.
 * @returns updated measurement facts.
 * @throws the original measurement error for invalid boundaries or payloads.
 */
export function advanceMeasurement(state: MeasurementState, event: SessionEvent): MeasurementState {
  switch (event.type) {
    case 'request/header':
      canonicalHeader(event.data.header)
      return { ...state, headerSeq: event.seq }
    case 'step/start':
      if (state.stepStart !== null) {
        throw new Error(`token meter: step/start at seq ${event.seq} arrived before turn ${state.stepStart.turn}/step ${state.stepStart.step} ended`)
      }
      return { ...state, stepStart: { turn: event.data.turn, step: event.data.step } }
    case 'step/end':
      if (state.stepStart === null
        || state.stepStart.turn !== event.data.turn
        || state.stepStart.step !== event.data.step) {
        throw new Error(`token meter: step/end at seq ${event.seq} has no matching step/start event`)
      }
      return { ...state, stepStart: null }
    case 'assistant/message': {
      if (state.stepStart === null
        || state.stepStart.turn !== event.data.turn
        || state.stepStart.step !== event.data.step) {
        throw new Error(`token meter: assistant/message at seq ${event.seq} has no matching step/start event`)
      }
      let assistantTokens: number
      let usage: TokenUsage | null = null
      if (event.data.usage !== undefined && state.headerSeq !== null) {
        const content = assembleAssistantStream(event.data.stream).blocks()
        assistantTokens = content.length === 0 ? 0 : estimateContent(content) + ROLE_OVERHEAD
        usage = event.data.usage
      } else {
        const message = deriveEventMessage(event)
        assistantTokens = message === null ? 0 : estimateMessage(message)
      }
      return { ...state, anchor: { headerSeq: state.headerSeq, assistantTokens, usage } }
    }
    default:
      return state
  }
}

/** Capture the recovery facts restored by a surface rewind. */
function snapshotMeasurement(state: MeasurementState, seq: SessionSeq): MeasurementSnapshot {
  return {
    seq,
    value: {
      headerSeq: state.headerSeq,
      stepStart: state.stepStart,
      anchor: state.anchor,
      invalidSeq: state.invalidSeq,
    },
  }
}

/** Update lifecycle and record a snapshot at the first closed state after a change. */
function finalizeMeasurement(state: MeasurementState, event: SessionEvent): MeasurementState {
  let next = state
  const lifecycle = nextSurfaceLifecycle(state, event)
  if (lifecycle !== undefined) next = { ...next, ...lifecycle }
  if (!next.openTurn && !next.openCompaction && (next.dirty || next.snapshots.length === 0)) {
    next = { ...next, snapshots: [...next.snapshots, snapshotMeasurement(next, event.seq)], dirty: false }
  }
  return next
}

/** Host-only measurement facts plus closed rewind snapshots. */
export const measurementProjectionDefinition = {
  key: 'tokenMeasurement',
  stateVersion: 3,
  stateSchema: measurementStateSchema,
  init: (): MeasurementState => ({
    headerSeq: null,
    stepStart: null,
    anchor: null,
    invalidSeq: null,
    openTurn: false,
    openCompaction: false,
    dirty: false,
    snapshots: [],
  }),
  apply: (state, event) => {
    if (event.type === 'session/surface-rewind') {
      const value = resolveRewindSnapshot(state.snapshots, event.data.throughSeq)
      if (value === undefined) {
        throw new Error(`token measurement: rewind throughSeq ${event.data.throughSeq} has no captured state`)
      }
      return finalizeMeasurement({
        ...state,
        headerSeq: value.headerSeq,
        stepStart: value.stepStart,
        anchor: value.anchor,
        invalidSeq: value.invalidSeq,
        dirty: true,
      }, event)
    }
    let next = state
    if (state.invalidSeq === null) {
      try {
        next = advanceMeasurement(state, event)
      } catch (_error) {
        // Retain the first failed position. measure() repeats the calculation there
        // to report its original error without blocking unrelated projection units.
        next = { ...state, invalidSeq: event.seq }
      }
    }
    if (next !== state) next = { ...next, dirty: true }
    return finalizeMeasurement(next, event)
  },
} satisfies ProjectionDefinition<'tokenMeasurement', MeasurementState>
