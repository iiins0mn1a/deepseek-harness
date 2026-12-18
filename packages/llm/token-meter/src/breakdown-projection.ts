/**
 * Heuristic composition of the current retained surface, independent of route
 * image pricing and provider usage. The current state keeps the surviving
 * system prompts and one running surface total; every other node is priced
 * only as a delta. Each closed surface change also records a rewind snapshot,
 * so snapshot memory grows with closed surface changes and retained system
 * prompts.
 */

import { z } from 'zod'
import { deriveEventMessage, isSurfaceEvent, SessionSeq } from '@deepseek-ai/dsh-session'
import type { SessionEvent, SurfaceEvent } from '@deepseek-ai/dsh-session'
import { canonicalHeader } from '@deepseek-ai/dsh-session-store'
import type { ProjectionDefinition } from '@deepseek-ai/dsh-session-projection'
// Type-only: the `compaction/*` SessionEventMap merges (shadow-price events).
import type {} from '@deepseek-ai/dsh-compaction'
import { estimateMessage, estimateToolsTokens } from './estimate.ts'
import { nextSurfaceLifecycle, resolveRewindSnapshot } from './surface-projection.ts'
// Type-only: the client projection key and value declaration.
import type {} from './projection.ts'

const tokenCount = z.number().int().nonnegative()
const sessionSeq = z.number().int().nonnegative().max(Number.MAX_SAFE_INTEGER).transform(SessionSeq)

const breakdownSchema = z.object({
  systemTokens: tokenCount,
  toolsTokens: tokenCount,
  messageTokens: tokenCount,
}).strict()

/** One surviving `system/message` node and its heuristic price. */
const systemNodeSchema = z.object({
  seq: sessionSeq,
  tokens: tokenCount,
}).strict()

/**
 * Shadow price armed by the `compaction/summary` or `compaction/prune` event
 * immediately before a replacement: the replaced range, its heuristic price,
 * and the surviving system prompts inside it.
 */
const claimSchema = z.object({
  start: sessionSeq,
  end: sessionSeq,
  tokens: tokenCount,
  systemSeqs: z.array(sessionSeq),
}).strict()

/** Plain-JSON checkpoint: current prices, rewind snapshots, lifecycle, and an armed claim. */
const breakdownSnapshotValueSchema = z.object({
  systems: z.array(systemNodeSchema),
  surfaceTokens: tokenCount,
  toolsTokens: tokenCount,
}).strict()

const breakdownSnapshotSchema = z.object({
  seq: sessionSeq,
  value: breakdownSnapshotValueSchema,
}).strict()

const contextBreakdownStateSchema = z.object({
  systems: z.array(systemNodeSchema),
  surfaceTokens: tokenCount,
  claim: claimSchema.optional(),
  breakdown: breakdownSchema,
  openTurn: z.boolean(),
  openCompaction: z.boolean(),
  dirty: z.boolean(),
  snapshots: z.array(breakdownSnapshotSchema),
}).strict()
type ContextBreakdownState = z.infer<typeof contextBreakdownStateSchema>
type SystemNode = ContextBreakdownState['systems'][number]
type BreakdownClaim = z.infer<typeof claimSchema>
type BreakdownSnapshot = z.infer<typeof breakdownSnapshotSchema>

/** The system prompts and surface total after one surface event. */
interface SurfaceTotals {
  readonly systems: SystemNode[]
  readonly surfaceTokens: number
}

/**
 * Place one surface event's priced node.
 * @param state - state before the event, without its armed claim.
 * @param claim - shadow price armed by the immediately preceding event, if any.
 * @param event - the surface event.
 * @param tokens - the event message's heuristic price.
 * @returns the system prompts and surface total after the event.
 * @throws when a metered replacement names another range than its claim, or
 *   puts a system message in place of a metered range.
 */
function placeSurfaceEvent(
  state: ContextBreakdownState,
  claim: BreakdownClaim | undefined,
  event: SurfaceEvent,
  tokens: number,
): SurfaceTotals {
  const op = event.surfaceOp
  const node: SystemNode = { seq: event.seq, tokens }
  const isSystem = event.type === 'system/message'
  if (op === 'append') {
    return { systems: isSystem ? [...state.systems, node] : state.systems, surfaceTokens: state.surfaceTokens + tokens }
  }
  if (claim !== undefined) {
    if (claim.start !== op.startSeq || claim.end !== op.endSeq) {
      throw new Error(
        `context breakdown: replace at seq ${event.seq} over range ${op.startSeq}-${op.endSeq} has no adjacent shadow price`
        + ` (armed claim covers ${claim.start}-${claim.end})`,
      )
    }
    if (isSystem) {
      throw new Error(
        `context breakdown: replace at seq ${event.seq} puts a system message in place of a metered range;`
        + ' its order among the surviving system prompts is unknown',
      )
    }
    const shadowed = new Set<number>(claim.systemSeqs)
    return {
      systems: state.systems.filter(system => !shadowed.has(system.seq)),
      surfaceTokens: state.surfaceTokens + tokens - claim.tokens,
    }
  }
  const index = op.startSeq === op.endSeq ? state.systems.findIndex(system => system.seq === op.startSeq) : -1
  const replaced = state.systems[index]
  if (replaced === undefined) {
    // Bounded state cannot price an unmetered non-system range, so it folds at
    // zero delta; current producers meter every such replacement.
    return { systems: state.systems, surfaceTokens: state.surfaceTokens }
  }
  return {
    systems: isSystem ? state.systems.with(index, node) : state.systems.toSpliced(index, 1),
    surfaceTokens: state.surfaceTokens + tokens - replaced.tokens,
  }
}

/** Publish totals, keeping the previous breakdown object when its figures are unchanged. */
function withTotals(state: ContextBreakdownState, totals: SurfaceTotals): ContextBreakdownState {
  const surfaceTokens = Math.max(0, totals.surfaceTokens)
  const systemTokens = totals.systems.reduce((sum, system) => sum + system.tokens, 0)
  const messageTokens = Math.max(0, surfaceTokens - systemTokens)
  const breakdown = systemTokens === state.breakdown.systemTokens && messageTokens === state.breakdown.messageTokens
    ? state.breakdown
    : { systemTokens, toolsTokens: state.breakdown.toolsTokens, messageTokens }
  return { ...state, systems: totals.systems, surfaceTokens, breakdown }
}

/** Drop an armed claim; the state is returned unchanged when none is armed. */
function withoutClaim(state: ContextBreakdownState): ContextBreakdownState {
  if (state.claim === undefined) return state
  const { claim: _expired, ...unclaimed } = state
  return unclaimed
}

/** Capture the composition fields restored by a surface rewind. */
function snapshotBreakdown(state: ContextBreakdownState, seq: SessionSeq): BreakdownSnapshot {
  return {
    seq,
    value: {
      systems: state.systems,
      surfaceTokens: state.surfaceTokens,
      toolsTokens: state.breakdown.toolsTokens,
    },
  }
}

/** Update lifecycle and record a snapshot at the first closed state after a change. */
function finalizeBreakdown(state: ContextBreakdownState, event: SessionEvent): ContextBreakdownState {
  let next = state
  const lifecycle = nextSurfaceLifecycle(state, event)
  if (lifecycle !== undefined) next = { ...next, ...lifecycle }
  if (!next.openTurn && !next.openCompaction && (next.dirty || next.snapshots.length === 0)) {
    next = { ...next, snapshots: [...next.snapshots, snapshotBreakdown(next, event.seq)], dirty: false }
  }
  return next
}

/**
 * Context composition with every surviving system message classified as
 * system tokens; all other visible prices are messages.
 * Appends add their price; a replacement subtracts the shadow price of the
 * adjacent `compaction/summary` or `compaction/prune` event, whose
 * `shadowedSeqs` also name the system prompts it removes, and a system-prompt
 * rewrite subtracts the retained price of the system node it replaces. Tools
 * are priced from the latest request header. No route pricing applies.
 */
export const contextBreakdownProjectionDefinition = {
  key: 'contextBreakdown',
  stateVersion: 8,
  stateSchema: contextBreakdownStateSchema,
  init: (): ContextBreakdownState => ({
    systems: [],
    surfaceTokens: 0,
    breakdown: { systemTokens: 0, toolsTokens: 0, messageTokens: 0 },
    openTurn: false,
    openCompaction: false,
    dirty: false,
    snapshots: [],
  }),
  apply: (state, event) => {
    if (event.type === 'session/surface-rewind') {
      const value = resolveRewindSnapshot(state.snapshots, event.data.throughSeq)
      if (value === undefined) {
        throw new Error(`context breakdown: rewind throughSeq ${event.data.throughSeq} has no captured surface state`)
      }
      const { claim: _claim, ...unclaimed } = state
      const restored: ContextBreakdownState = {
        ...unclaimed,
        systems: value.systems,
        surfaceTokens: value.surfaceTokens,
        breakdown: { ...unclaimed.breakdown, toolsTokens: value.toolsTokens },
        dirty: true,
      }
      return finalizeBreakdown(withTotals(restored, {
        systems: restored.systems,
        surfaceTokens: restored.surfaceTokens,
      }), event)
    }
    let next: ContextBreakdownState
    if (event.type === 'compaction/summary' || event.type === 'compaction/prune') {
      const shadowed = new Set<number>(event.data.shadowedSeqs)
      next = {
        ...state,
        claim: {
          start: SessionSeq(event.data.shadowedRange.start),
          end: SessionSeq(event.data.shadowedRange.end),
          tokens: event.data.shadowedTokenCount,
          systemSeqs: state.systems.filter(system => shadowed.has(system.seq)).map(system => system.seq),
        },
      }
    } else {
      // A claim prices only the event immediately after its metering event.
      const unclaimed = withoutClaim(state)
      if (event.type === 'request/header') {
        const toolsTokens = estimateToolsTokens(canonicalHeader(event.data.header))
        next = toolsTokens === unclaimed.breakdown.toolsTokens
          ? unclaimed
          : { ...unclaimed, breakdown: { ...unclaimed.breakdown, toolsTokens } }
      } else if (!isSurfaceEvent(event)) {
        next = unclaimed
      } else {
        const message = deriveEventMessage(event)
        const tokens = message === null ? 0 : estimateMessage(message)
        next = withTotals(unclaimed, placeSurfaceEvent(unclaimed, state.claim, event, tokens))
      }
    }
    if (next !== state) next = { ...next, dirty: true }
    return finalizeBreakdown(next, event)
  },
  wire: {
    viewSchema: breakdownSchema,
    view: state => state.breakdown,
    summary: false,
  },
} satisfies ProjectionDefinition<'contextBreakdown', ContextBreakdownState>
