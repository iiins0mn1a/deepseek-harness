/**
 * Tracks a running token estimate and at most one pending replacement price. A replacement without a
 * preceding claim contributes zero delta. This permits replay but can leave the estimate stale.
 * @see [Projection semantics](../README.md#projection-semantics)
 * @module @deepseek-ai/dsh-token-meter/surface-projection
 */

import { deriveEventMessage, isSurfaceEvent, SessionSeq } from '@deepseek-ai/dsh-session'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
// Type-only: the `compaction/*` SessionEventMap merges (shadow-price events).
import type {} from '@deepseek-ai/dsh-compaction'
import { estimateMessage } from './estimate.ts'

/**
 * One armed shadow price: the heuristic tokens of the surface range the
 * IMMEDIATELY following event replaces. Plain JSON — it is part of the
 * persisted unit state while armed.
 */
export interface ShadowPriceClaim {
  /** Declared inclusive first surface-node seq of the priced range. */
  start: SessionSeq
  /** Declared inclusive last surface-node seq of the priced range. */
  end: SessionSeq
  /** Heuristic tokens of the priced range under the fixed estimator. */
  tokens: number
}

/** One event's effect on a running surface-token total. */
export interface SurfaceTokensFold {
  /** Signed change in the surface total; 0 for events off the surface. */
  readonly deltaTokens: number
  /** Claim to carry into the next event; undefined when none survives. */
  readonly claim: ShadowPriceClaim | undefined
}

/** Open turn and compaction state used to record rewindable surface snapshots. */
export interface SurfaceLifecycle {
  /** Whether a turn/start has no matching turn/end yet. */
  readonly openTurn: boolean
  /** Whether a compaction/start has no matching compaction/end or end-seed yet. */
  readonly openCompaction: boolean
}

/**
 * Advance the open turn and compaction state for one committed event.
 * @param state - open state before the event.
 * @param event - committed session event.
 * @returns updated state, or undefined when the event does not change it.
 */
export function nextSurfaceLifecycle(
  state: SurfaceLifecycle,
  event: SessionEvent,
): SurfaceLifecycle | undefined {
  const type: string = event.type
  switch (type) {
    case 'turn/start':
      return state.openTurn ? undefined : { ...state, openTurn: true }
    case 'turn/end':
      return state.openTurn ? { ...state, openTurn: false } : undefined
    case 'compaction/start':
      return state.openCompaction ? undefined : { ...state, openCompaction: true }
    case 'compaction/end':
    case 'session/end-seed':
      return state.openCompaction ? { ...state, openCompaction: false } : undefined
    default:
      return undefined
  }
}

/** One state snapshot recorded at a closed event for a later surface rewind. */
export interface RewindSnapshot<T> {
  /** Event sequence after which the value was recorded. */
  readonly seq: SessionSeq
  /** Fold state at that sequence. */
  readonly value: T
}

/**
 * Find the state after the latest closed event at or before a rewind target.
 * @param snapshots - recorded snapshots in ascending sequence order.
 * @param throughSeq - inclusive rewind target.
 * @returns the latest recorded value, or undefined when no snapshot precedes the target.
 */
export function resolveRewindSnapshot<T>(
  snapshots: readonly RewindSnapshot<T>[],
  throughSeq: SessionSeq,
): T | undefined {
  let low = 0
  let high = snapshots.length - 1
  let found: T | undefined
  while (low <= high) {
    const middle = Math.floor((low + high) / 2)
    const snapshot = snapshots[middle]
    if (snapshot === undefined) break
    if (snapshot.seq <= throughSeq) {
      found = snapshot.value
      low = middle + 1
    } else {
      high = middle - 1
    }
  }
  return found
}

/**
 * Fold one committed event onto a running surface-token total.
 *
 * A shadow-price event arms a claim; any other event expires it, and a
 * surface `replace` consumes the claim naming its exact range — the
 * producers append the metering event and the replacement synchronously
 * adjacent, so a surviving claim always prices the very next event.
 * A replace with no claim folds with zero delta because the bounded state
 * cannot reconstruct the replaced range. An armed claim for another range
 * still fails because the adjacent events contradict each other.
 * @param claim - the claim armed by the immediately preceding event, if any.
 * @param event - the next committed session event.
 * @returns the signed token delta and the claim state after this event.
 * @throws when a replacement arrives with an armed claim for a different
 *   range — the metering event was adjacent, so this is a live producer's
 *   shadow-price contract violation, not historical data, and must fail
 *   loud rather than let the total drift.
 */
export function foldSurfaceProjection(
  claim: ShadowPriceClaim | undefined,
  event: SessionEvent,
): SurfaceTokensFold {
  // A rewind restores prior totals from the caller's snapshot. No claim survives it.
  if (event.type === 'session/surface-rewind') return { deltaTokens: 0, claim: undefined }
  if (event.type === 'compaction/summary' || event.type === 'compaction/prune') {
    const { shadowedRange, shadowedTokenCount } = event.data
    return {
      deltaTokens: 0,
      claim: {
        start: SessionSeq(shadowedRange.start),
        end: SessionSeq(shadowedRange.end),
        tokens: shadowedTokenCount,
      },
    }
  }
  if (!isSurfaceEvent(event)) return { deltaTokens: 0, claim: undefined }
  const message = deriveEventMessage(event)
  const tokens = message === null ? 0 : estimateMessage(message)
  const op = event.surfaceOp
  if (op === 'append') return { deltaTokens: tokens, claim: undefined }
  // Sessions recorded before the shadow-price protocol log replacements with
  // no adjacent metering event; the bounded state cannot reconstruct the
  // replaced range's price, so fold those neutrally — historical replay
  // degrades to drift instead of failing.
  if (claim === undefined) return { deltaTokens: 0, claim: undefined }
  if (claim.start !== op.startSeq || claim.end !== op.endSeq) {
    throw new Error(
      `token surface: replace at seq ${event.seq} over range ${op.startSeq}-${op.endSeq} has no adjacent shadow price`
      + ` (armed claim covers ${claim.start}-${claim.end})`,
    )
  }
  return { deltaTokens: tokens - claim.tokens, claim: undefined }
}
