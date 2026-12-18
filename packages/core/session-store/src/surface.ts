/**
 * The surface fold: replays `surfaceOp` markers and message projections over a
 * session event log, as one complete pass ({@link foldSurface}) or
 * incrementally behind `session.surface` ({@link SurfaceManager}).
 *
 * @module @deepseek-ai/dsh-session-store/surface
 */

import type { Message, ToolSchema } from '@deepseek-ai/dsh-llm'
import {
  assertSourceEventReferences,
  deriveEventMessage,
  MESSAGE_PROJECTION_EVENT_TYPES,
  SessionLogOffset,
  SessionSeq,
  validateSessionEventData,
  validateSurfaceMetadata,
} from '@deepseek-ai/dsh-session'
import type {
  SessionEvent,
  SessionMessageProjection,
  SessionSeqCursor,
  SessionSurface,
  SurfaceFoldReplacement,
  SurfaceFoldResult,
  SurfaceOp,
  SystemSurfaceNode,
} from '@deepseek-ai/dsh-session'

/** Whether a payload field is a JSON object rather than an array or scalar. */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** Mutable state shared by complete and incremental folds. */
interface SurfaceFoldState {
  nodes: SessionSeq[]
  replaceGeneration: number
  contentGeneration: number
  projectedMessages: Map<SessionSeq, Message>
  projections: Set<SessionMessageProjection>
}

/** Surface and message-projection state captured after one replayed event. */
interface SurfaceStateSnapshot {
  readonly nodes: readonly SessionSeq[]
  readonly projectedMessages: ReadonlyMap<SessionSeq, Message>
  readonly projections: ReadonlySet<SessionMessageProjection>
}

/** Resolve the historical surface state a rewind target restores. */
type SurfaceRewindHistory = (throughSeq: SessionSeq) => SurfaceStateSnapshot

/** A validated replacement transition that has not mutated fold state yet. */
interface SurfaceReplacePlan extends SurfaceFoldReplacement {
  kind: 'replace'
  startIdx: number
  endIdx: number
}

/** One validated surface transition that has not mutated fold state yet. */
type SurfacePlan =
  | { kind: 'append'; seq: SessionSeq }
  | SurfaceReplacePlan
  | { kind: 'project'; projection: SessionMessageProjection; messages: ReadonlyMap<SessionSeq, Message> }
  | { kind: 'rewind'; seq: SessionSeq; snapshot: SurfaceStateSnapshot }

/** Create an empty surface fold state. */
function createFoldState(): SurfaceFoldState {
  return { nodes: [], replaceGeneration: 0, contentGeneration: 0, projectedMessages: new Map(), projections: new Set() }
}

/** Copy the mutable parts of one fold state for a historical rewind target. */
function snapshotSurfaceState(state: SurfaceFoldState): SurfaceStateSnapshot {
  return {
    nodes: [...state.nodes],
    projectedMessages: new Map(state.projectedMessages),
    projections: new Set(state.projections),
  }
}

/** Read one event from the committed log or the following candidate batch. */
function surfaceEventAt(
  events: readonly SessionEvent[],
  baseSeq: SessionLogOffset,
  candidates: readonly SessionEvent[] | undefined,
  seq: number,
): SessionEvent | undefined {
  const index = seq - baseSeq
  if (index < 0) return undefined
  return index < events.length ? events[index] : candidates?.[index - events.length]
}

/** Reject a rewind while the current log has an open turn or compaction, or the target lies inside a historical one. */
function assertRewindPreconditions(
  read: (seq: number) => SessionEvent | undefined,
  event: SessionEvent<'session/surface-rewind'>,
  baseSeq: SessionLogOffset,
): void {
  if (baseSeq !== 0) {
    throw new Error('surface rewind requires a surface fold over the complete session log')
  }
  if (event.data.throughSeq >= event.seq) {
    throw new Error(`surface rewind at seq ${event.seq}: throughSeq ${event.data.throughSeq} must reference an earlier event`)
  }
  let openTurn = false
  let openCompaction = false
  let targetOpenTurn = false
  let targetOpenCompaction = false
  const throughSeq = event.data.throughSeq
  for (let seq = 0; seq < event.seq; seq++) {
    const prior = read(seq)
    if (prior === undefined) {
      throw new Error(`surface rewind at seq ${event.seq} cannot inspect event seq ${seq}`)
    }
    // Compaction brackets are plugin-owned event names, so this core fold matches
    // their released vocabulary without depending on the compaction package.
    const type: string = prior.type
    switch (type) {
      case 'turn/start':
        openTurn = true
        break
      case 'turn/end':
        openTurn = false
        break
      case 'compaction/start':
        openCompaction = true
        break
      case 'compaction/end':
        openCompaction = false
        break
      case 'session/end-seed':
        openCompaction = false
        break
      default:
        break
    }
    if (seq === throughSeq) {
      targetOpenTurn = openTurn
      targetOpenCompaction = openCompaction
    }
  }
  if (openTurn) throw new Error(`surface rewind at seq ${event.seq}: cannot rewind while a turn is open`)
  if (openCompaction) throw new Error(`surface rewind at seq ${event.seq}: cannot rewind while a compaction is open`)
  if (targetOpenTurn) {
    throw new Error(`surface rewind at seq ${event.seq}: throughSeq ${throughSeq} is inside an open turn`)
  }
  if (targetOpenCompaction) {
    throw new Error(`surface rewind at seq ${event.seq}: throughSeq ${throughSeq} is inside an open compaction`)
  }
}

/** Resolve tool additions against their immutable historical request header. */
function assertDeveloperHeader(
  event: SessionEvent,
  read: (seq: number) => SessionEvent | undefined,
): void {
  if (event.type !== 'developer/message') return
  validateSessionEventData(event, `developer/message at seq ${event.seq}`)
  if (event.data.headerSeq === undefined) return
  const headerSeq = event.data.headerSeq
  const headerEvent = read(headerSeq)
  if (headerSeq >= event.seq || headerEvent?.type !== 'request/header') {
    throw new Error('developer/message headerSeq must reference an earlier request/header')
  }
  for (const block of event.data.message.content) {
    if (block.type !== 'tool-addition') continue
    const definitions = headerEvent.data.header.tools?.filter(tool => tool.name === block.toolName) ?? []
    if (definitions.length !== 1) {
      throw new Error(`developer/message tool-addition "${block.toolName}" must name exactly one tool in headerSeq ${headerSeq}`)
    }
    const definition = definitions[0] as ToolSchema
    if (typeof definition.description !== 'string' || !isRecord(definition.parameters)) {
      throw new Error(`developer/message tool-addition "${block.toolName}" requires a complete tool definition in headerSeq ${headerSeq}`)
    }
    if (Object.hasOwn(definition, 'deferLoading') && definition.deferLoading !== true) {
      throw new Error('developer/message referenced tool deferLoading must be true when present')
    }
  }
}

/** Locate one replacement range without mutating the current fold state. */
function replacementRange(
  state: SurfaceFoldState,
  op: Extract<SurfaceOp, { op: 'replace' }>,
): Pick<SurfaceReplacePlan, 'startIdx' | 'endIdx' | 'shadowedSeqs'> {
  const startIdx = state.nodes.indexOf(op.startSeq)
  if (startIdx === -1) {
    throw new Error(`surface replace: start seq ${op.startSeq} not found in surface`)
  }
  const endIdx = state.nodes.indexOf(op.endSeq)
  if (endIdx === -1) {
    throw new Error(`surface replace: end seq ${op.endSeq} not found in surface`)
  }
  if (startIdx > endIdx) {
    throw new Error(`surface replace: start seq ${op.startSeq} (index ${startIdx}) is after end seq ${op.endSeq} (index ${endIdx})`)
  }
  return {
    startIdx,
    endIdx,
    shadowedSeqs: state.nodes.slice(startIdx, endIdx + 1),
  }
}

/**
 * Deep structural equality over the session-event JSON value domain
 * (null/boolean/number/string, arrays, plain objects). Replaces
 * `node:util`'s isDeepStrictEqual to keep this module browser-safe.
 */
function isDeepEqualJson(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false
    return a.every((item, i) => isDeepEqualJson(item, b[i]))
  }
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false
  const aKeys = Object.keys(a)
  const bRecord = b as Record<string, unknown>
  if (aKeys.length !== Object.keys(b).length) return false
  return aKeys.every(key => Object.hasOwn(b, key) && isDeepEqualJson((a as Record<string, unknown>)[key], bRecord[key]))
}

/** Restrict a tool-result replacement to one current result's content. */
function assertToolResultRewrite(
  event: SessionEvent,
  shadowedSeqs: readonly SessionSeq[],
  read: (seq: number) => SessionEvent | undefined,
): void {
  if (event.type !== 'tool/result') return
  if (shadowedSeqs.length !== 1) {
    throw new Error('tool/result surface replacement must rewrite exactly one current node')
  }
  for (const originalSeq of shadowedSeqs) {
    const original = read(originalSeq)
    if (original?.type !== 'tool/result') {
      throw new Error('tool/result surface replacement must target a current tool/result')
    }
    const originalRest = { ...original.data } as Record<string, unknown>
    const replacementRest = { ...event.data } as Record<string, unknown>
    originalRest['message'] = {
      ...original.data.message,
      content: null,
    }
    replacementRest['message'] = {
      ...event.data.message,
      content: null,
    }
    if (!isDeepEqualJson(originalRest, replacementRest)) {
      throw new Error('tool/result surface replacement may change only content')
    }
  }
}

/**
 * Protect the system prompt at surface node 0. A replacement covering node 0
 * while that node is a `system/message` must itself be a `system/message` over
 * exactly that node; later system nodes carry no protection and a compaction
 * range may shadow them.
 */
function assertSystemHeadRewrite(
  event: SessionEvent,
  state: SurfaceFoldState,
  startIdx: number,
  shadowedSeqs: readonly SessionSeq[],
  read: (seq: number) => SessionEvent | undefined,
): void {
  if (startIdx !== 0) return
  const head = read(state.nodes[0] as number)
  if (head?.type !== 'system/message') return
  if (event.type !== 'system/message' || shadowedSeqs.length !== 1) {
    throw new Error('surface replace: node 0 holds the system prompt and may be rewritten only by a system/message over exactly that node')
  }
}

/** Validate one event at its replay boundary and prepare its atomic fold transition. */
function planSurfaceEvent(
  state: SurfaceFoldState,
  event: SessionEvent,
  expectedSeq: SessionSeq,
  events: readonly SessionEvent[],
  baseSeq: SessionLogOffset,
  projections: readonly SessionMessageProjection[],
  candidates?: readonly SessionEvent[],
  rewindHistory?: SurfaceRewindHistory,
): SurfacePlan | undefined {
  if (event.seq !== expectedSeq) {
    throw new Error(`session event seq ${event.seq} is not contiguous; expected ${expectedSeq}`)
  }
  const surfaceOp = validateSurfaceMetadata(event)
  const read = (seq: number): SessionEvent | undefined => {
    return surfaceEventAt(events, baseSeq, candidates, seq)
  }
  assertDeveloperHeader(event, read)
  if (event.type === 'session/surface-rewind') {
    validateSessionEventData(event, `session/surface-rewind at seq ${event.seq}`)
    assertRewindPreconditions(read, event, baseSeq)
    if (rewindHistory === undefined) throw new Error(`surface rewind at seq ${event.seq} has no historical surface resolver`)
    return { kind: 'rewind', seq: event.seq, snapshot: rewindHistory(event.data.throughSeq) }
  }
  const projection = projections.find(item => item.type === event.type)
  if (projection !== undefined) {
    let projectionEvents: readonly SessionEvent[] | undefined
    return { kind: 'project', projection, messages: projection.project(event, {
      nodes: state.nodes,
      get events() { return candidates === undefined ? events : (projectionEvents ??= [...events, ...candidates]) },
      baseSeq,
      messages: state.projectedMessages,
    }) }
  }
  if (MESSAGE_PROJECTION_EVENT_TYPES.has(event.type)) {
    throw new Error(`session event "${event.type}" requires a message projection; load its owning plugin or supply its projection definition`)
  }
  if (surfaceOp === undefined) return
  if (surfaceOp === 'append') {
    return { kind: 'append', seq: event.seq }
  }
  const range = replacementRange(state, surfaceOp)
  assertSourceEventReferences(event, range.shadowedSeqs)
  assertToolResultRewrite(event, range.shadowedSeqs, read)
  assertSystemHeadRewrite(event, state, range.startIdx, range.shadowedSeqs, read)
  return {
    kind: 'replace',
    seq: event.seq,
    start: surfaceOp.startSeq,
    end: surfaceOp.endSeq,
    ...range,
  }
}

/** Apply one event and return replacement metadata only when one occurred. */
function applySurfaceEvent(
  state: SurfaceFoldState,
  event: SessionEvent,
  expectedSeq: SessionSeq,
  events: readonly SessionEvent[],
  baseSeq: SessionLogOffset,
  projections: readonly SessionMessageProjection[],
  rewindHistory?: SurfaceRewindHistory,
): SurfaceFoldReplacement | undefined {
  const plan = planSurfaceEvent(state, event, expectedSeq, events, baseSeq, projections, undefined, rewindHistory)
  return applySurfacePlan(state, plan)
}

/** Commit one previously validated surface transition. */
function applySurfacePlan(
  state: SurfaceFoldState,
  plan: SurfacePlan | undefined,
): SurfaceFoldReplacement | undefined {
  if (plan?.kind === 'append') {
    state.nodes.push(plan.seq)
  } else if (plan?.kind === 'replace') {
    state.nodes.splice(plan.startIdx, plan.endIdx - plan.startIdx + 1, plan.seq)
    state.replaceGeneration += 1
    state.contentGeneration += 1
  } else if (plan?.kind === 'project') {
    for (const [seq, message] of plan.messages) state.projectedMessages.set(seq, message)
    state.projections.add(plan.projection)
    state.contentGeneration += 1
  } else if (plan?.kind === 'rewind') {
    state.nodes = [...plan.snapshot.nodes]
    state.projectedMessages = new Map(plan.snapshot.projectedMessages)
    state.projections = new Set(plan.snapshot.projections)
    state.replaceGeneration += 1
    state.contentGeneration += 1
  }
  if (plan?.kind !== 'replace') return
  return {
    seq: plan.seq,
    start: plan.start,
    end: plan.end,
    shadowedSeqs: plan.shadowedSeqs,
  }
}

/** Replay one contiguous range and resolve rewinds from snapshots captured in that range. */
function foldSurfaceRange(
  events: readonly SessionEvent[],
  throughSeq: SessionSeq | undefined,
  projections: readonly SessionMessageProjection[],
  baseSeq: SessionLogOffset = SessionLogOffset(0),
  candidates?: readonly SessionEvent[],
): { state: SurfaceFoldState; replacements: SurfaceFoldReplacement[] } {
  const state = createFoldState()
  const replacements: SurfaceFoldReplacement[] = []
  if (throughSeq === undefined) return { state, replacements }
  if (throughSeq < baseSeq) {
    throw new Error(`surface fold through seq ${throughSeq} precedes base seq ${baseSeq}`)
  }
  const eventAt = (seq: number): SessionEvent => {
    const event = surfaceEventAt(events, baseSeq, candidates, seq)
    if (event === undefined) throw new Error(`session event seq ${seq} is missing from the surface fold`)
    return event
  }
  const targets = new Set<SessionSeq>()
  for (let seq = baseSeq; seq <= throughSeq; seq++) {
    const event = eventAt(seq)
    if (event.type !== 'session/surface-rewind') continue
    const data: unknown = event.data
    if (!isRecord(data)) continue
    const target = data['throughSeq']
    if (typeof target === 'number' && Number.isSafeInteger(target) && target >= 0 && !Object.is(target, -0)) {
      targets.add(SessionSeq(target))
    }
  }
  const snapshots = new Map<SessionSeq, SurfaceStateSnapshot>()
  const history: SurfaceRewindHistory = (target) => {
    const snapshot = snapshots.get(target)
    if (snapshot === undefined) {
      throw new Error(`surface rewind target seq ${target} has no snapshot in this fold`)
    }
    return snapshot
  }
  for (let seq = baseSeq; seq <= throughSeq; seq++) {
    const event = eventAt(seq)
    const plan = planSurfaceEvent(state, event, SessionSeq(seq), events, baseSeq, projections, candidates, history)
    const replacement = applySurfacePlan(state, plan)
    if (replacement !== undefined) replacements.push(replacement)
    if (targets.has(SessionSeq(seq))) snapshots.set(SessionSeq(seq), snapshotSurfaceState(state))
  }
  return { state, replacements }
}

/**
 * Replay a complete session log through the canonical surface fold.
 * @param events - session events in contiguous seq order.
 * @param projections - pure interpreters for plugin-owned message changes; required definitions must be supplied.
 * @returns detached current sequences and replacement history.
 * @throws when an interpreter is missing or an event violates its projection,
 *   surface metadata, source attribution, replacement rules, or rewind preconditions.
 */
export function foldSurface(events: readonly SessionEvent[], projections: readonly SessionMessageProjection[] = []): SurfaceFoldResult {
  const lastSeq = events.length === 0 ? undefined : SessionSeq(events.length - 1)
  const folded = foldSurfaceRange(events, lastSeq, projections)
  return {
    nodes: [...folded.state.nodes],
    replacements: folded.replacements,
    projectedMessages: new Map(folded.state.projectedMessages),
  }
}

/** Incremental ordered surface view and append-boundary validator. */
export class SurfaceManager implements SessionSurface {
  /** Shared transition state; replacement history is not retained. */
  private _state = createFoldState()
  /** Last processed absolute seq. */
  private _lastProcessedSeq: SessionSeqCursor
  /** Candidate already validated by `validateNext`, pending exact log admission. */
  private _pendingPlan: { event: SessionEvent; expectedSeq: SessionSeq; plan: SurfacePlan | undefined } | undefined

  /**
   * @param log - Contiguous complete log or loaded event window.
   * @param baseSeq - Absolute sequence of the window's first event.
   * @param projections - live borrowed definitions; removing a used definition invalidates further reads.
   */
  constructor(
    private log: readonly SessionEvent[],
    private readonly baseSeq: SessionLogOffset = SessionLogOffset(0),
    private readonly projections: readonly SessionMessageProjection[] = [],
  ) {
    this._lastProcessedSeq = baseSeq === 0 ? -1 : SessionSeq(baseSeq - 1)
  }

  /**
   * Validate the next candidate without mutating the committed surface.
   * @param event - candidate event that has not entered the log yet.
   */
  validateNext(event: SessionEvent): void {
    this._assertProjections()
    if (this._lastProcessedSeq < this.baseSeq + this.log.length - 1) this._processDelta()
    const expectedSeq = SessionSeq(this.baseSeq + this.log.length)
    this._pendingPlan = {
      event,
      expectedSeq,
      plan: planSurfaceEvent(this._state, event, expectedSeq, this.log, this.baseSeq, this.projections, undefined, this.rewindHistory()),
    }
  }

  /**
   * Validate consecutive candidates against an isolated surface fold.
   * @param events - candidates immediately following the committed log.
   * @returns a callback adopting the validated fold after all candidates enter the log.
   */
  prepareBatch(events: readonly SessionEvent[]): () => void {
    this._assertProjections()
    if (this._lastProcessedSeq < this.baseSeq + this.log.length - 1) this._processDelta()
    const lastProcessedSeq = SessionSeq(this.baseSeq + this.log.length + events.length - 1)
    const rewindHistory = this.rewindHistory(events)
    if (events.every(event => event.type !== 'session/surface-rewind'
      && (event.surfaceOp === undefined || event.surfaceOp === 'append')
      && !this.projections.some(projection => projection.type === event.type))) {
      const plans = events.map((event, index) => planSurfaceEvent(
        this._state, event, SessionSeq(this.baseSeq + this.log.length + index),
        this.log, this.baseSeq, this.projections, events, rewindHistory,
      ))
      return () => {
        for (const plan of plans) applySurfacePlan(this._state, plan)
        this._lastProcessedSeq = lastProcessedSeq
        this._pendingPlan = undefined
      }
    }
    const state: SurfaceFoldState = {
      ...this._state,
      nodes: [...this._state.nodes],
      projectedMessages: new Map(this._state.projectedMessages),
      projections: new Set(this._state.projections),
    }
    const plans = events.map((event, index) => {
      const plan = planSurfaceEvent(
        state, event, SessionSeq(this.baseSeq + this.log.length + index), this.log, this.baseSeq, this.projections, events, rewindHistory,
      )
      applySurfacePlan(state, plan)
      return plan
    })
    return () => {
      for (const plan of plans) applySurfacePlan(this._state, plan)
      this._lastProcessedSeq = lastProcessedSeq
      this._pendingPlan = undefined
    }
  }

  /** Monotonic count of folded positional replacements and surface rewinds. */
  get replaceGeneration(): number {
    this._assertProjections()
    if (this._lastProcessedSeq < this.baseSeq + this.log.length - 1) this._processDelta()
    return this._state.replaceGeneration
  }

  /** Monotonic count of committed changes to existing model-visible content, including rewinds. */
  get contentGeneration(): number {
    this._assertProjections()
    if (this._lastProcessedSeq < this.baseSeq + this.log.length - 1) this._processDelta()
    return this._state.contentGeneration
  }

  /**
   * Project one message with every committed message projection applied.
   * @param event - message-producing or log-only event.
   * @returns its immutable projected message, or null when it produces none.
   */
  deriveEventMessage(event: SessionEvent): Message | null {
    this._assertProjections()
    if (this._lastProcessedSeq < this.baseSeq + this.log.length - 1) this._processDelta()
    return deriveEventMessage(event, this._state.projectedMessages)
  }

  /** Surface event sequences in model-visible order. */
  get nodes(): readonly SessionSeq[] {
    this._assertProjections()
    if (this._lastProcessedSeq < this.baseSeq + this.log.length - 1) this._processDelta()
    return this._state.nodes
  }

  /** System nodes in surface order, including nodes whose content array is empty; scans current nodes on each read. */
  get systemNodes(): readonly SystemSurfaceNode[] {
    const systems: SystemSurfaceNode[] = []
    for (const seq of this.nodes) {
      const event = this.log[seq - this.baseSeq]
      if (event?.type === 'system/message') systems.push({ seq, isEmpty: event.data.message.content.length === 0 })
    }
    return systems
  }

  /** Fold events appended since the previous access. */
  private _processDelta(): void {
    const tailSeq = this.baseSeq + this.log.length - 1
    const rewindHistory = this.rewindHistory()
    for (let seq = this._lastProcessedSeq + 1; seq <= tailSeq; seq++) {
      const index = seq - this.baseSeq
      // oxlint-disable-next-line typescript/no-non-null-assertion -- bounded by the loop condition
      const event = this.log[index]!
      const pending = this._pendingPlan
      if (pending?.event === event && pending.expectedSeq === seq) {
        applySurfacePlan(this._state, pending.plan)
      } else {
        applySurfaceEvent(this._state, event, SessionSeq(seq), this.log, this.baseSeq, this.projections, rewindHistory)
      }
      if (pending !== undefined && pending.expectedSeq <= seq) this._pendingPlan = undefined
      this._lastProcessedSeq = SessionSeq(seq)
    }
  }

  /** Resolve one rewind target from the complete committed log and an optional candidate batch. */
  private rewindHistory(candidates?: readonly SessionEvent[]): SurfaceRewindHistory {
    return (throughSeq) => {
      if (this.baseSeq !== 0) {
        throw new Error('surface rewind requires a surface fold over the complete session log')
      }
      const folded = foldSurfaceRange(this.log, throughSeq, this.projections, SessionLogOffset(0), candidates)
      return snapshotSurfaceState(folded.state)
    }
  }

  /** Cached messages cannot outlive the definitions that interpreted their log. */
  private _assertProjections(): void {
    const candidate = this._pendingPlan
    const pending = candidate !== undefined && this.log[candidate.expectedSeq - this.baseSeq] === candidate.event
      ? candidate.plan : undefined
    const required = pending?.kind === 'project'
      ? [...this._state.projections, pending.projection]
      : this._state.projections
    for (const projection of required) {
      if (!this.projections.includes(projection)) {
        throw new Error(`session message projection "${projection.type}" was removed or replaced; restore the session with its owning plugin`)
      }
    }
  }
}
