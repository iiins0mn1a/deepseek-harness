import { describe, expect, it } from 'vitest'
import { brandString, type Branded } from '@deepseek-ai/dsh-brand'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import {
  deriveEventMessage,
  SessionSeq,
  type SessionEvent,
  type SessionId,
  type SessionMessageProjection,
} from '@deepseek-ai/dsh-session'
import { foldSurface } from '../src/index.ts'
import { SurfaceManager } from '../src/surface.ts'
import { memoryContext } from './context.ts'
import { fixtureSession } from './fixtures.ts'

declare module '@deepseek-ai/dsh-session/types' {
  interface SessionEventMap {
    'test/surface-rewind-projection': { seq: SessionSeq; text: string }
  }
}

const projection: SessionMessageProjection<'test/surface-rewind-projection'> = {
  type: 'test/surface-rewind-projection',
  project(event, context) {
    const source = context.events[event.data.seq - context.baseSeq]!
    const original = deriveEventMessage(source, context.messages)!
    return new Map([[source.seq, { ...original, content: [{ type: 'text' as const, text: event.data.text }] }]])
  },
}

function event(type: string, seq: number, data: unknown): SessionEvent {
  return { type, seq: SessionSeq(seq), time: seq, data } as SessionEvent
}

function user(seq: number, text: string): SessionEvent<'user/message'> {
  return {
    type: 'user/message',
    seq: SessionSeq(seq),
    time: seq,
    surfaceOp: 'append',
    data: createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }),
  }
}

function replacement(seq: number, sources: readonly number[], start: number, end: number): SessionEvent<'user/message'> {
  return {
    type: 'user/message',
    seq: SessionSeq(seq),
    time: seq,
    surfaceOp: { op: 'replace', startSeq: SessionSeq(start), endSeq: SessionSeq(end) },
    sourceEventSeqs: sources.map(SessionSeq),
    data: createUserMessage({ content: [{ type: 'text', text: `replacement ${seq}` }], source: { kind: 'user' } }),
  }
}

function rewind(seq: number, throughSeq: number): SessionEvent<'session/surface-rewind'> {
  return {
    type: 'session/surface-rewind',
    seq: SessionSeq(seq),
    time: seq,
    data: { throughSeq: SessionSeq(throughSeq) },
  }
}

function projectionEvent(seq: number, target: number, text: string): SessionEvent<'test/surface-rewind-projection'> {
  return {
    type: 'test/surface-rewind-projection',
    seq: SessionSeq(seq),
    time: seq,
    data: { seq: SessionSeq(target), text },
  }
}

function turnStart(seq: number, turn: number): SessionEvent<'turn/start'> {
  return { type: 'turn/start', seq: SessionSeq(seq), time: seq, data: { turn } }
}

function turnEnd(seq: number, turn: number): SessionEvent<'turn/end'> {
  return { type: 'turn/end', seq: SessionSeq(seq), time: seq, data: { turn, reason: { kind: 'completed' } } }
}

function compactionStart(seq: number, turn: number | null): SessionEvent {
  return event('compaction/start', seq, { compactionId: `compaction-${seq}`, turn })
}

function compactionEnd(seq: number, compactionStartSeq: number, turn: number | null): SessionEvent {
  return event('compaction/end', seq, { compactionId: `compaction-${compactionStartSeq}`, turn })
}

function compactionSummary(seq: number, compactionStartSeq: number, shadowed: readonly number[]): SessionEvent {
  return event('compaction/summary', seq, {
    compactionId: `compaction-${compactionStartSeq}`,
    summary: [{ type: 'text', text: 'summary' }],
    shadowedRange: { start: shadowed[0], end: shadowed[shadowed.length - 1] },
    shadowedSeqs: shadowed,
    shadowedTokenCount: 0,
    provider: 'mock',
    model: 'mock',
  })
}

describe('session surface rewind folding', () => {
  it('restores an ordinary historical surface and keeps later appends on the restored list', () => {
    const events = [user(0, 'a'), user(1, 'b'), user(2, 'c'), rewind(3, 0), user(4, 'd')]
    const folded = foldSurface(events)
    expect(folded.nodes).toEqual([SessionSeq(0), SessionSeq(4)])
    expect(folded.replacements).toEqual([])
    expect(new SurfaceManager(events).nodes).toEqual(folded.nodes)
  })

  it('rewinds across a closed compaction boundary', () => {
    const events = [
      user(0, 'before compaction'),
      compactionStart(1, null),
      compactionSummary(2, 1, [0]),
      replacement(3, [0, 1, 2], 0, 0),
      compactionEnd(4, 1, null),
      rewind(5, 0),
    ]
    expect(foldSurface(events.slice(0, 5)).nodes).toEqual([SessionSeq(3)])
    const folded = foldSurface(events)
    expect(folded.nodes).toEqual([SessionSeq(0)])
    expect(new SurfaceManager(events).nodes).toEqual([SessionSeq(0)])
  })

  it('continues with a replacement and another compaction after a rewind', () => {
    const events = [
      user(0, 'a'),
      user(1, 'b'),
      rewind(2, 0),
      user(3, 'c'),
      compactionStart(4, null),
      compactionSummary(5, 4, [0, 3]),
      replacement(6, [0, 3, 4, 5], 0, 3),
      compactionEnd(7, 4, null),
      rewind(8, 3),
    ]
    expect(foldSurface(events.slice(0, 8)).nodes).toEqual([SessionSeq(6)])
    const folded = foldSurface(events)
    expect(folded.nodes).toEqual([SessionSeq(0), SessionSeq(3)])
    expect(new SurfaceManager(events).nodes).toEqual(folded.nodes)
  })

  it('supports consecutive rewinds to earlier and later historical nodes', () => {
    const events = [
      user(0, 'a'),
      user(1, 'b'),
      user(2, 'c'),
      rewind(3, 0),
      user(4, 'd'),
      rewind(5, 2),
      rewind(6, 0),
      rewind(7, 4),
    ]
    expect(foldSurface(events.slice(0, 4)).nodes).toEqual([SessionSeq(0)])
    expect(foldSurface(events.slice(0, 6)).nodes).toEqual([SessionSeq(0), SessionSeq(1), SessionSeq(2)])
    expect(foldSurface(events.slice(0, 7)).nodes).toEqual([SessionSeq(0)])
    const folded = foldSurface(events)
    expect(folded.nodes).toEqual([SessionSeq(0), SessionSeq(4)])
    expect(new SurfaceManager(events).nodes).toEqual(folded.nodes)
  })

  it('restores message-projection state as of the target and lets later projections apply again', () => {
    const before = [user(0, 'original'), projectionEvent(1, 0, 'projected'), rewind(2, 0)]
    const folded = foldSurface(before, [projection])
    expect(folded.nodes).toEqual([SessionSeq(0)])
    expect(folded.projectedMessages.size).toBe(0)
    expect(folded.projectedMessages.get(SessionSeq(0))).toBeUndefined()
    const surface = new SurfaceManager(before, undefined, [projection])
    expect(surface.nodes).toEqual([SessionSeq(0)])
    expect(surface.deriveEventMessage(before[0]!)?.content).toEqual([{ type: 'text', text: 'original' }])
    const after = foldSurface([...before, projectionEvent(3, 0, 'after')], [projection])
    expect(after.projectedMessages.get(SessionSeq(0))?.content).toEqual([{ type: 'text', text: 'after' }])
  })

  it('rejects a target that is not an earlier event', () => {
    for (const target of [1, 5]) {
      const events = [user(0, 'a'), rewind(1, target)]
      expect(() => foldSurface(events)).toThrow(/must reference an earlier event/)
      expect(() => new SurfaceManager(events).nodes).toThrow(/must reference an earlier event/)
    }
  })

  it('rejects a rewind while a turn is open', () => {
    const events = [turnStart(0, 1), user(1, 'a'), rewind(2, 0)]
    expect(() => foldSurface(events)).toThrow(/cannot rewind while a turn is open/)
    expect(() => new SurfaceManager(events).nodes).toThrow(/cannot rewind while a turn is open/)
  })

  it('rejects a rewind while a compaction is open', () => {
    const events = [user(0, 'a'), compactionStart(1, null), rewind(2, 0)]
    expect(() => foldSurface(events)).toThrow(/cannot rewind while a compaction is open/)
    expect(() => new SurfaceManager(events).nodes).toThrow(/cannot rewind while a compaction is open/)
  })

  it('rejects targets inside a historical open turn', () => {
    for (const target of [0, 1]) {
      const events = [turnStart(0, 1), user(1, 'a'), turnEnd(2, 1), user(3, 'b'), rewind(4, target)]
      expect(() => foldSurface(events)).toThrow(new RegExp(`throughSeq ${target} is inside an open turn`))
      expect(() => new SurfaceManager(events).nodes).toThrow(new RegExp(`throughSeq ${target} is inside an open turn`))
    }
  })

  it('rejects targets inside a historical open compaction and accepts its closed boundary', () => {
    const base = [
      user(0, 'a'),
      compactionStart(1, null),
      compactionSummary(2, 1, [0]),
      replacement(3, [0, 1, 2], 0, 0),
      compactionEnd(4, 1, null),
    ]
    for (const target of [1, 2, 3]) {
      const events = [...base, rewind(5, target)]
      expect(() => foldSurface(events)).toThrow(new RegExp(`throughSeq ${target} is inside an open compaction`))
      expect(() => new SurfaceManager(events).nodes).toThrow(new RegExp(`throughSeq ${target} is inside an open compaction`))
    }
    const closed = foldSurface([...base, rewind(5, 4)])
    expect(closed.nodes).toEqual([SessionSeq(3)])
  })
})

describe('Session.rewindSurface', () => {
  it('appends the event, restores the surface, and rejects an open turn or non-earlier target', async () => {
    const ctx = await memoryContext()
    const session = await fixtureSession(ctx, brandString<SessionId>('surface-rewind-session'))
    const first = session.append('user/message', createUserMessage({
      content: [{ type: 'text', text: 'first' }],
      source: { kind: 'user' },
    }), { surfaceOp: 'append' })
    session.append('user/message', createUserMessage({
      content: [{ type: 'text', text: 'second' }],
      source: { kind: 'user' },
    }), { surfaceOp: 'append' })

    const rewound = session.rewindSurface(first.seq)
    expect(rewound.type).toBe('session/surface-rewind')
    expect(rewound.data).toEqual({ throughSeq: first.seq })
    expect(session.surface.nodes).toEqual([first.seq])
    expect(session.deriveMessages().map(message => message.id)).toEqual([first.data.id])
    expect(() => session.rewindSurface(SessionSeq(session.seq))).toThrow(/must reference an earlier event/)

    session.append('turn/start', { turn: 1 })
    const seq = session.seq
    expect(() => session.rewindSurface(first.seq)).toThrow(/cannot rewind while a turn is open/)
    expect(session.seq).toBe(seq)
  })

  it('rejects a rewind while a live compaction is open', async () => {
    const ctx = await memoryContext()
    const session = await fixtureSession(ctx, brandString<SessionId>('surface-rewind-compaction'))
    session.append('user/message', createUserMessage({
      content: [{ type: 'text', text: 'first' }],
      source: { kind: 'user' },
    }), { surfaceOp: 'append' })
    session.append('compaction/start', {
      compactionId: brandString<Branded<'CompactionId'>>('open-rewind'),
      turn: null,
    })
    const seq = session.seq
    expect(() => session.rewindSurface(SessionSeq(0))).toThrow(/cannot rewind while a compaction is open/)
    expect(session.seq).toBe(seq)
  })

  it('accepts a rewind in an append batch that targets an earlier batch event', async () => {
    const ctx = await memoryContext()
    const session = await fixtureSession(ctx, brandString<SessionId>('surface-rewind-batch'))
    const message = createUserMessage({
      content: [{ type: 'text', text: 'batch input' }],
      source: { kind: 'user' },
    })
    const events = session.append([
      ['user/message', message, { surfaceOp: 'append' }],
      ['session/surface-rewind', { throughSeq: SessionSeq(0) }],
    ])
    expect(events.map(item => item.type)).toEqual(['user/message', 'session/surface-rewind'])
    expect(session.surface.nodes).toEqual([SessionSeq(0)])
  })
})
