import { describe, expect, it } from 'vitest'
import {
  adoptSessionEvent,
  KNOWN_SESSION_EVENT_TYPES,
  SessionSeq,
} from '@deepseek-ai/dsh-session'
import type { SessionEvent } from '@deepseek-ai/dsh-session'

function rewindEvent(data: unknown, extras: Record<string, unknown> = {}): SessionEvent {
  return {
    type: 'session/surface-rewind',
    seq: SessionSeq(1),
    time: 1,
    data,
    ...extras,
  } as SessionEvent
}

describe('session/surface-rewind event validation', () => {
  it('is a known required log-only event with a sole throughSeq payload', () => {
    expect(KNOWN_SESSION_EVENT_TYPES.has('session/surface-rewind')).toBe(true)
    const event = rewindEvent({ throughSeq: SessionSeq(0) })
    expect(adoptSessionEvent(event)).toBe(event)
  })

  it.each([
    ['non-object data', null],
    ['missing throughSeq', {}],
    ['negative throughSeq', { throughSeq: -1 }],
    ['fractional throughSeq', { throughSeq: 1.5 }],
    ['negative zero throughSeq', { throughSeq: -0 }],
    ['string throughSeq', { throughSeq: '0' }],
    ['extra payload field', { throughSeq: 0, extra: true }],
  ])('rejects %s', (_name, data) => {
    expect(() => adoptSessionEvent(rewindEvent(data))).toThrow(/throughSeq/)
  })

  it('rejects surface metadata on the log-only event', () => {
    expect(() => adoptSessionEvent(rewindEvent({ throughSeq: SessionSeq(0) }, { surfaceOp: 'append' })))
      .toThrow(/cannot carry surfaceOp/)
    expect(() => adoptSessionEvent(rewindEvent({ throughSeq: SessionSeq(0) }, { sourceEventSeqs: [0] })))
      .toThrow(/cannot carry sourceEventSeqs/)
  })
})
