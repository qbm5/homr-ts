import { describe, it, expect } from 'vitest'
import { decodeAuto, decodeLoop, DECODER, isLoopDecoder } from '../src/transformer/decoder'
import { createStaff2Score } from '../src/transformer/staff2score'

class FakeTensor {
  disposed = false
  constructor(public type: string, public data: any, public dims: number[]) {}
  dispose() {
    this.disposed = true
  }
}
const fakeOrt: any = { Tensor: FakeTensor }

const LOOP_INPUTS = [
  'in_rhythms', 'in_pitchs', 'in_lifts', 'in_articulations', 'in_context', 'start_step', 'max_steps',
  ...Array.from({ length: 32 }, (_, i) => `in_cache${i}`),
]

/**
 * Fake decoder_loop.onnx: script[step] = [rhythm, pitch, lift, articulation, position].
 * Emits rows from start_step for max_steps iterations, stopping after an EOS row.
 */
function fakeLoopDecoder(script: number[][]) {
  const calls: { feeds: Record<string, FakeTensor>; fetches?: string[]; rows: number }[] = []
  const session: any = {
    inputNames: LOOP_INPUTS,
    async run(feeds: Record<string, FakeTensor>, fetches?: string[]) {
      const start = Number(feeds.start_step.data[0])
      const m = Number(feeds.max_steps.data[0])
      const rows: number[] = []
      let n = 0
      for (let i = 0; i < m; i++) {
        const tok = script[start + i]
        rows.push(...tok)
        n++
        if (tok[0] === DECODER.eos) break
      }
      calls.push({ feeds: { ...feeds }, fetches, rows: n })
      const out: Record<string, FakeTensor> = {
        tokens: new FakeTensor('int64', BigInt64Array.from(rows.map((v) => BigInt(v))), [n, 5]),
      }
      if (!fetches || fetches.includes('final_cache0')) {
        for (let i = 0; i < 32; i++) {
          out[`final_cache${i}`] = new FakeTensor('float32', new Float32Array(0), [1, 8, start + n, 64])
        }
      }
      return out
    },
  }
  return { session, calls }
}

const ctx = () => new FakeTensor('float32', Float32Array.from({ length: 3 * 4 }, (_, i) => i), [1, 3, 4])

describe('decodeLoop with a fake Loop session', () => {
  it('runs in chunks to EOS, feeding tokens, caches, step offsets and the reduced context', async () => {
    const script = [
      [5, 1, 0, 0, 3], [6, 2, 1, 0, 3], [7, 3, 0, 1, 4], [8, 4, 0, 0, 3],
      [9, 5, 1, 1, 4], [10, 6, 0, 0, 3], [11, 7, 0, 0, 4], [DECODER.eos, 0, 0, 0, 0],
    ]
    const { session, calls } = fakeLoopDecoder(script)
    const steps: number[] = []
    const context = ctx()
    const r = await decodeLoop(fakeOrt, session, context as any, { chunk: 3, onStep: (s) => steps.push(s) })
    expect(r).toEqual({ tokens: script.slice(0, 7), eos: true, steps: 8 })
    expect(calls.map((c) => Number(c.feeds.start_step.data[0]))).toEqual([0, 3, 6])
    expect(calls.map((c) => Number(c.feeds.max_steps.data[0]))).toEqual([3, 3, 3])
    expect(calls.map((c) => c.feeds.max_steps.dims)).toEqual([[], [], []])
    expect(calls.map((c) => c.rows)).toEqual([3, 3, 2])
    expect(steps).toEqual([3, 6, 8])
    // first run: BOS + full context + empty caches
    expect(Number(calls[0].feeds.in_rhythms.data[0])).toBe(DECODER.bos)
    expect(calls[0].feeds.in_context).toBe(context)
    expect(calls[0].feeds.in_cache0.dims).toEqual([1, 8, 0, 64])
    // continuation: last row's tokens, first context frame, previous caches
    expect([0, 1, 2, 3].map((k) => Number(calls[1].feeds[['in_rhythms', 'in_pitchs', 'in_lifts', 'in_articulations'][k]].data[0]))).toEqual(script[2].slice(0, 4))
    expect(calls[1].feeds.in_context.dims).toEqual([1, 1, 4])
    expect(Array.from(calls[1].feeds.in_context.data)).toEqual([0, 1, 2, 3])
    expect(calls[1].feeds.in_cache5.dims).toEqual([1, 8, 3, 64])
    expect(calls[2].feeds.in_cache5.dims).toEqual([1, 8, 6, 64])
    expect(calls[0].fetches).toContain('final_cache31')
  })

  it('stops at maxSeqLen without EOS and skips the cache fetch on the last possible run', async () => {
    const script = Array.from({ length: 10 }, (_, i) => [i + 3, 0, 0, 0, 0])
    const { session, calls } = fakeLoopDecoder(script)
    const r = await decodeLoop(fakeOrt, session, ctx() as any, { chunk: 2, maxSeqLen: 5 })
    expect(r.eos).toBe(false)
    expect(r.steps).toBe(5)
    expect(r.tokens).toEqual(script.slice(0, 5))
    expect(calls.map((c) => Number(c.feeds.max_steps.data[0]))).toEqual([2, 2, 1])
    expect(calls[2].fetches).toEqual(['tokens'])
    expect(calls[1].fetches).toContain('final_cache0')
  })

  it('one run when chunk covers maxSeqLen', async () => {
    const script = [[4, 0, 0, 0, 0], [DECODER.eos, 0, 0, 0, 0]]
    const { session, calls } = fakeLoopDecoder(script)
    const r = await decodeLoop(fakeOrt, session, ctx() as any, { chunk: 608 })
    expect(r).toEqual({ tokens: [[4, 0, 0, 0, 0]], eos: true, steps: 2 })
    expect(calls).toHaveLength(1)
    expect(calls[0].fetches).toEqual(['tokens'])
  })

  it('throws when the model stops early without EOS', async () => {
    const session: any = {
      inputNames: LOOP_INPUTS,
      async run() {
        return { tokens: new FakeTensor('int64', BigInt64Array.from([5n, 0n, 0n, 0n, 0n]), [1, 5]) }
      },
    }
    await expect(decodeLoop(fakeOrt, session, ctx() as any, { chunk: 4 })).rejects.toThrow(/without EOS/)
  })
})

describe('decoder selection', () => {
  it('isLoopDecoder / decodeAuto pick the Loop path by input names', async () => {
    const { session, calls } = fakeLoopDecoder([[DECODER.eos, 0, 0, 0, 0]])
    expect(isLoopDecoder(session)).toBe(true)
    expect(isLoopDecoder({ inputNames: ['rhythms', 'cache_len'] } as any)).toBe(false)
    const r = await decodeAuto(fakeOrt, session, ctx() as any)
    expect(r).toEqual({ tokens: [], eos: true, steps: 1 })
    expect(calls).toHaveLength(1)
  })

  it('createStaff2Score passes loopChunk to the Loop decoder', async () => {
    const script = [[4, 0, 0, 0, 0], [5, 0, 0, 0, 0], [6, 0, 0, 0, 0], [DECODER.eos, 0, 0, 0, 0]]
    const { session, calls } = fakeLoopDecoder(script)
    const encoder: any = { async run() { return { output: ctx() } } }
    const s2s = createStaff2Score(fakeOrt, { encoder, decoder: session }, { loopChunk: 2 })
    const r = await s2s.predict({ data: new Uint8Array(4), width: 2, height: 2 })
    expect(r.tokens).toEqual(script.slice(0, 3))
    expect(r.steps).toBe(4)
    expect(calls).toHaveLength(2)
  })
})
