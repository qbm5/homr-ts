import { describe, it, expect } from 'vitest'
import { argmaxLast, decodeGreedy, DECODER, FETCH_SUBSET, HEAD_OUTPUTS } from '../src/transformer/decoder'
import { convertToArray } from '../src/transformer/encoder'
import { createStaff2Score } from '../src/transformer/staff2score'

class FakeTensor {
  disposed = false
  constructor(public type: string, public data: any, public dims: number[]) {}
  dispose() {
    this.disposed = true
  }
}
const fakeOrt: any = { Tensor: FakeTensor }

/** script[step] = [rhythm, pitch, lift, articulation, position] winning class (vocab 6). */
function fakeDecoder(script: number[][]) {
  const calls: { feeds: Record<string, FakeTensor>; fetches?: string[] }[] = []
  const session: any = {
    async run(feeds: Record<string, FakeTensor>, fetches?: string[]) {
      const step = calls.length
      calls.push({ feeds: { ...feeds }, fetches })
      const out: Record<string, FakeTensor> = {}
      HEAD_OUTPUTS.forEach((name, h) => {
        const d = new Float32Array(32)
        d[script[step][h]] = 1
        out[name] = new FakeTensor('float32', d, [1, 1, 32])
      })
      for (let i = 0; i < 32; i++) {
        out[`cache_out${i}`] = new FakeTensor('float32', new Float32Array(8 * (step + 1) * 64), [1, 8, step + 1, 64])
      }
      if (!fetches) out.attention = new FakeTensor('float32', new Float32Array(1), [1, 1])
      return out
    },
  }
  return { session, calls }
}

describe('argmaxLast', () => {
  it('first maximum wins on ties', () => {
    expect(argmaxLast(new Float32Array([1, 3, 3, 2]), 4)).toBe(1)
  })
  it('first NaN wins', () => {
    expect(argmaxLast(new Float32Array([1, NaN, 5, NaN]), 4)).toBe(1)
    expect(argmaxLast(new Float32Array([NaN, 5]), 2)).toBe(0)
  })
  it('handles -Infinity', () => {
    expect(argmaxLast(new Float32Array([-Infinity, -Infinity, -Infinity]), 3)).toBe(0)
    expect(argmaxLast(new Float32Array([-Infinity, -1, -Infinity]), 3)).toBe(1)
  })
  it('uses the last `size` entries', () => {
    expect(argmaxLast(new Float32Array([9, 9, 0, 1, 0]), 3)).toBe(1)
  })
})

describe('convertToArray', () => {
  it('matches float64 math rounded to float32', () => {
    const out = convertToArray({ data: new Uint8Array([0, 255, 128, 202]), width: 2, height: 2 })
    const exp = [0, 255, 128, 202].map((v) => Math.fround((v / 255 - 0.7931) / 0.1738))
    expect(Array.from(out)).toEqual(exp)
    expect(out[0]).toBeCloseTo(-4.5632911, 5) // -0.7931/0.1738
    expect(out[1]).toBeCloseTo(1.19045, 4) // (1-0.7931)/0.1738
  })
})

describe('decodeGreedy with a fake session', () => {
  const ctx = () => new FakeTensor('float32', Float32Array.from({ length: 3 * 4 }, (_, i) => i), [1, 3, 4])

  it('stops at EOS, feeds tokens/caches back, switches context', async () => {
    const { session, calls } = fakeDecoder([
      [22, 1, 1, 1, 1],
      [5, 4, 3, 2, 1],
      [DECODER.eos, 0, 0, 0, 0],
    ])
    const context = ctx()
    const res = await decodeGreedy(fakeOrt, session, context as any)
    expect(res.eos).toBe(true)
    expect(res.steps).toBe(3)
    expect(res.tokens).toEqual([
      [22, 1, 1, 1, 1],
      [5, 4, 3, 2, 1],
    ])
    // step 0: BOS, full context, empty caches
    const f0 = calls[0].feeds
    expect(f0.rhythms.type).toBe('int64')
    expect(Array.from(f0.rhythms.data as BigInt64Array)).toEqual([1n])
    expect(f0.rhythms.dims).toEqual([1, 1])
    expect(Array.from(f0.pitchs.data as BigInt64Array)).toEqual([0n])
    expect(f0.context).toBe(context)
    expect(f0.cache_len.dims).toEqual([1])
    expect(Array.from(f0.cache_len.data as BigInt64Array)).toEqual([0n])
    expect(f0.cache_in0.dims).toEqual([1, 8, 0, 64])
    expect(f0.cache_in31.dims).toEqual([1, 8, 0, 64])
    // step 1: previous tokens, reduced context, cache from step 0
    const f1 = calls[1].feeds
    expect(Array.from(f1.rhythms.data as BigInt64Array)).toEqual([22n])
    expect(Array.from(f1.pitchs.data as BigInt64Array)).toEqual([1n])
    expect(f1.context.dims).toEqual([1, 1, 4])
    expect(Array.from(f1.context.data as Float32Array)).toEqual([0, 1, 2, 3])
    expect(Array.from(f1.cache_len.data as BigInt64Array)).toEqual([1n])
    expect(f1.cache_in5.dims).toEqual([1, 8, 1, 64])
    expect(calls[2].feeds.cache_in5.dims).toEqual([1, 8, 2, 64])
    expect(Array.from(calls[2].feeds.articulations.data as BigInt64Array)).toEqual([2n])
    expect(Object.keys(f1).length).toBe(6 + 32)
    // fetch list: 5 heads + 32 cache outs, no attention
    expect(calls[0].fetches).toEqual([...FETCH_SUBSET])
    expect(FETCH_SUBSET.length).toBe(37)
    expect(FETCH_SUBSET).not.toContain('attention')
    // old caches disposed
    expect(calls[0].feeds.cache_in0.disposed).toBe(true)
  })

  it('fetchSubset=false passes no fetch list', async () => {
    const { session, calls } = fakeDecoder([[2, 0, 0, 0, 0]])
    const res = await decodeGreedy(fakeOrt, session, ctx() as any, { fetchSubset: false })
    expect(calls[0].fetches).toBeUndefined()
    expect(res).toEqual({ tokens: [], eos: true, steps: 1 })
  })

  it('stops at maxSeqLen without EOS', async () => {
    const { session, calls } = fakeDecoder(Array.from({ length: 10 }, () => [7 % 6, 0, 0, 0, 0]))
    const res = await decodeGreedy(fakeOrt, session, ctx() as any, { maxSeqLen: 4 })
    expect(res.eos).toBe(false)
    expect(res.steps).toBe(4)
    expect(res.tokens.length).toBe(4)
    expect(calls.length).toBe(4)
  })

  it('predict reports progress and timings', async () => {
    const { session } = fakeDecoder([[3, 0, 0, 0, 0], [2, 0, 0, 0, 0]])
    const encoder: any = {
      async run(feeds: any, fetches: string[]) {
        expect(fetches).toEqual(['output'])
        expect(feeds.input.dims).toEqual([1, 1, 2, 2])
        return { output: ctx() }
      },
    }
    const s2s = createStaff2Score(fakeOrt, { encoder, decoder: session })
    const prog: number[] = []
    const r = await s2s.predict({ data: new Uint8Array(4), width: 2, height: 2 }, (p) => prog.push(p.step))
    expect(r.tokens).toEqual([[3, 0, 0, 0, 0]])
    expect(r.eos).toBe(true)
    expect(r.steps).toBe(2)
    expect(prog).toEqual([1, 2])
    expect(r.encoderMs).toBeGreaterThanOrEqual(0)
  })
})
