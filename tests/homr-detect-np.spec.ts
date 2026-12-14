/**
 * numpy 2.5.2 / CPython emulation (np.ts) against real numpy output.
 * Big inputs are regenerated from the documented xorshift32 stream (see fixturegen/np_morph.py); exact equality
 * (Object.is for floats; argsort via crc32 of the int64 result).
 */
import { describe, expect, it } from 'vitest'
import { loadFixture } from './homr-detect-fixture-util'
import { npArgsortFloat64, npMean, npMedian, npStd, npSum, pyFloorDiv, pyRound } from '../src/detect/np'

const SCALES = [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3]

function xs32(seed: number, n: number): number[] {
  let s = seed >>> 0
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    s = (s ^ (s << 13)) >>> 0
    s = (s ^ (s >>> 17)) >>> 0
    s = (s ^ (s << 5)) >>> 0
    out.push(s)
  }
  return out
}

const genFloats = (n: number, seed: number): number[] =>
  xs32(seed, n).map((h) => (h / 4294967296.0 - 0.37) * SCALES[(h >>> 8) % 7])

const CRC_TABLE = (() => {
  const t = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    t[n] = c >>> 0
  }
  return t
})()

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

function crcInt64(a: number[]): number {
  const v = new Int32Array(a.length * 2)
  for (let i = 0; i < a.length; i++) v[2 * i] = a[i]
  return crc32(new Uint8Array(v.buffer))
}

const same = (a: number, b: number): boolean => Object.is(a, b)

describe('numpy emulation: sum / mean / std / median', () => {
  const fx = loadFixture('np.json')

  it('float lists of many lengths (pairwise summation)', () => {
    const bad: string[] = []
    for (const [n, seed, sum, mean, std, median] of fx.floatStats) {
      const a = genFloats(n, seed)
      if (!same(npSum(a), sum)) bad.push(`sum n=${n}`)
      if (!same(npMean(a), mean)) bad.push(`mean n=${n}`)
      if (!same(npStd(a), std)) bad.push(`std n=${n}`)
      if (!same(npMedian(a), median)) bad.push(`median n=${n}`)
    }
    expect(bad).toEqual([])
  })

  it('uint16 histograms (integer inputs)', () => {
    const bad: string[] = []
    for (const [n, seed, mod, mean, std, median] of fx.uint16Stats) {
      const a = xs32(seed, n).map((h) => h % mod)
      if (!same(npMean(a), mean)) bad.push(`mean n=${n}`)
      if (!same(npStd(a), std)) bad.push(`std n=${n}`)
      if (!same(npMedian(a), median)) bad.push(`median n=${n}`)
    }
    expect(bad).toEqual([])
  })

  it('edge cases (empty, -0.0, NaN, inf, overflow)', () => {
    for (const e of fx.edge) {
      const a: number[] = e.a
      expect(same(npSum(a), e.sum), `sum ${JSON.stringify(a)} ${npSum(a)} vs ${e.sum}`).toBe(true)
      expect(same(npMean(a), e.mean), `mean ${JSON.stringify(a)}`).toBe(true)
      expect(same(npStd(a), e.std), `std ${JSON.stringify(a)}`).toBe(true)
      expect(same(npMedian(a), e.median), `median ${JSON.stringify(a)}`).toBe(true)
    }
  })
})

describe('numpy emulation: np.argsort (float64, default kind, AVX2 x86-simd-sort)', () => {
  const fx = loadFixture('np.json')

  it('tie-heavy arrays, sizes 1..300 and large (incl. the std::sort fallback path)', () => {
    const bad: string[] = []
    for (const [n, seed, nv, crc] of fx.argsort) {
      const a = xs32(seed, n).map((h) => h % nv)
      if (crcInt64(npArgsortFloat64(a)) !== crc) bad.push(`n=${n} nv=${nv}`)
    }
    expect(bad).toEqual([])
  })

  it('half-step quantised heights (peak-height like)', () => {
    const bad: string[] = []
    for (const [n, seed, crc] of fx.argsortHalf) {
      const a = xs32(seed, n).map((h) => (h % 97) / 2.0)
      if (crcInt64(npArgsortFloat64(a)) !== crc) bad.push(`n=${n}`)
    }
    expect(bad).toEqual([])
  })

  it('small hand cases', () => {
    expect(npArgsortFloat64([])).toEqual([])
    expect(npArgsortFloat64([5])).toEqual([0])
    expect(npArgsortFloat64([3, 1, 2])).toEqual([1, 2, 0])
  })
})

describe('CPython float helpers', () => {
  const fx = loadFixture('np.json')
  it('pyFloorDiv == a // b (incl. signed zero)', () => {
    for (const [a, b, q] of fx.floorDiv) {
      expect(same(pyFloorDiv(a, b), q), `${a} // ${b}: ${pyFloorDiv(a, b)} vs ${q}`).toBe(true)
    }
    expect(() => pyFloorDiv(1, 0)).toThrow()
  })
  it('pyRound == round() (half to even, correctly rounded, int result)', () => {
    for (const [x, r] of fx.round) {
      expect(same(pyRound(x), r + 0), `round(${x}): ${pyRound(x)} vs ${r}`).toBe(true)
    }
  })
})
