import { describe, expect, it } from 'vitest'
import { createHash } from 'node:crypto'
import { cvGetAffineTransform, cvWarpAffineLinear, fma32 } from '../src/staff/cvWarpAffine'
import type { GrayImage } from '../src/pre/types'
import { countDiff, decodeF32, decodeF64, decodeU8, loadFixture, type FixArray } from './homr-staff-fixture-util'

interface WarpCase {
  src: ['noise' | 'scan', number, number, number] // kind, seed, w, h
  dw: number
  dh: number
  bv: number
  out?: FixArray
  sha?: string
}
interface Fix {
  affine: { n: number; src: FixArray; dst: FixArray; out: FixArray }
  warpM: FixArray // (n,6) float64 forward matrices, one per warp case
  warp: WarpCase[]
}

/** xorshift32, identical to fixturegen/gen_warpaffine.py */
export function makeSource(kind: 'noise' | 'scan', seed: number, w: number, h: number): GrayImage {
  let x = (seed >>> 0) || 1
  const next = (): number => {
    x ^= x << 13
    x >>>= 0
    x ^= x >>> 17
    x ^= x << 5
    x >>>= 0
    return x
  }
  const data = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < w; xx++) {
      const n = next()
      if (kind === 'noise') {
        data[y * w + xx] = n >>> 24
      } else {
        let v = 255
        if (y % 9 < 2) v = 30 + (n & 31)
        if (xx % 17 === 3) v = 40
        if (((n >>> 8) % 50) === 0) v = (n >>> 16) & 255
        data[y * w + xx] = v
      }
    }
  }
  return { data, width: w, height: h }
}

const fix = loadFixture<Fix>('warpaffine.json')

describe('cvGetAffineTransform', () => {
  it('is bit-exact with cv2.getAffineTransform on all cases', () => {
    const S = decodeF32(fix.affine.src)
    const D = decodeF32(fix.affine.dst)
    const O = decodeF64(fix.affine.out)
    expect(fix.affine.n).toBeGreaterThanOrEqual(300)
    let bad = 0
    for (let i = 0; i < fix.affine.n; i++) {
      const got = cvGetAffineTransform(S.subarray(i * 6, i * 6 + 6), D.subarray(i * 6, i * 6 + 6))
      const want = O.subarray(i * 6, i * 6 + 6)
      // compare bit patterns (the 12 singular cases must be all-zero like cv2)
      const gb = new Uint8Array(got.buffer, got.byteOffset, 48)
      const wb = new Uint8Array(want.buffer, want.byteOffset, 48)
      if (countDiff(gb, wb) !== 0) bad++
    }
    expect(bad).toBe(0)
  })
})

describe('fma32', () => {
  it('rounds once (no double rounding)', () => {
    // 4097*4097 = 16785409 is exactly a float32 midpoint (spacing 2 at 2^24)
    const a = Math.fround(4097)
    const tiny = Math.fround(1e-20)
    expect(fma32(a, a, tiny)).toBe(16785410) // true value slightly above the tie
    expect(fma32(a, a, -tiny)).toBe(16785408) // slightly below the tie
    expect(fma32(2, 3, 4)).toBe(10)
  })
})

describe('cvWarpAffineLinear', () => {
  it('is bit-exact with cv2.warpAffine on all cases', () => {
    expect(fix.warp.length).toBeGreaterThanOrEqual(200)
    const bad: number[] = []
    let badPx = 0
    const Ms = decodeF64(fix.warpM)
    fix.warp.forEach((c, i) => {
      const src = makeSource(c.src[0], c.src[1], c.src[2], c.src[3])
      const got = cvWarpAffineLinear(src, Ms.subarray(i * 6, i * 6 + 6), c.dw, c.dh, c.bv)
      if (c.out) {
        const d = countDiff(got.data, decodeU8(c.out))
        if (d) {
          bad.push(i)
          badPx += d
        }
      } else {
        const sha = createHash('sha256').update(got.data).digest('hex')
        if (sha !== c.sha) bad.push(i)
      }
    })
    expect({ bad, badPx }).toEqual({ bad: [], badPx: 0 })
  })

  it('timing: 300 homr-like warps of ~80x60', () => {
    const src = makeSource('scan', 7, 80, 60)
    const M = [1, 0, 0.25, 0.01, 1, -2.5]
    const t0 = performance.now()
    for (let i = 0; i < 300; i++) cvWarpAffineLinear(src, M, 80, 60, 1)
    const ms = performance.now() - t0
    console.log(`warpAffine 300x(80x60): ${ms.toFixed(1)} ms`)
    expect(ms).toBeLessThan(20000)
  })
})
