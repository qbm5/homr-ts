import { describe, expect, it } from 'vitest'
import { decodeArray, loadFixture } from './homr-detect-fixture-util'
import {
  CvRng,
  eigenNonSymmetric,
  ellipse2Poly,
  fitEllipse,
  jacobiSVD,
  mulTransposedAtA,
} from '../src/detect/cv/ellipse'

/**
 * Fixture: sidecar-style generator scratchpad/homr-port/detect/fixturegen/ellipse.py. cv2.setRNGSeed(0)
 * (= OpenCV's default state 0xffffffff), then every fitEllipse in list order, so one CvRng is replayed
 * over the whole sequence.
 *
 * All 246 cases are bit exact: Jacobi SVD for < 25 points, the LAPACK dgesdd port (cv/lapack.ts) for
 * >= 25 points, and a correctly rounded atan2 (the MSVC CRT's atan2 differs from V8's by 1 ulp in ~18% of calls).
 */
const ONE_ULP_CASES = new Set<number>()

function ulp32(v: number): number {
  return Math.abs(v) > 0 ? 2 ** (Math.floor(Math.log2(Math.abs(v))) - 23) : 2 ** -149
}

describe('CvRng (cv::RNG)', () => {
  it('default state reproduces the cv2 stream (setRNGSeed(0) == process start)', () => {
    const r = new CvRng()
    // values read back from cv2 (randu int32 after setRNGSeed(0), first draw 130063606)
    const got = [r.next(), r.next(), r.next(), r.next(), r.next()]
    expect(got).toEqual([130063606, 3003295397, 3870020839, 1350273629, 4024955497])
  })
  it('seed 0 maps to 0xffffffff, negative seeds sign-extend like cv2.setRNGSeed(int)', () => {
    expect(new CvRng(0n).state).toBe(0xffffffffn)
    expect(CvRng.fromSeed(0).state).toBe(0xffffffffn)
    expect(CvRng.fromSeed(-1).state).toBe(0xffffffffffffffffn)
    expect(CvRng.fromSeed(-1).next()).toBe(130063605)
  })
  it('float conversion and uniform match the float arithmetic of operations.hpp', () => {
    const r = new CvRng()
    expect(r.nextFloat()).toBe(Math.fround(Math.fround(130063606) * 2 ** -32))
    const u = new CvRng().uniform(-2, 2)
    expect(u).toBe(Math.fround(Math.fround(Math.fround(130063606) * 2 ** -32) * 4 - 2))
  })
})

describe('OpenCV linear algebra ports', () => {
  it('mulTransposed on 6 columns is bit identical to a hand-computed sum', () => {
    const A = Float64Array.from([1, 2, 3, 4, 5, 6, 0.5, -1, 2, 0.25, 3, -4])
    const D = mulTransposedAtA(A, 2, 6)
    expect(D[0 * 6 + 1]).toBe(1 * 2 + 0.5 * -1)
    expect(D[1 * 6 + 0]).toBe(D[0 * 6 + 1])
  })
  it('eigenNonSymmetric of a symmetric matrix sorts descending', () => {
    const r = eigenNonSymmetric(Float64Array.from([2, 0, 0, 0, 5, 0, 0, 0, 3]), 3)
    expect(Array.from(r.values)).toEqual([5, 3, 2])
  })
  it('jacobiSVD reconstructs a small matrix', () => {
    const m = 6
    const A = [1, 2, 3, 4, 5, 6, 2, 1, 0, 1, 0, 1, 3, 3, 1, 2, 2, 5]
    const At = new Float64Array(3 * m)
    for (let i = 0; i < m; i++) for (let j = 0; j < 3; j++) At[j * m + i] = A[i * 3 + j]
    const w = new Float64Array(3)
    const vt = new Float64Array(9)
    jacobiSVD(At, w, vt, m, 3)
    expect(w[0]).toBeGreaterThanOrEqual(w[1])
    expect(w[1]).toBeGreaterThanOrEqual(w[2])
    for (let i = 0; i < m; i++)
      for (let j = 0; j < 3; j++) {
        let s = 0
        for (let k = 0; k < 3; k++) s += At[k * m + i] * w[k] * vt[k * 3 + j]
        expect(s).toBeCloseTo(A[i * 3 + j], 10)
      }
  })
})

describe('fitEllipse vs cv2.fitEllipse (sequence replay)', () => {
  const f = loadFixture('ellipse.json')
  const pts = decodeArray(f.points) as Int32Array
  const res = decodeArray(f.res) as Float32Array
  const lens: number[] = f.lens

  it('is exact on every case (RNG replayed in call order) ', () => {
    const rng = new CvRng()
    let off = 0
    let exact = 0
    const deviations: string[] = []
    lens.forEach((n, i) => {
      const p = Int32Array.from(pts.subarray(off * 2, (off + n) * 2))
      off += n
      const r = fitEllipse(p, rng)
      const got = [r[0][0], r[0][1], r[1][0], r[1][1], r[2]]
      let ok = true
      for (let k = 0; k < 5; k++) {
        const e = res[i * 5 + k]
        if (Object.is(got[k], e)) continue
        ok = false
        const ulps = Math.abs(got[k] - e) / ulp32(e)
        if (!ONE_ULP_CASES.has(i) || ulps > 1.0001) deviations.push(`${i} ${f.kinds[i]} n=${n} field ${k}: ${got[k]} vs ${e} (${ulps} ulp)`)
      }
      if (ok) exact++
    })
    expect(deviations).toEqual([])
    expect(exact).toBe(lens.length - ONE_ULP_CASES.size)
  })

  it('direct (5 point) cases and all real contours below 25 points are exact', () => {
    const rng = new CvRng()
    let off = 0
    lens.forEach((n, i) => {
      const p = Int32Array.from(pts.subarray(off * 2, (off + n) * 2))
      off += n
      const r = fitEllipse(p, rng)
      const got = [r[0][0], r[0][1], r[1][0], r[1][1], r[2]]
      if (ONE_ULP_CASES.has(i)) return
      for (let k = 0; k < 5; k++) expect(Object.is(got[k], res[i * 5 + k]), `${i} ${f.kinds[i]}`).toBe(true)
    })
  })
})

describe('ellipse2Poly vs cv2.ellipse2Poly', () => {
  const f = loadFixture('ellipse.json')
  const all = decodeArray(f.polyPts) as Int32Array
  it('matches all recorded polygons exactly', () => {
    let off = 0
    f.polyArgs.forEach((a: number[], i: number) => {
      const len: number = f.polyLens[i]
      const expected = Array.from(all.subarray(off, off + len))
      off += len
      const got = ellipse2Poly(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
      expect(Array.from(got), `case ${i} ${JSON.stringify(a)}`).toEqual(expected)
    })
  })
})
