import { describe, expect, it } from 'vitest'
import { decodeArray, loadFixture } from './homr-detect-fixture-util'
import {
  boxPoints,
  boxPointsInt,
  minAreaRect,
  pointPolygonTest,
  rotatedRectangleIntersectionType,
} from '../src/detect/cv/rotated'
import type { RotatedRect } from '../src/detect/cv/types'

const fx = loadFixture('rotated.json')

function sameFloats(got: ArrayLike<number>, want: ArrayLike<number>): number {
  let bad = 0
  for (let i = 0; i < want.length; i++) if (!Object.is(got[i], want[i])) bad++
  return bad
}

describe('cv/rotated vs real cv2 5.0.0', () => {
  it('minAreaRect', () => {
    const pts = decodeArray(fx.mar.pts) as Int32Array
    const want = decodeArray(fx.mar.out) as Float32Array
    const off: number[] = fx.mar.off
    const failures: string[] = []
    for (let c = 0; c < off.length - 1; c++) {
      const r = minAreaRect(pts.subarray(off[c], off[c + 1]))
      const got = [r[0][0], r[0][1], r[1][0], r[1][1], r[2]]
      const w = Array.from(want.subarray(5 * c, 5 * c + 5))
      if (sameFloats(got, w)) failures.push(`case ${c} n=${(off[c + 1] - off[c]) / 2}: got ${got} want ${w}`)
    }
    expect(failures).toEqual([])
    expect(off.length - 1).toBeGreaterThan(100)
  })

  it('boxPoints / boxPointsInt', () => {
    const inp = decodeArray(fx.bp.in) as Float64Array
    const want = decodeArray(fx.bp.out) as Float32Array
    const wantI = decodeArray(fx.bp.outInt) as Int32Array
    const n = inp.length / 5
    const failures: string[] = []
    for (let i = 0; i < n; i++) {
      const r: RotatedRect = [[inp[5 * i], inp[5 * i + 1]], [inp[5 * i + 2], inp[5 * i + 3]], inp[5 * i + 4]]
      const got = boxPoints(r)
      if (sameFloats(got, want.subarray(8 * i, 8 * i + 8))) failures.push(`bp ${i}: ${got} vs ${want.subarray(8 * i, 8 * i + 8)}`)
      const gi = boxPointsInt(r)
      if (sameFloats(gi, wantI.subarray(8 * i, 8 * i + 8))) failures.push(`bpi ${i}`)
    }
    expect(failures).toEqual([])
  })

  it('pointPolygonTest', () => {
    const poly = decodeArray(fx.ppt.poly) as Int32Array
    const off: number[] = fx.ppt.off
    const qp = decodeArray(fx.ppt.qpoly) as Int32Array
    const q = decodeArray(fx.ppt.q) as Float64Array
    const res = decodeArray(fx.ppt.res) as Int32Array
    const failures: string[] = []
    for (let i = 0; i < res.length; i++) {
      const p = poly.subarray(off[qp[i]], off[qp[i] + 1])
      const got = pointPolygonTest(p, q[2 * i], q[2 * i + 1])
      if (got !== res[i]) failures.push(`q ${i} poly ${qp[i]} (${q[2 * i]},${q[2 * i + 1]}): got ${got} want ${res[i]}`)
    }
    expect(failures).toEqual([])
    expect(res.length).toBeGreaterThan(1000)
  })

  it('rotatedRectangleIntersectionType', () => {
    const inp = decodeArray(fx.rri.in) as Float64Array
    const flags = decodeArray(fx.rri.flag) as Int32Array
    const failures: string[] = []
    for (let i = 0; i < flags.length; i++) {
      const o = 10 * i
      const a: RotatedRect = [[inp[o], inp[o + 1]], [inp[o + 2], inp[o + 3]], inp[o + 4]]
      const b: RotatedRect = [[inp[o + 5], inp[o + 6]], [inp[o + 7], inp[o + 8]], inp[o + 9]]
      const got = rotatedRectangleIntersectionType(a, b)
      if (got !== flags[i]) failures.push(`pair ${i}: got ${got} want ${flags[i]}`)
    }
    expect(failures).toEqual([])
    expect(new Set(flags).size).toBe(3)
  })
})
