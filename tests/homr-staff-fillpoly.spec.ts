import { describe, expect, it } from 'vitest'
import { cvFillConvexPoly } from '../src/staff/cvFillConvexPoly'
import { countDiff, decodeU8, loadFixture, type FixArray } from './homr-staff-fixture-util'

interface Case {
  w: number
  h: number
  pts: number[]
  value: number
  init: number
}

describe('cvFillConvexPoly vs cv2.fillConvexPoly (LINE_8, shift 0)', () => {
  const fx = loadFixture<{ cases: Case[]; masks: FixArray }>('fillpoly.json')
  const masks = decodeU8(fx.masks)

  it('has >= 300 cases', () => {
    expect(fx.cases.length).toBeGreaterThanOrEqual(300)
  })

  it('every mask is bit-identical', () => {
    let off = 0
    let bad = 0
    let badPix = 0
    const msgs: string[] = []
    fx.cases.forEach((c, i) => {
      const n = c.w * c.h
      const img = { data: new Uint8Array(n).fill(c.init), width: c.w, height: c.h }
      cvFillConvexPoly(img, c.pts, c.value)
      const d = countDiff(img.data, masks.subarray(off, off + n))
      off += n
      if (d) {
        bad++
        badPix += d
        if (msgs.length < 5) msgs.push(`case ${i} ${c.w}x${c.h} pts=${c.pts} diff=${d}`)
      }
    })
    expect(off).toBe(masks.length)
    expect({ bad, badPix, msgs }).toEqual({ bad: 0, badPix: 0, msgs: [] })
  })
})
