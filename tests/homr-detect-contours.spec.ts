import { describe, expect, it } from 'vitest'
import { decodeArray, loadFixture } from './homr-detect-fixture-util'
import { findContoursTree } from '../src/detect/cv/contours'

interface Case {
  name: string
  mask: { shape: number[]; dtype: 'uint8'; zb64: string }
  lens: number[]
  pts: { shape: number[]; dtype: 'int32'; zb64: string }
}

const { cases } = loadFixture<{ cases: Case[] }>('contours.json')

describe('findContoursTree (cv2.findContours RETR_TREE + CHAIN_APPROX_SIMPLE)', () => {
  for (const c of cases) {
    it(c.name, () => {
      const [height, width] = c.mask.shape
      const got = findContoursTree({ data: decodeArray(c.mask) as Uint8Array, width, height })
      const flat = decodeArray(c.pts)
      let o = 0
      const expected = c.lens.map((n) => {
        const a = Array.from(flat.subarray(o, o + n * 2))
        o += n * 2
        return a
      })
      expect(got.map((g) => Array.from(g))).toEqual(expected)
    })
  }

  it('is independent of the foreground value', () => {
    const w = 20
    const h = 12
    const a = new Uint8Array(w * h)
    for (let y = 2; y < 9; y++) for (let x = 3; x < 15; x++) a[y * w + x] = 1
    a[5 * w + 8] = 0
    const b = a.map((v) => (v ? 200 : 0))
    expect(findContoursTree({ data: b, width: w, height: h })).toEqual(findContoursTree({ data: a, width: w, height: h }))
  })
})
