import { describe, expect, it } from 'vitest'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { autocrop, dilateRect, erodeRect, findExternalContours, thresholdBinary } from '../src/pre/autocrop'
import { countDiff, decodeArray, loadFixture, type FixArray } from './homr-pre-fixture-util'

interface Fx {
  cases: { in: FixArray; out: FixArray }[]
  contours: { in: FixArray; contours: { area: number; rect: number[] }[] }[]
}
const fx = loadFixture<Fx>('autocrop.json')

describe('homr autocrop (fixtures)', () => {
  fx.cases.forEach((c, i) => {
    it(`case ${i}`, () => {
      const [h, w] = c.in.shape
      const out = autocrop({ data: decodeArray(c.in), width: w, height: h })
      expect([out.height, out.width]).toEqual([c.out.shape[0], c.out.shape[1]])
      expect(countDiff(out.data, decodeArray(c.out))).toBe(0)
    })
  })
  fx.contours.forEach((c, i) => {
    it(`contours ${i}`, () => {
      const [h, w] = c.in.shape
      const got = findExternalContours({ data: decodeArray(c.in), width: w, height: h })
      expect(got).toEqual(c.contours)
    })
  })
})

describe('primitives', () => {
  const img = (w: number, h: number, d: number[]) => ({ data: Uint8Array.from(d), width: w, height: h })
  it('threshold edge cases', () => {
    const g = img(3, 1, [0, 100, 255])
    expect(Array.from(thresholdBinary(g, -1).data)).toEqual([255, 255, 255])
    expect(Array.from(thresholdBinary(g, 255).data)).toEqual([0, 0, 0])
    expect(Array.from(thresholdBinary(g, 100.5).data)).toEqual([0, 0, 255])
  })
  it('dilate/erode ignore out-of-image pixels', () => {
    const g = img(5, 1, [255, 255, 255, 255, 255])
    expect(Array.from(erodeRect(g, 3, 3).data)).toEqual([255, 255, 255, 255, 255])
    const p = img(5, 1, [0, 0, 255, 0, 0])
    expect(Array.from(dilateRect(p, 3, 1).data)).toEqual([0, 255, 255, 255, 0])
  })
})

const goldenDir = process.env.HOMR_GOLDEN_DIR
describe.skipIf(!goldenDir)('homr autocrop (golden dumps)', () => {
  const dirs = goldenDir
    ? readdirSync(goldenDir).filter((d) => existsSync(join(goldenDir, d, 'meta.json')))
    : []
  for (const d of dirs) {
    it(d, () => {
      const base = join(goldenDir!, d)
      const meta = JSON.parse(readFileSync(join(base, 'meta.json'), 'utf8'))
      const load = (name: string) => {
        const a = meta.arrays[name]
        const b = readFileSync(join(base, a.file))
        return { data: new Uint8Array(b.buffer, b.byteOffset, b.byteLength), shape: a.shape as number[] }
      }
      const src = load('decoded')
      const exp = load('autocrop')
      const out = autocrop({ data: src.data, width: src.shape[1], height: src.shape[0] })
      expect([out.height, out.width]).toEqual([exp.shape[0], exp.shape[1]])
      expect(countDiff(out.data, exp.data)).toBe(0)
    })
  }
})
