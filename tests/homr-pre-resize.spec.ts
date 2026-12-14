import { describe, it, expect } from 'vitest'
import { createHash } from 'node:crypto'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { loadFixture, decodeArray, countDiff, type FixArray } from './homr-pre-fixture-util'
import { calcTargetImageSize, pilResizeBicubic, resizeImage } from '../src/pre/resize'

const fx = loadFixture<{
  input: FixArray
  cases: { w: number; h: number; out?: FixArray; out_sha?: string }[]
  targetSizes: [number, number, number, number][]
}>('resize.json')

describe('homr resize (Pillow BICUBIC)', () => {
  it('calcTargetImageSize matches fixtures', () => {
    for (const [w, h, tw, th] of fx.targetSizes) {
      expect(calcTargetImageSize(w, h), `${w}x${h}`).toEqual([tw, th])
    }
  })

  const [H, W] = fx.input.shape
  const input = { data: decodeArray(fx.input), width: W, height: H }
  for (const c of fx.cases) {
    it(`pilResizeBicubic ${W}x${H} -> ${c.w}x${c.h}`, () => {
      const r = pilResizeBicubic(input, c.w, c.h)
      expect([r.width, r.height]).toEqual([c.w, c.h])
      if (c.out) {
        const exp = decodeArray(c.out)
        expect(r.data.length).toBe(exp.length)
        expect(countDiff(r.data, exp)).toBe(0)
      } else {
        expect(createHash('sha256').update(r.data).digest('hex')).toBe(c.out_sha)
      }
    })
  }
})

const golden = process.env.HOMR_GOLDEN_DIR
describe.skipIf(!golden)('homr resize golden', () => {
  const dirs = golden
    ? readdirSync(golden).filter((d) => statSync(join(golden, d)).isDirectory())
    : []
  for (const d of dirs) {
    it(`resizeImage ${d}`, () => {
      const meta = JSON.parse(readFileSync(join(golden!, d, 'meta.json'), 'utf8'))
      const [h, w] = meta.arrays.autocrop.shape
      const data = new Uint8Array(readFileSync(join(golden!, d, 'autocrop.u8')))
      const exp = new Uint8Array(readFileSync(join(golden!, d, 'resized.u8')))
      const t = performance.now()
      const r = resizeImage({ data, width: w, height: h })
      console.log(`resize ${d} ${w}x${h}: ${(performance.now() - t).toFixed(0)} ms`)
      expect(r.data.length).toBe(exp.length)
      expect(countDiff(r.data, exp)).toBe(0)
    })
  }
})
