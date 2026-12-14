import { describe, it, expect } from 'vitest'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { loadFixture, decodeArray, countDiff, type FixArray } from './homr-pre-fixture-util'
import { applyClahe, claheOpenCV } from '../src/pre/clahe'
import { grayToBgr } from '../src/pre/types'

const fx = loadFixture<{ cases: { in: FixArray; out: FixArray }[] }>('clahe.json')

describe('homr CLAHE (OpenCV 5.0.0)', () => {
  fx.cases.forEach((c, i) => {
    const [h, w] = c.in.shape
    it(`case ${i} (${w}x${h})`, () => {
      const gray = { data: decodeArray(c.in), width: w, height: h }
      const exp = decodeArray(c.out)
      expect(countDiff(claheOpenCV(gray).data, exp)).toBe(0)
      expect(countDiff(applyClahe(grayToBgr(gray)).data, exp)).toBe(0)
    })
  })
})

const golden = process.env.HOMR_GOLDEN_DIR
describe.skipIf(!golden)('homr CLAHE golden', () => {
  const dirs = golden
    ? readdirSync(golden).filter((d) => statSync(join(golden, d)).isDirectory())
    : []
  for (const d of dirs) {
    it(`applyClahe ${d}`, () => {
      const meta = JSON.parse(readFileSync(join(golden!, d, 'meta.json'), 'utf8'))
      const [h, w] = meta.arrays.resized.shape
      const data = new Uint8Array(readFileSync(join(golden!, d, 'resized.u8')))
      const exp = new Uint8Array(readFileSync(join(golden!, d, 'clahe.u8')))
      const t = performance.now()
      const r = applyClahe({ data, width: w, height: h })
      console.log(`clahe ${d} ${w}x${h}: ${(performance.now() - t).toFixed(0)} ms`)
      expect(r.data.length).toBe(exp.length)
      expect(countDiff(r.data, exp)).toBe(0)
    })
  }
})
