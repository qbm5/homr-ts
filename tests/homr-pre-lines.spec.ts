import { describe, it, expect } from 'vitest'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { loadFixture, decodeArray, countDiff, type FixArray } from './homr-pre-fixture-util'
import { makeLinesStronger } from '../src/pre/lines'

describe('makeLinesStronger (fixture)', () => {
  const fx = loadFixture<{ cases: { in: FixArray; out: FixArray }[] }>('lines.json')
  fx.cases.forEach((c, k) => {
    it(`case ${k}`, () => {
      const [h, w] = c.in.shape
      const r = makeLinesStronger({ data: decodeArray(c.in), width: w, height: h })
      expect(countDiff(r.data, decodeArray(c.out))).toBe(0)
    })
  })
})

const GOLD = process.env.HOMR_GOLDEN_DIR
describe.skipIf(!GOLD)('lines golden dumps', () => {
  const dirs = GOLD ? readdirSync(GOLD).filter((d) => existsSync(join(GOLD, d, 'meta.json'))) : []
  for (const d of dirs) {
    it(d, () => {
      const dir = join(GOLD!, d)
      const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'))
      const rd = (n: string) => new Uint8Array(readFileSync(join(dir, meta.arrays[n].file)))
      const [H, W] = meta.arrays.filt_staff.shape
      const r = makeLinesStronger({ data: rd('filt_staff'), width: W, height: H })
      expect(countDiff(r.data, rd('staff_strong'))).toBe(0)
    })
  }
})
