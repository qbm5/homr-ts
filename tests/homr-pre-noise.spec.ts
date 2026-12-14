import { describe, it, expect } from 'vitest'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { loadFixture, decodeArray, countDiff, type FixArray } from './homr-pre-fixture-util'
import { createGrid, applyNoiseFilter, handleFilterResults, filterPredictions } from '../src/pre/noiseFilter'
import type { GrayImage, InputPredictions } from '../src/pre/types'

const times255 = (a: Uint8Array) => a.map((v) => (v * 255) & 255)

describe('noise filter (fixture)', () => {
  const fx = loadFixture<{
    cases: { staff: FixArray; grid: FixArray; filtered: number; total: number; mask: FixArray | null }[]
  }>('noise.json')
  fx.cases.forEach((c, k) => {
    it(`case ${k}`, () => {
      const [H, W] = c.staff.shape
      const g: GrayImage = { data: times255(decodeArray(c.staff)), width: W, height: H }
      const M = Math.floor(H / 20)
      const N = Math.floor(W / 20)
      const grid = createGrid(g, M, N)
      expect(countDiff(grid.grid, decodeArray(c.grid))).toBe(0)
      const r = applyNoiseFilter(grid, W, H, M, N)
      expect(r.filtered).toBe(c.filtered)
      expect(r.total).toBe(c.total)
      const mask = handleFilterResults(r.filtered, r.total, r.mask)
      if (c.mask === null) expect(mask).toBeNull()
      else {
        expect(mask).not.toBeNull()
        expect(countDiff(mask!, decodeArray(c.mask))).toBe(0)
      }
    })
  })
  it('filterPredictions returns same object when nothing filtered', () => {
    const w = 40
    const h = 40
    const z = () => ({ data: new Uint8Array(w * h), width: w, height: h })
    const pred: InputPredictions = {
      width: w, height: h,
      original: { data: new Uint8Array(w * h * 3), width: w, height: h },
      preprocessed: z(), notehead: z(), symbols: z(), staff: z(), clefs_keys: z(), stems_rest: z(),
    }
    expect(filterPredictions(pred)).toBe(pred)
  })
})

const GOLD = process.env.HOMR_GOLDEN_DIR
describe.skipIf(!GOLD)('noise golden dumps', () => {
  const dirs = GOLD ? readdirSync(GOLD).filter((d) => existsSync(join(GOLD, d, 'meta.json'))) : []
  for (const d of dirs) {
    it(d, () => {
      const dir = join(GOLD!, d)
      const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'))
      const rd = (n: string) => new Uint8Array(readFileSync(join(dir, meta.arrays[n].file)))
      const [H, W] = meta.arrays.pred_staff.shape
      const grid = createGrid({ data: times255(rd('pred_staff')), width: W, height: H }, Math.floor(H / 20), Math.floor(W / 20))
      expect(countDiff(grid.grid, rd('noise_grid'))).toBe(0)
      const g = (n: string): GrayImage => ({ data: rd('pred_' + n), width: W, height: H })
      const pred: InputPredictions = {
        width: W, height: H,
        original: { data: rd('pred_original'), width: W, height: H },
        preprocessed: g('preprocessed'), notehead: g('notehead'), symbols: g('symbols'),
        staff: g('staff'), clefs_keys: g('clefs_keys'), stems_rest: g('stems_rest'),
      }
      const out = filterPredictions(pred)
      if (!meta.info.noiseMaskApplied) expect(out).toBe(pred)
      else expect(existsSync(join(dir, 'noise_mask.u8'))).toBe(true)
      expect(countDiff(out.original.data, rd('filt_original'))).toBe(0)
      for (const k of ['preprocessed', 'notehead', 'symbols', 'staff', 'clefs_keys', 'stems_rest'] as const) {
        expect(countDiff(out[k].data, rd('filt_' + k)), k).toBe(0)
      }
    }, 60000)
  }
})
