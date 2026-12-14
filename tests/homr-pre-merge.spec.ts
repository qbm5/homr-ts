import { describe, it, expect } from 'vitest'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { loadFixture, decodeArray, countDiff, type FixArray } from './homr-pre-fixture-util'
import { mergePatches, classMasks } from '../src/pre/segnet'

describe('mergePatches (fixture)', () => {
  const fx = loadFixture<{ cases: { shape: number[]; win: number; step: number; patches: FixArray; out: FixArray }[] }>('merge.json')
  fx.cases.forEach((c, k) => {
    it(`case ${k} ${c.shape.join('x')}`, () => {
      const [h, w] = c.shape
      const all = decodeArray(c.patches)
      const n = c.patches.shape[0]
      const per = c.win * c.win
      const patches = Array.from({ length: n }, (_, i) => all.subarray(i * per, (i + 1) * per))
      const out = mergePatches(patches, h, w, c.win, c.step)
      expect(countDiff(out, decodeArray(c.out))).toBe(0)
    })
  })
  it('averages overlapping classes with truncation', () => {
    // 1x? synthetic: win 2, step 2 on a 2x3 image -> windows at x=0,1 overlap on column 1
    const a = Uint8Array.from([2, 2, 2, 2])
    const b = Uint8Array.from([5, 5, 5, 5])
    const out = mergePatches([a, b], 2, 3, 2, 2)
    expect(Array.from(out)).toEqual([2, 3, 5, 2, 3, 5])
  })
})

const GOLD = process.env.HOMR_GOLDEN_DIR
describe.skipIf(!GOLD)('merge golden dumps', () => {
  const dirs = GOLD ? readdirSync(GOLD).filter((d) => existsSync(join(GOLD, d, 'meta.json'))) : []
  for (const d of dirs) {
    it(d, () => {
      const dir = join(GOLD!, d)
      const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'))
      const rd = (n: string) => new Uint8Array(readFileSync(join(dir, meta.arrays[n].file)))
      const [H, W] = meta.arrays.clahe.shape
      const all = rd('patches')
      const per = 320 * 320
      const n = meta.arrays.patches.shape[0]
      const patches = Array.from({ length: n }, (_, i) => all.subarray(i * per, (i + 1) * per))
      const merged = mergePatches(patches, H, W, 320, 320)
      expect(countDiff(merged, rd('merged'))).toBe(0)
      const m = classMasks(merged, W, H)
      for (const k of ['stems_rest', 'notehead', 'clefs_keys', 'staff', 'symbols'] as const) {
        expect(countDiff(m[k].data, rd('pred_' + k)), k).toBe(0)
      }
    }, 60000)
  }
})
