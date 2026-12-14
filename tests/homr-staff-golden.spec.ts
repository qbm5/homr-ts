/**
 * Stage (c) golden check against full Python dumps written by
 * `sidecar/tools/dump_homr_staff.py` (no models: pixel side only).
 * Gated on HOMR_GOLDEN_DIR = a folder of dump dirs (each with meta.json).
 * Dirs whose meta.json is not a stage-(c) dump (other stages share the env var) are skipped.
 * The full check incl. transformer tokens and MusicXML is scripts/homr-port/staff-check.ts.
 */
import { describe, it, expect } from 'vitest'
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { countDiff } from './homr-staff-fixture-util'
import type { GrayImage } from '../src/pre/types'
import type { MultiStaffData } from '../src/staff/types'
import { ensureSameNumberOfStaffs, StaffRegions } from '../src/staff/regions'
import { prepareStaffImage } from '../src/staff/prepare'

interface Img {
  file: string
  width: number
  height: number
}

const golden = process.env.HOMR_GOLDEN_DIR
const dirs = golden
  ? readdirSync(golden)
      .map((d) => join(golden, d))
      .filter((d) => statSync(d).isDirectory() && existsSync(join(d, 'meta.json')))
      .filter((d) => 'regionCenters' in JSON.parse(readFileSync(join(d, 'meta.json'), 'utf8')))
  : []

function load(dir: string, img: Img): GrayImage {
  return { data: new Uint8Array(readFileSync(join(dir, img.file))), width: img.width, height: img.height }
}

describe.skipIf(dirs.length === 0)('homr stage (c) golden (HOMR_GOLDEN_DIR)', () => {
  for (const dir of dirs) {
    it(`transformer input canvases ${dir}`, () => {
      const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'))
      const page = load(dir, meta.page)
      const multi: MultiStaffData[] = meta.multiStaffs.map((m: { staffs: any[] }) => ({
        staffs: m.staffs.map((s) => ({ ...s, grid: s.grid.map((p: any) => ({ x: p.x, y: p.y })) })),
      }))
      const ens = ensureSameNumberOfStaffs(multi, page.height)
      expect(ens.branch).toBe(meta.ensured.branch)
      const regions = new StaffRegions(ens.multiStaffs)
      for (const rec of meta.staffs) {
        const r = prepareStaffImage(ens.multiStaffs[rec.system].staffs[rec.voice], page, regions)
        const exp = load(dir, rec.canvas)
        expect([r.image.width, r.image.height], `staff ${rec.index}`).toEqual([exp.width, exp.height])
        expect(countDiff(r.image.data, exp.data), `staff ${rec.index}`).toBe(0)
        expect(r.staff.isGrandstaff).toBe(rec.isGrandstaff)
      }
    }, 120_000)
  }
})
