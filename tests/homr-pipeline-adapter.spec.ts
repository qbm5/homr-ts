/**
 * homr stage (b) -> (c) adapter (src/core/omr/homr/adapter.ts).
 *
 * Ungated: synthetic staffs. Gated (HOMR_PIPELINE_DUMPS = the scratch folder
 * holding detect/dump/<image>/ and staff/dump/<image>/): run TS stage (b) on
 * Python's InputPredictions, adapt, and require deep equality with the
 * multi_staffs stage (c)'s checker reads from Python's dump.
 */
import * as fs from 'node:fs'
import * as path from 'node:path'
import { describe, expect, it } from 'vitest'
import { multiStaffsToData, staffToData } from '../src/adapter'
import { detectStaffs } from '../src/detect/detect'
import { MultiStaff, Staff, StaffPoint } from '../src/detect/model'
import { inputPredictionsFrom, type DumpMeta } from '../src/detect/serialize'

function staffAt(y0: number, gap: number, xs: number[]): Staff {
  return new Staff(xs.map((x, i) => new StaffPoint(x, [0, 1, 2, 3, 4].map((k) => y0 + k * gap + i * 0.1), 0.01)))
}

describe('homr adapter (b -> c), synthetic', () => {
  it('copies every field stage (c) reads, unchanged and float64', () => {
    const s = staffAt(100.123456789, 10.000000001, [50.5, 60.25, 70])
    s.isGrandstaff = true
    const d = staffToData(s)
    expect(d).toEqual({
      grid: s.grid.map((p) => ({ x: p.x, y: p.y })),
      minX: s.minX,
      maxX: s.maxX,
      minY: s.minY,
      maxY: s.maxY,
      averageUnitSize: s.averageUnitSize,
      isGrandstaff: true,
    })
    expect(Object.keys(d.grid[0]).sort()).toEqual(['x', 'y'])
    expect(d.minY).toBe(100.123456789)
    // copies, not aliases
    expect(d.grid[0].y).not.toBe(s.grid[0].y)
    d.grid[0].y[0] = -1
    expect(s.grid[0].y[0]).toBe(100.123456789)
  })

  it('keeps MultiStaff order (sorted by min_y) and structure', () => {
    const lower = staffAt(300, 10, [10, 20])
    const upper = staffAt(100, 10, [10, 20])
    const other = staffAt(600, 12, [5, 15, 25])
    const data = multiStaffsToData([new MultiStaff([lower, upper], []), new MultiStaff([other], [])])
    expect(data.map((m) => m.staffs.map((s) => s.minY))).toEqual([[100, 300], [600]])
    expect(data[1].staffs[0].grid).toHaveLength(3)
    expect(data[0].staffs[0].isGrandstaff).toBe(false)
  })
})

const root = process.env.HOMR_PIPELINE_DUMPS ?? ''

interface PyStaff {
  grid: { x: number; y: number[]; unit: number }[]
  minX: number
  maxX: number
  minY: number
  maxY: number
  averageUnitSize: number
  isGrandstaff: boolean
}

function images(): string[] {
  if (!root) return []
  const d = path.join(root, 'detect', 'dump')
  return fs.existsSync(d) ? fs.readdirSync(d).filter((n) => fs.existsSync(path.join(root, 'staff', 'dump', n, 'meta.json'))) : []
}

describe.skipIf(!root)('homr adapter (b -> c) vs Python dumps', () => {
  it('finds dumps', () => expect(images().length).toBeGreaterThan(0))
  for (const name of images()) {
    it(name, () => {
      const dDir = path.join(root, 'detect', 'dump', name)
      const meta = JSON.parse(fs.readFileSync(path.join(dDir, 'meta.json'), 'utf8')) as DumpMeta
      const preds = inputPredictionsFrom(meta, (n) => {
        const b = fs.readFileSync(path.join(dDir, meta.arrays[n].file))
        return new Uint8Array(b.buffer, b.byteOffset, b.byteLength)
      })
      const ts = multiStaffsToData(detectStaffs(preds).multiStaffs)
      const py = JSON.parse(fs.readFileSync(path.join(root, 'staff', 'dump', name, 'meta.json'), 'utf8')) as {
        multiStaffs: { staffs: PyStaff[] }[]
      }
      const expected = py.multiStaffs.map((m) => ({
        staffs: m.staffs.map((s) => ({ ...s, grid: s.grid.map((p) => ({ x: p.x, y: p.y })) })),
      }))
      expect(ts).toStrictEqual(expected)
    }, 120_000)
  }
})
