/**
 * Tests of the homr stage-(b) staffDetection port against the REAL homr Python
 * (fixturegen/staff.py -> fixtures/homr-detect/staff.json): filter_line_peaks, find_horizontal_lines,
 * init_zone, connect_staff_lines, break_wide_fragments and a full detect_staff run on a synthetic page.
 */
import { describe, expect, it } from 'vitest'
import { RotatedBoundingBox } from '../src/detect/boxes'
import type { RotatedRect } from '../src/detect/cv/types'
import {
  breakWideFragments,
  connectStaffLines,
  detectStaff,
  filterLinePeaks,
  findHorizontalLines,
  initZone,
  StaffAnchor,
  StaffLineSegment,
} from '../src/detect/staffDetection'
import { decodeArray, loadFixture } from './homr-detect-fixture-util'

const F: any = loadFixture('staff.json')

const mkBox = (j: any, contours?: any): RotatedBoundingBox =>
  RotatedBoundingBox.fromParts({
    box: j.box as RotatedRect,
    polygon: Int32Array.from(j.polygon ?? []),
    contours: contours ? (decodeArray(contours) as Int32Array) : new Int32Array(0),
    debugId: j.id ?? 0,
  })

const fixImage = (a: any, width: number) => {
  const data = decodeArray(a) as Uint8Array
  return { data, width, height: data.length / width }
}

describe('filterLinePeaks', () => {
  F.filter_line_peaks.forEach((c: any, i: number) => {
    it(`case ${i}`, () => {
      const norm = new Float64Array(c.n)
      c.peaks.forEach((p: number, k: number) => (norm[p] = c.norm_at_peaks[k]))
      if (c.error) {
        expect(() => filterLinePeaks(c.peaks, norm)).toThrow(/^IndexError/)
        return
      }
      const [valid, groups] = filterLinePeaks(c.peaks, norm)
      expect(valid).toEqual(c.valid)
      expect(groups).toEqual(c.groups)
    })
  })
})

describe('findHorizontalLines', () => {
  F.find_horizontal_lines.forEach((c: any, i: number) => {
    it(`case ${i}`, () => {
      const shape = c.image.shape as number[]
      const img = fixImage(c.image, shape[1])
      if (c.error) {
        expect(() => findHorizontalLines(img, c.unit)).toThrow(/^IndexError/)
        return
      }
      expect(findHorizontalLines(img, c.unit)).toEqual(c.groups)
    })
  })
})

describe('initZone', () => {
  F.init_zone.forEach((c: any, i: number) => {
    it(`case ${i}`, () => {
      const anchors = c.symbols.map((s: any) => ({ symbol: mkBox(s) }) as unknown as StaffAnchor)
      const zones = initZone(anchors, c.shape as [number, number])
      expect(zones.map((z) => [z.start, z.stop])).toEqual(c.zones)
    })
  })
})

describe('connectStaffLines', () => {
  F.connect_staff_lines.forEach((c: any, i: number) => {
    it(`case ${i}`, () => {
      const frags = c.frags.map((f: any) => mkBox(f))
      const segs: StaffLineSegment[] = connectStaffLines(frags, c.unit)
      const got = segs.map((s) => ({
        id: s.debugId,
        frags: s.staffFragments.map((f) => frags.indexOf(f)),
        min_x: s.minX,
        max_x: s.maxX,
        min_y: s.minY,
        max_y: s.maxY,
      }))
      expect(got).toEqual(c.segments)
    })
  })
})

describe('breakWideFragments', () => {
  F.break_wide_fragments.forEach((c: any, i: number) => {
    it(`case ${i}`, () => {
      const frags = c.frags.map((f: any) => mkBox(f, f.contours))
      const res = breakWideFragments(frags, c.limit)
      expect(res.length).toBe(c.result.length)
      res.forEach((r, k) => {
        const e = c.result[k]
        const pts = r.contours
        let wsum = 0
        for (let j = 0; j < pts.length; j++) wsum += (j + 1) * pts[j]
        expect(r.box).toEqual(e.box)
        expect(r.debugId).toBe(e.id)
        expect(pts.length / 2).toBe(e.n)
        expect(wsum).toBe(e.wsum)
        expect(Array.from(pts.slice(0, 8))).toEqual(e.head)
        expect(Array.from(pts.slice(-8))).toEqual(e.tail)
      })
    })
  })
})

describe('detectStaff (synthetic page)', () => {
  const D = F.detect_staff
  const img = fixImage(D.image, D.shape[1])
  const frags: RotatedBoundingBox[] = D.frags.map((f: any) => mkBox(f, f.contours))
  const clefs = D.clefs.map((f: any) => mkBox(f, f.contours))
  const bars = D.bars.map((f: any) => mkBox(f, f.contours))
  const tr: Record<string, any> = {}
  const staffs = detectStaff(img, frags, clefs, bars, (n, v) => {
    tr[n] = Array.isArray(v) ? v.slice() : v
  })
  const seg = (s: StaffLineSegment) => ({
    id: s.debugId,
    frags: s.staffFragments.map((f) => frags.indexOf(f)),
    min_x: s.minX,
    max_x: s.maxX,
    min_y: s.minY,
    max_y: s.maxY,
  })
  const anchor = (a: StaffAnchor, full: boolean) => {
    const d: any = {
      symbol: { box: a.symbol.box },
      lines: full ? a.staffLines.map(seg) : a.staffLines.map((s) => s.staffFragments.map((f) => frags.indexOf(f))),
      avg: a.averageUnitSize,
      y_range: [a.yRange.start, a.yRange.stop],
      zone: [a.zone.start, a.zone.stop],
    }
    if (full) Object.assign(d, { unit_sizes: a.unitSizes, min_y: a.minY, max_y: a.maxY })
    return d
  }

  it('anchors', () => {
    expect(tr.anchors_clefs.map((a: StaffAnchor) => anchor(a, true))).toEqual(D.anchors_clefs)
    expect(tr.possible_other_clefs.map((b: RotatedBoundingBox) => ({ box: b.box }))).toEqual(D.possible_other_clefs)
    expect(tr.anchors_other_clefs.map((a: StaffAnchor) => anchor(a, false))).toEqual(D.anchors_other_clefs)
    expect(tr.anchors_bars.map((a: StaffAnchor) => anchor(a, false))).toEqual(D.anchors_bars)
  })

  it('raw staffs', () => {
    expect(
      tr.raw_staffs_with_duplicates.map((s: any) => ({
        staff_id: s.staffId,
        box: s.box,
        lines: s.lines.map(seg),
        n_anchors: s.anchors.length,
      })),
    ).toEqual(D.raw_staffs_with_duplicates)
    expect(tr.raw_staffs.length).toBe(D.n_raw_staffs)
  })

  it('resampled staffs', () => {
    expect(staffs.length).toBe(D.staffs.length)
    staffs.forEach((s, i) => {
      const e = D.staffs[i]
      const arr = decodeArray(e.grid) as Float64Array
      expect(s.grid.length).toBe(e.n)
      const got: number[] = []
      for (const p of s.grid) got.push(p.x, ...p.y, p.angle, p.averageUnitSize)
      expect(got).toEqual(Array.from(arr))
      expect([s.minX, s.maxX, s.minY, s.maxY, s.averageUnitSize]).toEqual([e.min_x, e.max_x, e.min_y, e.max_y, e.avg])
    })
  })
})
