/**
 * Tests of the homr stage-(b) note / bar line / brace ports (noteDetection, barLines, braceDot).
 * Expected values come from the REAL homr Python (fixturegen/notes.py -> fixtures/homr-detect/notes.json).
 */
import { describe, expect, it } from 'vitest'
import { BoundingBox, BoundingEllipse, RotatedBoundingBox } from '../src/detect/boxes'
import { detectBarLines, prepareBarLineImage } from '../src/detect/barLines'
import {
  createGrandstaffs,
  filterForTallElements,
  findBracesBracketsAndGrandStaffLines,
  getConnectionsBetweenStaffs,
  getConnectionsBetweenStaffsAtBarLines,
  getConnectionsBetweenStaffsAtClefs,
  getConnectionsBetweenStaffsAtLines,
  mergeMultiStaffIfTheyShareAStaff,
  prepareBraceDotImage,
} from '../src/detect/braceDot'
import { BarLine, Clef, MultiStaff, Staff, StaffPoint } from '../src/detect/model'
import {
  NoteheadWithStem,
  addNotesToStaffs,
  adjustBbox,
  checkBboxSize,
  combineNoteheadsWithStems,
  getCenter,
  splitClumpsOfNoteheads,
} from '../src/detect/noteDetection'
import { StemDirection } from '../src/detect/model'
import { decodeArray, loadFixture, type FixArray } from './homr-detect-fixture-util'

const F: any = loadFixture('notes.json')
const CONT = Int32Array.from([1, 2, 3, 4, 5, 6])

const mask = (a: FixArray) => ({ data: decodeArray(a) as Uint8Array, width: a.shape[1], height: a.shape[0] })

function h32(arr: ArrayLike<number>): number {
  let h = 0
  for (let i = 0; i < arr.length; i++) h = (Math.imul(h, 31) + arr[i]) >>> 0
  return h
}
const ellJson = (e: BoundingEllipse) => ({
  box: e.box,
  id: e.debugId,
  np: e.polygon.length / 2,
  hp: h32(e.polygon),
  hc: h32(e.contours),
})
const mkEll = (b: any, id = 0) => new BoundingEllipse(b, CONT, id)
const mkRot = (b: any, id = 0) => new RotatedBoundingBox(b, CONT, id)
const mkStaff = (x0: number, x1: number, ytop: number, unit: number) => {
  const grid: StaffPoint[] = []
  for (let x = x0; x <= x1; x += 20) grid.push(new StaffPoint(x, [0, 1, 2, 3, 4].map((k) => ytop + k * unit), 0))
  return new Staff(grid)
}

describe('noteDetection helpers', () => {
  it('adjustBbox (incl. negative / out of range bboxes)', () => {
    const m = mask(F.mask)
    for (const [b, expected] of F.adjust) expect(adjustBbox(b, m), JSON.stringify(b)).toEqual(expected)
    expect(F.adjust.length).toBeGreaterThan(40)
  })

  it('getCenter (round half to even)', () => {
    for (const [b, expected] of F.center) expect(getCenter(b), JSON.stringify(b)).toEqual(expected)
  })

  it('checkBboxSize', () => {
    const m = mask(F.mask2)
    for (const [b, u, expected] of F.check) expect(checkBboxSize(b, m, u), JSON.stringify([b, u])).toEqual(expected)
    expect(F.check.some((c: any) => c[2].length > 1)).toBe(true)
  })

  it('splitClumpsOfNoteheads', () => {
    const m = mask(F.mask2)
    const staff = mkStaff(0, 200, 30, 10)
    for (const c of F.split) {
      const stem = mkRot([[60, 40], [3, 40], 0], 1)
      const nh = new NoteheadWithStem(mkEll(c.in.box, 7), stem, StemDirection.UP)
      const res = splitClumpsOfNoteheads(nh, m, staff)
      expect(res.length).toBe(c.res.length)
      if (c.same) expect(res[0]).toBe(nh)
      res.forEach((r, i) => {
        expect(ellJson(r.notehead)).toEqual(c.res[i].e)
        expect(r.stem === stem).toBe(c.res[i].same_stem)
        expect(r.stemDirection).toBe(c.res[i].dir)
      })
    }
  })

  it('combineNoteheadsWithStems (stable sort, first stem wins, direction)', () => {
    const nhs = F.combine.noteheads.map((n: any) => mkEll(n.box, n.id))
    const stems = F.combine.stems.map((s: any) => mkRot(s.box, s.id))
    const res = combineNoteheadsWithStems(nhs, stems)
    const got = res.map((r) => [
      nhs.indexOf(r.notehead),
      r.stem === null ? null : stems.indexOf(r.stem),
      r.stemDirection,
    ])
    expect(got).toEqual(F.combine.res)
  })

  it('addNotesToStaffs', () => {
    const m = mask(F.mask3)
    const staffs = F.addnotes.staff_y.map(([y, u]: number[]) => mkStaff(0, 280, y, u))
    const heads = F.addnotes.heads.map((b: any, i: number) => mkEll(b, i))
    const notes = addNotesToStaffs(
      staffs,
      heads.map((h: BoundingEllipse) => new NoteheadWithStem(h, null, null)),
      m,
      m,
    )
    expect(notes.map((n) => ({ e: ellJson(n.box), pos: n.position, center: n.center }))).toEqual(F.addnotes.notes)
    expect(staffs.map((s: Staff) => s.symbols.map((x) => notes.indexOf(x as any)))).toEqual(F.addnotes.staff_notes)
  })
})

describe('barLines', () => {
  it('prepareBarLineImage = dilate with np.ones((5, 3))', () => {
    const a = F.barmask as FixArray
    const out = prepareBarLineImage(mask(a))
    expect(Array.from(out.data)).toEqual(Array.from(decodeArray(F.bardilate)))
  })

  it('detectBarLines', () => {
    const boxes = F.bars.boxes.map((b: any, i: number) => mkRot(b, i))
    const res = detectBarLines(boxes, F.bars.unit)
    expect(res.map((r: RotatedBoundingBox) => boxes.indexOf(r))).toEqual(F.bars.res)
  })
})

describe('braceDot', () => {
  it('prepareBraceDotImage', () => {
    const out = prepareBraceDotImage(mask(F.bd_sym), mask(F.bd_staff))
    expect(Array.from(out.data)).toEqual(Array.from(decodeArray(F.bd_img)))
  })

  const setup = () => {
    const staffs: Staff[] = F.brace.staffs.map(([minY, unit]: number[], k: number) => {
      const s = mkStaff(0, 300, 100 + 180 * k, 10 + k)
      expect(s.minY).toBe(minY)
      expect(s.averageUnitSize).toBe(unit)
      s.addSymbol(new BarLine(mkRot([[100 + 40 * k, s.minY + 20], [3, 40], 0], k)))
      s.addSymbol(new BarLine(mkRot([[250, s.minY + 20], [3, 40], 0], k)))
      s.addSymbol(new BarLine(mkRot([[175, 200 + 10 * k], [3, 100], 0], k)))
      s.addSymbol(new Clef(new BoundingBox([5, Math.trunc(s.minY), 25, Math.trunc(s.maxY)], CONT, k)))
      return s
    })
    const bd: RotatedBoundingBox[] = F.brace.bd.map((b: any, i: number) => mkRot(b, i))
    const idx = (l: RotatedBoundingBox[]) => l.map((x) => bd.indexOf(x))
    const sidx = (m: MultiStaff) => ({ staffs: m.staffs.map((s) => staffs.indexOf(s)), connections: idx(m.connections) })
    return { staffs, bd, idx, sidx }
  }

  it('filterForTallElements', () => {
    const { staffs, bd, idx } = setup()
    expect(idx(filterForTallElements(bd, staffs))).toEqual(F.brace.tall)
  })

  it('connection finders', () => {
    const { staffs, bd, idx } = setup()
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        expect(idx(getConnectionsBetweenStaffsAtBarLines(staffs[i], staffs[j], bd))).toEqual(F.brace.bar[i][j])
        expect(idx(getConnectionsBetweenStaffsAtClefs(staffs[i], staffs[j], bd))).toEqual(F.brace.clef[i][j])
        expect(idx(getConnectionsBetweenStaffsAtLines(staffs[i], staffs[j], bd))).toEqual(F.brace.line[i][j])
      }
    }
    expect(idx(getConnectionsBetweenStaffs(staffs[0], staffs[1], bd))).toEqual(F.brace.all01)
  })

  it('mergeMultiStaffIfTheyShareAStaff (identity, order)', () => {
    const { staffs, bd, sidx } = setup()
    const ms = [
      new MultiStaff([staffs[0], staffs[1]], [bd[0]]),
      new MultiStaff([staffs[2]], []),
      new MultiStaff([staffs[3], staffs[2]], [bd[1]]),
      new MultiStaff([staffs[1], staffs[2]], [bd[0], bd[3]]),
    ]
    expect(mergeMultiStaffIfTheyShareAStaff(ms).map(sidx)).toEqual(F.brace.merged)
    const ms2 = [new MultiStaff([staffs[0], staffs[1]], [bd[0]]), new MultiStaff([staffs[2], staffs[3]], [bd[1]])]
    expect(mergeMultiStaffIfTheyShareAStaff(ms2).map(sidx)).toEqual(F.brace.merged2)
  })

  it('createGrandstaffs + findBracesBracketsAndGrandStaffLines', () => {
    const { staffs, bd, idx } = setup()
    const gs = createGrandstaffs([
      new MultiStaff(staffs.slice(0, 3), [bd[0]]),
      new MultiStaff(staffs, [bd[1]]),
      new MultiStaff([staffs[0]], []),
    ])
    expect(
      gs.map((m) =>
        m.staffs.map((s) => [Number(s.isGrandstaff), s.grid.length, s.symbols.length, s.minY, s.averageUnitSize]),
      ),
    ).toEqual(F.brace.grand)

    const traces: string[] = []
    const fb = findBracesBracketsAndGrandStaffLines(staffs, bd, (n) => traces.push(n))
    expect(traces).toEqual(['brace_dot_tall', 'multi_staffs_merged'])
    expect(
      fb.map((m) => ({
        staffs: null,
        n: m.staffs.length,
        grand: m.staffs.map((s) => Number(s.isGrandstaff)),
        connections: idx(m.connections),
      })),
    ).toEqual(F.brace.find)
  })
})
