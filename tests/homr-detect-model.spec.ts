/**
 * Pure-logic tests of the homr stage-(b) model port (constants, boxes arithmetic, StaffPoint /
 * Staff / MultiStaff, StaffRegions). Expected values come from the REAL homr Python classes
 * (fixturegen/model.py -> fixtures/homr-detect/model.json). Needs ./np (pyRound, npMean, npMedian,
 * pyFloorDiv) but none of the OpenCV primitives, except the two tests marked (needs boxPointsInt).
 */
import { describe, expect, it } from 'vitest'
import {
  AngledBoundingBox,
  BoundingBox,
  BoundingEllipse,
  RotatedBoundingBox,
  UnionFind,
  boxKey,
  mergeGroupsOptimized,
  mergeGroupsRecursive,
  mergeOverlayingBoundingBoxes,
} from '../src/detect/boxes'
import * as C from '../src/detect/constants'
import { BarLine, Clef, MultiStaff, Note, Rest, Staff, StaffPoint } from '../src/detect/model'
import { StaffRegions } from '../src/detect/staffRegions'
import type { RotatedRect } from '../src/detect/cv/types'
import { loadFixture } from './homr-detect-fixture-util'

const F: any = loadFixture('model.json')

const EMPTY = new Int32Array(0)
const tr = (p: [number, number]): [number, number] => [1.1 * p[0] + 0.01 * p[1] + 3.0, 0.02 * p[0] + 0.9 * p[1] - 2.0]
const mkPoint = (p: any) => new StaffPoint(p.x, p.y.slice(), p.angle)
const spJson = (p: StaffPoint) => ({ x: p.x, y: p.y, angle: p.angle, avg: p.averageUnitSize })
const staffJson = (s: Staff) => ({
  grid: s.grid.map(spJson),
  minX: s.minX,
  maxX: s.maxX,
  minY: s.minY,
  maxY: s.maxY,
  avg: s.averageUnitSize,
  yTol: s.yTolerance,
  isGrand: s.isGrandstaff,
  nsym: s.symbols.length,
})
const rbox = (box: RotatedRect, id = 0) => RotatedBoundingBox.fromParts({ box, polygon: EMPTY, debugId: id })
const rel = (a: number, b: number) => Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(b))

describe('constants', () => {
  const names: Record<string, (u: number) => number> = {
    tolerance_for_staff_line_detection: C.toleranceForStaffLineDetection,
    max_line_gap_size: C.maxLineGapSize,
    is_short_line: C.isShortLine,
    is_short_connected_line: C.isShortConnectedLine,
    min_height_for_brace_rough: C.minHeightForBraceRough,
    max_width_for_brace_rough: C.maxWidthForBraceRough,
    min_height_for_brace: C.minHeightForBrace,
    tolerance_for_touching_clefs: C.toleranceForTouchingClefs,
    tolerance_for_staff_at_any_point: C.toleranceForStaffAtAnyPoint,
    tolerance_note_grouping: C.toleranceNoteGrouping,
    bar_line_max_width: C.barLineMaxWidth,
    bar_line_min_height: C.barLineMinHeight,
    black_spot_removal_threshold: C.blackSpotRemovalThreshold,
  }
  it('functions match python (incl. round-half-even in toleranceForTouchingClefs)', () => {
    for (const [py, fn] of Object.entries(names)) {
      const want: number[] = F.constants.fns[py]
      F.constants.units.forEach((u: number, i: number) => {
        expect(fn(u), `${py}(${u})`).toBe(want[i])
      })
    }
  })
  it('variables match python', () => {
    const v = F.constants.vars
    expect(C.numberOfLinesOnAStaff).toBe(v.number_of_lines_on_a_staff)
    expect(C.maxNumberOfLedgerLines).toBe(v.max_number_of_ledger_lines)
    expect(C.staffLineSegmentXTolerance).toBe(v.staff_line_segment_x_tolerance)
    expect(C.minimumConnectionsToFormCombinedStaff).toBe(v.minimum_connections_to_form_combined_staff)
    expect(C.durationOfQuarter).toBe(v.duration_of_quarter)
    expect(C.imageNoiseLimit).toBe(v.image_noise_limit)
    expect(C.staffPositionTolerance).toBe(v.staff_position_tolerance)
    expect(C.maxAngleForLinesToBeParallel).toBe(v.max_angle_for_lines_to_be_parallel)
    expect(C.NOTEHEAD_SIZE_RATIO).toBe(v.NOTEHEAD_SIZE_RATIO)
  })
})

describe('StaffPoint', () => {
  it('averageUnitSize, findPositionInUnitSizes, transformCoordinates (random cases)', () => {
    for (const c of F.staffPoints.cases) {
      const p = mkPoint(c.p)
      expect(p.averageUnitSize).toBe(c.avg)
      for (const q of c.q) expect(p.findPositionInUnitSizes({ center: q.c }), JSON.stringify(q)).toBe(q.pos)
      expect(spJson(p.transformCoordinates(tr))).toEqual(c.t)
    }
  })
  it('argmin first-minimum ties and half-even rounding', () => {
    const p = mkPoint(F.staffPoints.tieP)
    for (const q of F.staffPoints.tie) expect(p.findPositionInUnitSizes({ center: q.c }), JSON.stringify(q)).toBe(q.pos)
  })
  it('merge (sorted y, mean angle, 1e-3 position tolerance)', () => {
    for (const m of F.spMerge) {
      const a = mkPoint(m.a)
      const b = mkPoint(m.b)
      if (m.res.error) expect(() => a.merge(b)).toThrow()
      else expect(spJson(a.merge(b))).toEqual(m.res)
    }
  })
  it('rejects non-multiples of 5 lines like python', () => {
    expect(F.spBad.err.error).toContain('A staff must consist of 5, 10, ... lines')
    expect(() => new StaffPoint(0, [1, 2, 3, 4], 0)).toThrow('A staff must consist of 5, 10, ... lines')
  })
  it('toBoundingBox (needs boxPointsInt)', () => {
    const bb = new StaffPoint(5.7, [10.2, 20, 30, 40, 50.9], 0).toBoundingBox()
    expect(bb.box).toEqual([5, 10, 5, 50])
    expect(bb.debugId).toBe(-2)
  })
})

describe('Staff', () => {
  it('construction, getAt, isOnStaffZone, yDistanceTo (random)', () => {
    for (const c of F.staffs.cases) {
      const s = new Staff(c.grid.map(mkPoint))
      expect(staffJson(s)).toEqual(c.s)
      for (const q of c.q) {
        const got = s.getAt(q.x)
        expect(got === null ? null : s.grid.indexOf(got), JSON.stringify(q)).toBe(q.at)
        expect(s.isOnStaffZone({ center: [q.x, q.y] }), JSON.stringify(q)).toBe(q.zone)
        expect(s.yDistanceTo([q.x, q.y]), JSON.stringify(q)).toBe(q.yd)
      }
    }
  })
  it('getAt returns the first minimum on ties and null beyond 50', () => {
    const s = new Staff(F.staffs.tieGrid.map(mkPoint))
    for (const q of F.staffs.tie) {
      const got = s.getAt(q.x)
      expect(got === null ? null : s.grid.indexOf(got), `x=${q.x}`).toBe(q.at)
    }
  })
  it('extendToXRange', () => {
    const base = new Staff(F.extend.grid.map(mkPoint))
    for (const c of F.extend.cases) expect(staffJson(base.extendToXRange(c.min, c.max)), JSON.stringify([c.min, c.max])).toEqual(c.s)
  })
  it('merge: int(round(x)) keys (half-even), later points overwrite, sorted; errors on mismatch', () => {
    const mk = (xs: number[], off: number) =>
      new Staff(xs.map((x, j) => new StaffPoint(x, [0, 1, 2, 3, 4].map((i) => off + 10.0 * i + 0.25 * j), 0.1 * j)))
    for (const m of F.staffMerge) {
      const A = mk(m.xa, m.oa)
      const B = mk(m.xb, m.ob)
      if (m.res.error) expect(() => A.merge(B), JSON.stringify([m.xa, m.xb])).toThrow()
      else expect(staffJson(A.merge(B)), JSON.stringify([m.xa, m.xb])).toEqual(m.res)
    }
  })
  it('transformCoordinates, symbol copies, queries by type', () => {
    const t = F.staffTransform
    const S = new Staff(t.grid.map(mkPoint))
    const ell = BoundingEllipse.fromParts({ box: t.ell.box, polygon: EMPTY, debugId: 3 })
    const stem = rbox(t.stem.box, 4)
    const note = new Note(ell, 3, stem, null)
    note.hasDot = true
    note.beams.push(stem)
    const bar = new BarLine(stem)
    const clef = new Clef(BoundingBox.fromParts({ box: t.bbox, polygon: EMPTY, debugId: 5 }))
    const rest = new Rest(BoundingBox.fromParts({ box: t.rbox, polygon: EMPTY, debugId: 6 }))
    for (const sy of [note, bar, clef, rest]) S.addSymbol(sy)
    S.isGrandstaff = true
    const T = S.transformCoordinates(tr)
    expect(staffJson(T)).toEqual(t.out.s)
    expect(
      T.symbols.map((x) => ({
        type: x.constructor.name,
        center: x.center,
        hasDot: Boolean((x as any).hasDot),
        nbeams: ((x as any).beams ?? []).length,
      })),
    ).toEqual(t.out.symbols)
    expect(S.getNotes()).toHaveLength(t.out.notes)
    expect(S.getBarLines()).toHaveLength(t.out.bars)
    expect(S.getClefs()).toHaveLength(t.out.clefs)
    expect(S.getNumberOfNotes()).toBe(t.out.nNotes)
    expect(S.getAllExceptNotes()).toHaveLength(t.out.exceptNotes)
    expect(staffJson(S.copy())).toEqual(t.out.copy)
    expect(S.copy().grid).toBe(S.grid) // python shares the list
    const nc = note.copy()
    expect(nc.center).toEqual(t.nonIdentCopy.center)
    expect(nc.hasDot).toBe(t.nonIdentCopy.hasDot) // copy() drops has_dot
    expect(nc.beams).toHaveLength(0)
  })
})

describe('MultiStaff', () => {
  const mkStaff = (miny: number) => new Staff([0, 10, 20].map((x) => new StaffPoint(x, [0, 1, 2, 3, 4].map((i) => miny + 10 * i), 0)))
  const M = F.multi
  const sts: Staff[] = M.miny.map(mkStaff)
  const conns: RotatedBoundingBox[] = M.conns.map((c: any, i: number) => rbox(c.box, i))
  it('stable sort by minY, merge (identity for staffs, box equality for connections)', () => {
    const m = new MultiStaff(sts, [conns[0], conns[2]])
    expect(m.staffs.map((s) => sts.indexOf(s))).toEqual(M.res.order)
    const mm = m.merge(new MultiStaff([sts[0], sts[2]], [conns[1], conns[2]]))
    expect(mm.staffs.map((s) => sts.indexOf(s))).toEqual(M.res.mergeStaffs)
    expect(mm.connections.map((c) => conns.indexOf(c))).toEqual(M.res.mergeConns)
    const mm2 = new MultiStaff([sts[3]], [conns[3], conns[0]]).merge(new MultiStaff([sts[3]], [conns[1], conns[2]]))
    expect(mm2.staffs.map((s) => sts.indexOf(s))).toEqual(M.res.merge2Staffs)
    expect(mm2.connections.map((c) => conns.indexOf(c))).toEqual(M.res.merge2Conns)
  })
  it('box equality matrix (-0.0 == 0.0)', () => {
    const eq = conns.map((a) => conns.map((b) => a.equals(b)))
    expect(eq).toEqual(M.res.boxEq)
    expect(boxKey(conns[0].box)).toBe(boxKey(conns[1].box))
    expect(boxKey([1, 2, 3, 4])).toBe(boxKey([1.0, 2.0, 3.0, -0 + 4]))
    expect(boxKey([0, 1])).toBe(boxKey([-0, 1]))
    expect(boxKey([0, 1])).not.toBe(boxKey([0, 1.5]))
  })
  it('createGrandstaffs / breakApart', () => {
    for (const g of M.res.grand) {
      const list = Array.from({ length: g.n }, (_, i) => mkStaff(10 + 70 * i))
      const ms = new MultiStaff(list, [conns[0]])
      const gs = ms.createGrandstaffs()
      expect(gs.staffs).toHaveLength(g.res.length)
      g.res.forEach((e: any, k: number) => {
        if ('src' in e) expect(gs.staffs[k]).toBe(list[e.src])
        else expect(staffJson(gs.staffs[k])).toEqual(e.merged)
      })
      expect(gs.connections).toHaveLength(g.conns)
      const bp = ms.breakApart().map((b) => [...b.staffs.map((s) => list.indexOf(s)), b.connections.length])
      expect(bp).toEqual(g.break)
    }
  })
})

describe('StaffRegions', () => {
  it('matches python incl. sentinels', () => {
    const R = F.regions
    const s = R.miny.map((m: number) => new MultiStaff([new Staff([0, 10, 20].map((x) => new StaffPoint(x, [0, 1, 2, 3, 4].map((i) => m + 10 * i), 0)))], []))
    const reg = new StaffRegions([s[0], new MultiStaff([...s[1].staffs, ...s[2].staffs], [])])
    expect(reg.centers).toEqual(R.centers)
    for (const q of R.q) {
      expect(reg.getStartOfClosestStaffAbove(q.y), `above ${q.y}`).toBe(q.above)
      expect(reg.getStartOfClosestStaffBelow(q.y), `below ${q.y}`).toBe(q.below)
    }
  })
})

describe('AngledBoundingBox', () => {
  it('angle normalisation branches (size swap only for |angle| > 45 branches) and edges', () => {
    for (const a of F.angled) {
      const r = rbox(a.in)
      expect(r.box, JSON.stringify(a.in)).toEqual(a.box)
      expect(r.center).toEqual(a.box[0])
      expect(r.size).toEqual(a.box[1])
      expect(r.angle).toBe(a.box[2])
      expect([r.topLeft, r.bottomLeft, r.topRight, r.bottomRight]).toEqual([a.tl, a.bl, a.tr, a.br])
      expect(rel(r.getCenterExtrapolated(13.5), a.extrap)).toBe(true)
    }
  })
  it('derived boxes and toBoundingBox (needs boxPointsInt)', () => {
    for (const a of F.angled) {
      const r = rbox(a.in)
      expect(r.makeBoxThicker(3).box).toEqual(a.thick)
      expect(r.makeBoxTallerKeepCenter(5).box.slice(0, 2)).toEqual(a.tallkeep)
      expect(r.ensureMinDimension(20, 20).box[1]).toEqual(a.emd)
      expect(r.moveToXHorizontalBy(7).box[0]).toEqual(a.move)
      expect(r.toBoundingBox().box).toEqual(a.tbb)
    }
  })
  it('isOverlappingExtrapolated (float floor division, tan op order)', () => {
    for (const c of F.extrapolated) {
      const a = rbox(c.a)
      const b = rbox(c.b)
      expect(a.isOverlappingExtrapolated(b, c.u), JSON.stringify(c)).toBe(c.res)
      expect(b.isOverlappingExtrapolated(a, c.u), JSON.stringify(c)).toBe(c.res2)
    }
  })
  it('equals is an AngledBoundingBox value comparison', () => {
    const a = rbox([[1, 2], [3, 4], 0])
    const b = BoundingEllipse.fromParts({ box: [[1.0, 2.0], [3.0, 4.0], -0.0], polygon: EMPTY })
    expect(a.equals(b)).toBe(true)
    expect(a.equals(rbox([[1, 2], [3, 4.5], 0]))).toBe(false)
    expect(a.equals(null)).toBe(false)
    expect(a instanceof AngledBoundingBox).toBe(true)
  })
})

describe('grouping', () => {
  it('UnionFind matches python (parent/rank/find)', () => {
    const u = F.unionFind
    const uf = new UnionFind(u.n)
    for (const [i, j] of u.ops) uf.union(i, j)
    // the fixture reads find() first, then parent (path compression applied)
    expect(Array.from({ length: u.n }, (_, i) => uf.find(i))).toEqual(u.find)
    expect(uf.parent).toEqual(u.parent)
    expect(uf.rank).toEqual(u.rank)
  })
  it('mergeOverlayingBoundingBoxes / mergeGroupsRecursive keep python group and member order (fake predicate)', () => {
    for (const g of F.groups) {
      const edges = new Set<string>(g.edges.map(([i, j]: number[]) => `${i},${j}`))
      const overlap = (g1: AngledBoundingBox[], g2: AngledBoundingBox[]) =>
        g1.some((x) => g2.some((y) => edges.has(`${x.debugId},${y.debugId}`) || edges.has(`${y.debugId},${x.debugId}`)))
      const boxes = Array.from({ length: g.n }, (_, i) => rbox([[i, 0], [1, 1], 0], i))
      const ids = (gs: AngledBoundingBox[][]) => gs.map((grp) => grp.map((b) => b.debugId))
      expect(ids(mergeOverlayingBoundingBoxes(boxes, overlap)), JSON.stringify(g)).toEqual(g.opt)
      expect(ids(mergeGroupsOptimized(boxes.map((b) => [b]), overlap))).toEqual(g.opt)
      expect(ids(mergeGroupsRecursive(boxes.map((b) => [b]), 0, overlap)), JSON.stringify(g)).toEqual(g.rec)
    }
  })
})
