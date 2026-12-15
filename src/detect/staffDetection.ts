/**
 * Staff detection: staff-line fragments + anchors -> raw staffs -> resampled Staff grids.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/staff_detection.py (prepare_staff_image, StaffLineSegment, StaffAnchor,
 * _get_all_contours, RawStaff, get_staff_for_anchor, find_raw_staffs_by_connecting_line_fragments,
 * remove_duplicate_staffs, connect_staff_lines, are_lines_crossing, are_lines_parallel,
 * begins_or_ends_on_one_staff_line, find_staff_anchors, resample_staff_segment, resample_staff(s),
 * filter_edge_of_vision, sort_staffs_top_to_bottom, filter_unusual_anchors, init_zone,
 * filter_line_peaks, find_horizontal_lines, predict_other_anchors_from_clefs, break_wide_fragments,
 * detect_staff). Not ported: debug drawing, make_lines_stronger (stage (a) has it).
 *
 * Parity-relevant behaviours reproduced:
 *  - Box-value equality (Python __eq__/__hash__ of AngledBoundingBox = tuple equality of `box`):
 *    StaffLineSegment.merge ("fragment not in list"), set(...).issubset(set(...)) (key sets),
 *    list.remove (first identical-or-equal element), `s != overlapping[0]` (drops every equal one),
 *    StaffLineSegment __eq__/__hash__ = frozenset of fragments (sorted unique box keys).
 *  - Python sorted(..., reverse=True) is stable (equal keys keep original order); then pop() from the end.
 *  - Python round() = half-to-even (pyRound), int() = truncation (never -0), `//` on floats (pyFloorDiv),
 *    np.mean/np.std pairwise (npMean/npStd), min()/max() first extreme, dict insertion order (Map).
 *  - resample_staff_segment quirk: indices of np.diff(center_values) are applied to axis_center.
 *  - filter_line_peaks: peaks[0] on an empty array is an IndexError in Python (thrown as Error "IndexError: ...").
 *  - break_wide_fragments quirk: contours_right.append(contours_left[-1]) appends contours_right[0] itself.
 */
import type { GrayImage } from '../pre/types'
import { createRotatedBoundingBox, RotatedBoundingBox } from './boxes'
import * as constants from './constants'
import { dilate, ellipseKernel, erode } from './cv/morph'
import { minAreaRect } from './cv/rotated'
import type { RotatedRect } from './cv/types'
import { findPeaks } from './findPeaks'
import { Staff, StaffPoint } from './model'
import { npDiff, npMean, npStd, pyFloorDiv, pyRound } from './np'

export type Trace = (name: string, value: unknown) => void

/** Python range(start, stop) (step 1) as used for anchor zones / columns. */
export interface PyRange {
  start: number
  stop: number
}

/** Python int(x): truncation toward zero, never -0. */
function pyInt(x: number): number {
  return Math.trunc(x) + 0
}

/** Python range(start, stop, step) with step > 0 as an array. */
function pyRangeList(start: number, stop: number, step: number): number[] {
  const out: number[] = []
  for (let v = start; v < stop; v += step) out.push(v)
  return out
}

/** Remove small details. */
export function prepareStaffImage(img: GrayImage): GrayImage {
  const out = erode(img, ellipseKernel(5, 3))
  return dilate(out, ellipseKernel(9, 3))
}

export class StaffLineSegment {
  debugId: number
  staffFragments: RotatedBoundingBox[]
  minX: number
  maxX: number
  minY: number
  maxY: number
  /** box keys of the fragments (set(self.staff_fragments) under box-equality) */
  private keySet: Set<string> | null = null
  private hash: string | null = null

  constructor(debugId: number, staffFragments: RotatedBoundingBox[]) {
    this.debugId = debugId
    // sorted() is stable
    this.staffFragments = staffFragments.slice().sort((a, b) => cmpNum(a.box[0][0], b.box[0][0]))
    let minX = Infinity
    let maxX = -Infinity
    let minY = Infinity
    let maxY = -Infinity
    let first = true
    for (const line of staffFragments) {
      const a = line.center[0] - line.size[0] / 2
      const b = line.center[0] + line.size[0] / 2
      const c = line.center[1] - line.size[1] / 2
      const d = line.center[1] + line.size[1] / 2
      if (first || a < minX) minX = a
      if (first || b > maxX) maxX = b
      if (first || c < minY) minY = c
      if (first || d > maxY) maxY = d
      first = false
    }
    if (first) throw new Error('ValueError: min() iterable argument is empty')
    this.minX = minX
    this.maxX = maxX
    this.minY = minY
    this.maxY = maxY
  }

  /** Rebuild from already-computed fields (fragments are taken as already sorted). */
  static fromParts(p: {
    debugId: number
    staffFragments: RotatedBoundingBox[]
    minX: number
    maxX: number
    minY: number
    maxY: number
  }): StaffLineSegment {
    const s = Object.create(StaffLineSegment.prototype) as StaffLineSegment
    s.debugId = p.debugId
    s.staffFragments = p.staffFragments
    s.minX = p.minX
    s.maxX = p.maxX
    s.minY = p.minY
    s.maxY = p.maxY
    s.keySet = null
    s.hash = null
    return s
  }

  /** set(self.staff_fragments) as box keys */
  fragmentKeys(): Set<string> {
    if (this.keySet === null) this.keySet = new Set(this.staffFragments.map((f) => f.hashKey()))
    return this.keySet
  }

  merge(other: StaffLineSegment): StaffLineSegment {
    const staffLines = this.staffFragments.slice()
    const keys = new Set(staffLines.map((f) => f.hashKey()))
    for (const fragment of other.staffFragments) {
      const k = fragment.hashKey()
      if (!keys.has(k)) {
        staffLines.push(fragment)
        keys.add(k)
      }
    }
    return new StaffLineSegment(this.debugId, staffLines)
  }

  getAt(x: number): RotatedBoundingBox | null {
    const tolerance = constants.staffLineSegmentXTolerance
    for (const fragment of this.staffFragments) {
      if (
        x >= fragment.center[0] - fragment.size[0] / 2 - tolerance &&
        x <= fragment.center[0] + fragment.size[0] / 2 + tolerance
      ) {
        return fragment
      }
    }
    return null
  }

  isOverlapping(other: StaffLineSegment): boolean {
    for (const line of this.staffFragments) {
      for (const otherLine of other.staffFragments) {
        if (line.isOverlapping(otherLine)) return true
      }
    }
    return false
  }

  /** Python __hash__ stand-in: frozenset of fragments (sorted unique box keys). */
  hashKey(): string {
    if (this.hash === null) this.hash = Array.from(this.fragmentKeys()).sort().join('|')
    return this.hash
  }

  /** Python __eq__: frozenset(fragments) equality. */
  equals(other: unknown): boolean {
    if (!(other instanceof StaffLineSegment)) return false
    return this.hashKey() === other.hashKey()
  }
}

function cmpNum(a: number, b: number): number {
  return a < b ? -1 : a > b ? 1 : 0
}

/**
 * An anchor is what we call a reliable staff line. That is five parallel bar lines
 * which by their relation to other symbols make it likely that they belong to a staff.
 */
export class StaffAnchor {
  staffLines: StaffLineSegment[]
  unitSizes: number[]
  averageUnitSize: number
  symbol: RotatedBoundingBox
  maxY: number
  minY: number
  yRange: PyRange
  zone: PyRange

  constructor(staffLines: StaffLineSegment[], symbol: RotatedBoundingBox) {
    this.staffLines = staffLines
    const yPositions = staffLines
      .map((line) => line.staffFragments[0].getCenterExtrapolated(symbol.center[0]))
      .sort(cmpNum)
    const yDeltas: number[] = []
    for (let i = 1; i < yPositions.length; i++) yDeltas.push(Math.abs(yPositions[i] - yPositions[i - 1]))
    this.unitSizes = yDeltas
    this.averageUnitSize = yDeltas.length === 0 ? 0.0 : npMean(yDeltas)
    this.symbol = symbol
    let maxY = -Infinity
    let minY = Infinity
    let first = true
    for (const line of staffLines) {
      if (first || line.maxY > maxY) maxY = line.maxY
      if (first || line.minY < minY) minY = line.minY
      first = false
    }
    if (first) throw new Error('ValueError: max() iterable argument is empty')
    this.maxY = maxY
    this.minY = minY
    const maxNumberOfLedgerLines = 5
    this.yRange = { start: pyInt(Math.min(...yPositions)), stop: pyInt(Math.max(...yPositions)) }
    this.zone = {
      start: pyInt(this.minY - maxNumberOfLedgerLines * this.averageUnitSize),
      stop: pyInt(this.maxY + maxNumberOfLedgerLines * this.averageUnitSize),
    }
  }

  /** Rebuild from already-computed fields. */
  static fromParts(p: {
    staffLines: StaffLineSegment[]
    symbol: RotatedBoundingBox
    unitSizes: number[]
    averageUnitSize: number
    minY: number
    maxY: number
    yRange: PyRange
    zone: PyRange
  }): StaffAnchor {
    const a = Object.create(StaffAnchor.prototype) as StaffAnchor
    a.staffLines = p.staffLines
    a.symbol = p.symbol
    a.unitSizes = p.unitSizes
    a.averageUnitSize = p.averageUnitSize
    a.minY = p.minY
    a.maxY = p.maxY
    a.yRange = p.yRange
    a.zone = p.zone
    return a
  }
}

/** Concatenation (line order, then fragment order) of all fragment contours: flat [x0,y0,...]. */
export function getAllContours(lines: StaffLineSegment[]): Int32Array {
  let total = 0
  for (const line of lines) for (const f of line.staffFragments) total += f.contours.length
  const out = new Int32Array(total)
  let o = 0
  for (const line of lines) {
    for (const f of line.staffFragments) {
      out.set(f.contours, o)
      o += f.contours.length
    }
  }
  return out
}

/**
 * A raw staff is made of parts which we found on the image. It has gaps and segments start and
 * end differently on every staff line.
 */
export class RawStaff extends RotatedBoundingBox {
  staffId: number
  lines: StaffLineSegment[]
  anchors: StaffAnchor[]
  minX: number
  maxX: number
  minY: number
  maxY: number

  constructor(staffId: number, lines: StaffLineSegment[], anchors: StaffAnchor[], polygon?: Int32Array, box?: RotatedRect) {
    const contours = getAllContours(lines)
    super(box ?? minAreaRect(contours), contours, staffId, polygon)
    this.staffId = staffId
    this.lines = lines
    this.anchors = anchors
    this.minX = this.center[0] - this.size[0] / 2
    this.maxX = this.center[0] + this.size[0] / 2
    this.minY = this.center[1] - this.size[1] / 2
    this.maxY = this.center[1] + this.size[1] / 2
  }

  /**
   * Rebuild from already-computed fields. `box` is the (normalised) self.box of the Python object;
   * the constructor normalisation is idempotent for it.
   */
  static fromParts(p: {
    staffId: number
    lines: StaffLineSegment[]
    anchors: StaffAnchor[]
    box: RotatedRect
    polygon: Int32Array
  }): RawStaff {
    return new RawStaff(p.staffId, p.lines, p.anchors, p.polygon, p.box)
  }

  merge(other: RawStaff): RawStaff {
    const lines: StaffLineSegment[] = []
    for (let i = 0; i < this.lines.length; i++) {
      lines.push(other.lines[i].merge(this.lines[i]))
    }
    return new RawStaff(this.staffId, lines, this.anchors.concat(other.anchors))
  }
}

function isSubset(a: Set<string>, b: Set<string>): boolean {
  for (const k of a) if (!b.has(k)) return false
  return true
}

export function getStaffForAnchor(anchor: StaffAnchor, staffs: RawStaff[]): RawStaff | null {
  for (const staff of staffs) {
    for (let i = 0; i < anchor.staffLines.length; i++) {
      const lineRequirement = anchor.staffLines[i].fragmentKeys()
      if (isSubset(lineRequirement, staff.lines[i].fragmentKeys())) return staff
    }
  }
  return null
}

/**
 * First we build a list of all lines by combining fragments. Then we identify the lines
 * which go through the anchors and build a staff from them.
 */
export function findRawStaffsByConnectingLineFragments(
  anchors: StaffAnchor[],
  staffFragments: RotatedBoundingBox[],
): RawStaff[] {
  const staffs: RawStaff[] = []
  let staffId = 0
  for (const anchor of anchors) {
    const existingStaff = getStaffForAnchor(anchor, staffs)
    const fragments = staffFragments.filter(
      (fragment) => fragment.center[1] >= anchor.zone.start && fragment.center[1] <= anchor.zone.stop,
    )
    const connected = connectStaffLines(fragments, anchor.averageUnitSize)
    const staffLines: StaffLineSegment[] = []
    for (const anchorLine of anchor.staffLines) {
      const lineRequirement = anchorLine.fragmentKeys()
      const matchingAnchor = connected.filter((line) => isSubset(lineRequirement, line.fragmentKeys()))
      if (matchingAnchor.length === 1) staffLines.push(...matchingAnchor)
      else staffLines.push(anchorLine)
    }
    if (existingStaff !== null) {
      // list.remove: first element that is identical or equal (box equality)
      const idx = staffs.findIndex((s) => s === existingStaff || s.equals(existingStaff))
      if (idx < 0) throw new Error('ValueError: list.remove(x): x not in list')
      staffs.splice(idx, 1)
      staffs.push(existingStaff.merge(new RawStaff(staffId, staffLines, [anchor])))
    } else {
      staffs.push(new RawStaff(staffId, staffLines, [anchor]))
    }
    staffId += 1
  }
  return staffs
}

/** Sometimes we find the same staff twice, but fail to connect them. This function removes the duplicates. */
export function removeDuplicateStaffs(staffs: RawStaff[]): RawStaff[] {
  let result: RawStaff[] = []
  for (const staff of staffs) {
    const overlapping = result.filter((other) => staff.isOverlapping(other))
    if (overlapping.length === 0) {
      result.push(staff)
      continue
    }
    const staffDuplicates = 2
    if (overlapping.length >= staffDuplicates) continue
    if (overlapping[0].anchors.length < staff.anchors.length) {
      // `s != overlapping[0]` is a box inequality (may drop several)
      const first = overlapping[0]
      result = result.filter((s) => !s.equals(first))
      result.push(staff)
    }
  }
  return result
}

/**
 * Checks which fragments connect to each other (extrapolation is used to fill gaps)
 * and builds a list of StaffLineSegments.
 */
export function connectStaffLines(staffLines: RotatedBoundingBox[], unitSize: number): StaffLineSegment[] {
  // sorted(..., reverse=True) is stable: equal keys keep their original order
  const sortedByRightToLeft = staffLines.slice().sort((a, b) => cmpNum(b.bottomLeft[0], a.bottomLeft[0]))
  const result: RotatedBoundingBox[][] = []
  let activeLinesToCheck: RotatedBoundingBox[][] = []
  let lastCleanupAtX = 0
  while (sortedByRightToLeft.length > 0) {
    const currentStaffLine = sortedByRightToLeft.pop()!
    const x = currentStaffLine.bottomLeft[0]

    if (x - lastCleanupAtX > constants.maxLineGapSize(unitSize)) {
      activeLinesToCheck = activeLinesToCheck.filter(
        (item) => x - item[item.length - 1].bottomRight[0] < constants.maxLineGapSize(unitSize),
      )
      lastCleanupAtX = x
    }

    const isShort = currentStaffLine.box[1][0] < constants.isShortLine(unitSize)
    if (isShort) continue
    let connected = false
    for (const activeLine of activeLinesToCheck) {
      if (activeLine[activeLine.length - 1].isOverlappingExtrapolated(currentStaffLine, unitSize)) {
        activeLine.push(currentStaffLine)
        connected = true
      }
    }
    if (!connected) {
      const newList = [currentStaffLine]
      result.push(newList)
      activeLinesToCheck.push(newList)
    }
  }
  const resultTopToBottom = result.slice().sort((a, b) => cmpNum(a[0].box[0][1], b[0].box[0][1]))
  return resultTopToBottom.map((lines, i) => new StaffLineSegment(i, lines))
}

export function areLinesCrossing(lines: StaffLineSegment[]): boolean {
  for (let i = 0; i < lines.length; i++) {
    for (let j = i + 1; j < lines.length; j++) {
      if (lines[i].isOverlapping(lines[j])) return true
    }
  }
  return false
}

export function areLinesParallel(lines: StaffLineSegment[], unitSize: number): boolean {
  const allAngles: number[] = []
  const allFragments: RotatedBoundingBox[] = []
  for (const line of lines) {
    for (const fragment of line.staffFragments) {
      allAngles.push(fragment.angle)
      allFragments.push(fragment)
    }
  }
  if (allAngles.length === 0) return false
  const averageAngle = npMean(allAngles)
  for (const fragment of allFragments) {
    if (
      Math.abs(fragment.angle - averageAngle) > constants.maxAngleForLinesToBeParallel &&
      fragment.size[0] > constants.isShortConnectedLine(unitSize)
    ) {
      return false
    }
  }
  return true
}

export function beginsOrEndsOnOneStaffLine(
  line: RotatedBoundingBox,
  staffLines: StaffLineSegment[],
  unitSize: number,
): boolean {
  for (const staffLine of staffLines) {
    const fragment = staffLine.getAt(line.center[0])
    if (fragment === null) continue
    const staffY = fragment.getCenterExtrapolated(line.center[0])
    if (Math.abs(staffY - line.center[1]) < unitSize) return true
  }
  return false
}

/**
 * Finds staff anchors by looking for five parallel bar lines which go over or interrupt symbols
 * which are always on staffs (and never above or beyond them like notes can be).
 */
export function findStaffAnchors(
  staffLines: RotatedBoundingBox[],
  anchorSymbols: RotatedBoundingBox[],
  areClefs = false,
): StaffAnchor[] {
  const result: StaffAnchor[] = []

  for (const centerSymbol of anchorSymbols) {
    let adjacent: RotatedBoundingBox[]
    if (areClefs) {
      adjacent = [
        centerSymbol.moveToXHorizontalBy(-10),
        centerSymbol,
        centerSymbol.moveToXHorizontalBy(10),
        centerSymbol.moveToXHorizontalBy(30),
        centerSymbol.moveToXHorizontalBy(60),
        centerSymbol.moveToXHorizontalBy(80),
      ]
    } else {
      adjacent = [
        centerSymbol.moveToXHorizontalBy(-10),
        centerSymbol.moveToXHorizontalBy(-5),
        centerSymbol,
        centerSymbol.moveToXHorizontalBy(5),
        centerSymbol.moveToXHorizontalBy(10),
      ]
    }
    for (const symbol of adjacent) {
      const estimatedUnitSize = pyRound(symbol.size[1] / (constants.numberOfLinesOnAStaff - 1))
      const thickenedBarLine = symbol.makeBoxTaller(estimatedUnitSize)
      const overlappingStaffLines = staffLines.filter((line) => line.isIntersecting(thickenedBarLine))
      let connectedLines = connectStaffLines(overlappingStaffLines, estimatedUnitSize)
      if (connectedLines.length > constants.numberOfLinesOnAStaff) {
        connectedLines = connectedLines.filter(
          (line) => line.maxX - line.minX > constants.isShortConnectedLine(estimatedUnitSize),
        )
      }
      if (connectedLines.length !== constants.numberOfLinesOnAStaff) continue
      if (!areLinesParallel(connectedLines, estimatedUnitSize)) continue
      if (areLinesCrossing(connectedLines)) continue
      if (!areClefs && !beginsOrEndsOnOneStaffLine(symbol, connectedLines, estimatedUnitSize)) continue

      result.push(new StaffAnchor(connectedLines, symbol))
    }
  }
  return result
}

/** Port of the Python generator; `axisRange` is any iterable of x positions. */
export function* resampleStaffSegment(
  anchor: StaffAnchor,
  staff: RawStaff,
  axisRange: Iterable<number>,
): Generator<StaffPoint, void, undefined> {
  const x0 = anchor.symbol.center[0]
  const lineFragments = anchor.staffLines.map((line) => line.staffFragments[0])
  const centers = lineFragments.map((line) => line.getCenterExtrapolated(x0))
  // Dummy point at the anchor points
  let previousPoint = new StaffPoint(x0, centers, npMean(lineFragments.map((line) => line.angle)))
  for (const x of axisRange) {
    const lines = staff.lines.map((line) => line.getAt(x))
    const axisCenter: (number | null)[] = lines.map((line) => (line !== null ? line.getCenterExtrapolated(x) : null))
    const centerValues = axisCenter.filter((c): c is number => c !== null)
    const incomplete0 = axisCenter.every((c) => c === null)
    if (incomplete0) continue
    const deltas = npDiff(centerValues)
    const nonParallel = deltas.map((delta) => delta < 0.5 * anchor.averageUnitSize)
    for (let i = 0; i < nonParallel.length; i++) {
      if (nonParallel[i]) {
        // quirk: indices of deltas (positions in centerValues) are applied to axisCenter
        axisCenter[i] = null
        axisCenter[i + 1] = null
      }
    }

    for (let i = 0; i < previousPoint.y.length; i++) {
      const previousY = previousPoint.y[i]
      const centerValue = axisCenter[i]
      if (centerValue !== null && Math.abs(centerValue - previousY) > 0.5 * anchor.averageUnitSize) {
        axisCenter[i] = null
      }
    }

    let prevCenter = -1
    const n = axisCenter.length
    const order: number[] = []
    for (let i = 0; i < n; i++) order.push(i)
    for (let i = n - 1; i >= 0; i--) order.push(i)
    for (const i of order) {
      if (axisCenter[i] !== null) {
        prevCenter = i
      } else if (prevCenter >= 0) {
        const centerValue = axisCenter[prevCenter]
        if (centerValue !== null) {
          axisCenter[i] = centerValue + anchor.averageUnitSize * (i - prevCenter)
        }
      }
    }
    const incomplete = axisCenter.some((c) => c === null)
    if (incomplete) continue
    const angle = npMean(lines.filter((l): l is RotatedBoundingBox => l !== null).map((l) => l.angle))
    previousPoint = new StaffPoint(x, axisCenter.filter((c): c is number => c !== null), angle)
    yield previousPoint
  }
}

export function resampleStaff(staff: RawStaff): Staff {
  const anchorsLeftToRight = staff.anchors.slice().sort((a, b) => cmpNum(a.symbol.center[0], b.symbol.center[0]))
  const staffDensity = 10

  const roundToDensity = (x: number): number => pyRound(x / staffDensity) * staffDensity

  const start = pyFloorDiv(staff.minX, staffDensity) * staffDensity
  const stop = (pyFloorDiv(staff.maxX, staffDensity) + 1) * staffDensity

  const grid: StaffPoint[] = []
  let x = start
  for (let i = 0; i < anchorsLeftToRight.length; i++) {
    const anchor = anchorsLeftToRight[i]
    const toLeft = pyRangeList(roundToDensity(x), roundToDensity(anchor.symbol.center[0]), staffDensity)
    let toRight: number[]
    let toRightStop: number
    if (i < anchorsLeftToRight.length - 1) {
      toRightStop = pyInt((anchor.symbol.center[0] + anchorsLeftToRight[i + 1].symbol.center[0]) / 2)
      toRight = pyRangeList(pyInt(anchor.symbol.center[0]), toRightStop, staffDensity)
    } else {
      toRightStop = roundToDensity(stop)
      toRight = pyRangeList(roundToDensity(anchor.symbol.center[0]), toRightStop, staffDensity)
    }
    x = toRightStop
    const left = Array.from(resampleStaffSegment(anchor, staff, toLeft.slice().reverse()))
    grid.push(...left.reverse())
    grid.push(...resampleStaffSegment(anchor, staff, toRight))
  }

  return new Staff(grid)
}

/**
 * The RawStaffs might have gaps and segments start and end differently on every staff line.
 * This function resamples the staffs so for every point of the staff we know the y positions
 * of all staff lines.
 */
export function resampleStaffs(staffs: RawStaff[]): Staff[] {
  return staffs.map((staff) => resampleStaff(staff))
}

/** Removes staffs which are outside the page dimensions. imageShape = (h, w). */
export function filterEdgeOfVision(staffs: Staff[], imageShape: [number, number]): Staff[] {
  const staffWidths = staffs.map((s) => s.maxX - s.minX)
  const usualWidth = npMean(staffWidths)

  const result: Staff[] = []
  for (const staff of staffs) {
    const beyondBottom = staff.maxY >= imageShape[0]
    const beyondTop = staff.minY < 0
    if (beyondBottom || beyondTop) continue

    const staffWidth = staff.maxX - staff.minX
    const shorterThanUsual = staffWidth < usualWidth / 2
    const beyondLeft = staff.minX < 0.01 * imageShape[1]
    const beyondRight = staff.maxX > 0.99 * imageShape[1]

    if ((beyondLeft || beyondRight) && shorterThanUsual) continue

    result.push(staff)
  }
  return result
}

export function sortStaffsTopToBottom(staffs: Staff[]): Staff[] {
  return staffs.slice().sort((a, b) => cmpNum(a.minY, b.minY))
}

export function filterUnusualAnchors(anchors: StaffAnchor[]): StaffAnchor[] {
  if (anchors.length === 0) return anchors
  const unitSizes = anchors.map((a) => a.averageUnitSize)
  const averageUnitSize = npMean(unitSizes)
  const unitSizeDeviation = npStd(unitSizes)
  const result: StaffAnchor[] = []
  for (const anchor of anchors) {
    if (Math.abs(anchor.averageUnitSize - averageUnitSize) > 3 * unitSizeDeviation) continue
    result.push(anchor)
  }
  return result
}

export function initZone(clefAnchors: StaffAnchor[], imageShape: [number, number]): PyRange[] {
  const makeRange = (start: number, stop: number): PyRange => ({
    start: Math.max(pyInt(start), 0),
    stop: Math.min(pyInt(stop), imageShape[1]),
  })

  // We increase the range only right of the clef as it's the only place where we expect staff lines
  const marginRight = 10
  const ranges = clefAnchors
    .map((c) => makeRange(c.symbol.bottomLeft[0], c.symbol.topRight[0] + marginRight))
    .sort((a, b) => cmpNum(a.start, b.start))
  const result: PyRange[] = []
  for (let i = 0; i < ranges.length; i++) {
    const r = ranges[i]
    if (i === 0) {
      result.push(r)
    } else {
      const overlapsWithTheLast = r.start < result[result.length - 1].stop
      if (overlapsWithTheLast) result[result.length - 1] = { start: result[result.length - 1].start, stop: r.stop }
      else result.push(r)
    }
  }
  return result
}

/** Returns [valid_peaks, groups]; Python crashes with IndexError on an empty peak list. */
export function filterLinePeaks(
  peaks: number[],
  norm: ArrayLike<number>,
  maxGapRatio = 1.5,
): [boolean[], number[]] {
  const validPeaks: boolean[] = peaks.map(() => true)

  // Filter by height
  for (let idx = 0; idx < peaks.length; idx++) {
    const maxPeakHeight = 15
    if (norm[peaks[idx]] > maxPeakHeight) validPeaks[idx] = false
  }

  // Filter by x-axis
  const gaps: number[] = []
  for (let i = 1; i < peaks.length; i++) gaps.push(peaks[i] - peaks[i - 1])
  const count0 = Math.max(5, pyRound(peaks.length * 0.2))
  const approxUnit = npMean(gaps.slice().sort(cmpNum).slice(0, count0))
  const maxGap = approxUnit * maxGapRatio

  if (peaks.length === 0) throw new Error('IndexError: index 0 is out of bounds for axis 0 with size 0')
  const extPeaks = [peaks[0] - maxGap - 1].concat(peaks)
  const groups: number[] = []
  let group = -1
  for (let i = 1; i < extPeaks.length; i++) {
    if (extPeaks[i] - extPeaks[i - 1] > maxGap) group += 1
    groups.push(group)
  }

  groups.push(groups[groups.length - 1] + 1) // Append an invalid group for better handling edge case
  let curG = groups[0]
  let count = 1
  for (let idx = 1; idx < groups.length; idx++) {
    const g = groups[idx]
    if (g === curG) {
      count += 1
      continue
    }

    if (count < constants.numberOfLinesOnAStaff) {
      // Incomplete peaks. Also eliminates the top and bottom incomplete staff lines.
      for (let k = idx - count; k < idx; k++) validPeaks[k] = false
    } else if (count > constants.numberOfLinesOnAStaff) {
      const candPeaks = peaks.slice(idx - count, idx)
      const headPart = candPeaks.slice(0, constants.numberOfLinesOnAStaff)
      const tailPart = candPeaks.slice(-constants.numberOfLinesOnAStaff)
      // builtin sum(): sequential left-to-right from int 0
      let sumHead = 0
      for (const p of headPart) sumHead += norm[p]
      let sumTail = 0
      for (const p of tailPart) sumTail += norm[p]
      if (sumHead > sumTail) {
        for (let k = idx - count + constants.numberOfLinesOnAStaff; k < idx; k++) validPeaks[k] = false
      } else {
        for (let k = idx - count; k < idx - constants.numberOfLinesOnAStaff; k++) validPeaks[k] = false
      }
    }

    curG = g
    count = 1
  }
  return [validPeaks, groups.slice(0, groups.length - 1)]
}

/** `image` is the (already column-sliced) mask; rows are counted where value > 0. */
export function findHorizontalLines(image: GrayImage, unitSize: number, lineThreshold = 0.0): number[][] {
  const { width, height, data } = image
  // Split into zones horizontally and detects staff lines separately.
  const count = new Float64Array(height + 2) // uint16 counts, zero-padded at both ends (np.insert)
  for (let y = 0; y < height; y++) {
    let c = 0
    const row = y * width
    for (let x = 0; x < width; x++) if (data[row + x] > 0) c++
    count[y + 1] = c
  }

  const mean = npMean(count)
  const std = npStd(count)
  const normFull = new Float64Array(count.length)
  for (let i = 0; i < count.length; i++) normFull[i] = (count[i] - mean) / std
  const centers = findPeaks(normFull, { height: lineThreshold, distance: unitSize, prominence: 1 }).map((c) => c - 1)
  const norm = normFull.subarray(1, normFull.length - 1) // Remove prepend / append
  const [, groups] = filterLinePeaks(centers, norm)
  const groupedCenters = new Map<number, number[]>()
  for (let i = 0; i < centers.length; i++) {
    const groupNumber = groups[i]
    let g = groupedCenters.get(groupNumber)
    if (g === undefined) {
      g = []
      groupedCenters.set(groupNumber, g)
    }
    g.push(centers[i])
  }
  const completeGroups: number[][] = []
  for (const groupedCenter of groupedCenters.values()) {
    if (groupedCenter.length === constants.numberOfLinesOnAStaff) {
      completeGroups.push(groupedCenter.slice().sort(cmpNum))
    }
  }
  return completeGroups
}

/** image[:, zone]: the columns start..stop-1 (empty when stop <= start). */
function sliceColumns(image: GrayImage, zone: PyRange): GrayImage {
  const w = Math.max(0, zone.stop - zone.start)
  const out = new Uint8Array(image.height * w)
  for (let y = 0; y < image.height; y++) {
    const src = y * image.width + zone.start
    for (let x = 0; x < w; x++) out[y * w + x] = image.data[src + x]
  }
  return { data: out, width: w, height: image.height }
}

export function predictOtherAnchorsFromClefs(clefAnchors: StaffAnchor[], image: GrayImage): RotatedBoundingBox[] {
  if (clefAnchors.length === 0) return []
  const averageUnitSize = npMean(clefAnchors.map((a) => a.averageUnitSize))
  const anchorSymbols = clefAnchors.map((a) => a.symbol)
  const clefZones = initZone(clefAnchors, [image.height, image.width])
  const result: RotatedBoundingBox[] = []
  for (const zone of clefZones) {
    const verticalSlice = sliceColumns(image, zone)
    const linesGroups = findHorizontalLines(verticalSlice, averageUnitSize)
    for (const group of linesGroups) {
      const minY = Math.min(...group)
      const maxY = Math.max(...group)
      const centerY = (minY + maxY) / 2
      const centerX = zone.start + (zone.stop - zone.start) / 2
      const box: RotatedRect = [[pyInt(centerX), pyInt(centerY)], [zone.stop - zone.start, pyInt(maxY - minY)], 0]
      result.push(new RotatedBoundingBox(box, new Int32Array(0), 0))
    }
  }
  return result.filter((r) => !r.isOverlappingWithAny(anchorSymbols))
}

/**
 * Wide fragments (large x dimension) which are curved tend to be filtered by later steps.
 * We instead split them into smaller parts, so that the parts better approximate the different
 * angles of the curve.
 */
export function breakWideFragments(fragments: RotatedBoundingBox[], limit = 100): RotatedBoundingBox[] {
  const result: RotatedBoundingBox[] = []
  for (const fragment of fragments) {
    let remaining = fragment
    while (remaining.size[0] > limit) {
      const pts = remaining.contours
      const n = pts.length >> 1
      let minX = Infinity
      for (let i = 0; i < n; i++) if (pts[2 * i] < minX) minX = pts[2 * i]
      const left: number[] = []
      const right: number[] = []
      for (let i = 0; i < n; i++) (pts[2 * i] < minX + limit ? left : right).push(i)
      // stable sort by x
      left.sort((a, b) => cmpNum(pts[2 * a], pts[2 * b]))
      right.sort((a, b) => cmpNum(pts[2 * a], pts[2 * b]))
      if (left.length === 0 || right.length === 0) break
      // Make sure that the contours remain connected by adding the first point of the right side to the
      // left side and vice versa. (contours_left[-1] is, after the append, contours_right[0] itself.)
      left.push(right[0])
      right.push(left[left.length - 1])
      const toPoints = (idx: number[]): Int32Array => {
        const o = new Int32Array(idx.length * 2)
        for (let k = 0; k < idx.length; k++) {
          o[2 * k] = pts[2 * idx[k]]
          o[2 * k + 1] = pts[2 * idx[k] + 1]
        }
        return o
      }
      result.push(createRotatedBoundingBox(toPoints(left), remaining.debugId))
      remaining = createRotatedBoundingBox(toPoints(right), remaining.debugId)
    }
    result.push(remaining)
  }
  return result
}

/** Detect staffs on the image. Staffs can be warped, have gaps and can be interrupted by symbols. */
export function detectStaff(
  image: GrayImage,
  staffFragments: RotatedBoundingBox[],
  clefsKeys: RotatedBoundingBox[],
  likelyBarOrRestsLines: RotatedBoundingBox[],
  trace?: Trace,
): Staff[] {
  const anchorsClefs = findStaffAnchors(staffFragments, clefsKeys, true)
  trace?.('anchors_clefs', anchorsClefs)

  const possibleOtherClefs = predictOtherAnchorsFromClefs(anchorsClefs, image)
  trace?.('possible_other_clefs', possibleOtherClefs)
  const anchorsOtherClefs = findStaffAnchors(staffFragments, possibleOtherClefs, true)
  trace?.('anchors_other_clefs', anchorsOtherClefs)

  const anchorsBars = findStaffAnchors(staffFragments, likelyBarOrRestsLines, false)
  trace?.('anchors_bars', anchorsBars)

  const staffAnchors = filterUnusualAnchors(anchorsClefs.concat(anchorsOtherClefs, anchorsBars))
  trace?.('anchors_filtered', staffAnchors)

  const rawStaffsWithPossibleDuplicates = findRawStaffsByConnectingLineFragments(staffAnchors, staffFragments)
  trace?.('raw_staffs_with_duplicates', rawStaffsWithPossibleDuplicates)
  const rawStaffs = removeDuplicateStaffs(rawStaffsWithPossibleDuplicates)
  trace?.('raw_staffs', rawStaffs)

  let staffs = resampleStaffs(rawStaffs)
  trace?.('resampled', staffs)

  staffs = filterEdgeOfVision(staffs, [image.height, image.width])
  trace?.('edge_filtered', staffs)

  staffs = sortStaffsTopToBottom(staffs)
  trace?.('sorted', staffs)
  return staffs
}

