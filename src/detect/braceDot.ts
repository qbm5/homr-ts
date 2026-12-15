/**
 * Brace / bracket / grand staff line detection (connections between neighbouring staffs).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/brace_dot_detection.py (prepare_brace_dot_image, _filter_for_tall_elements,
 * _get_connections_between_staffs_at_bar_lines / _at_clefs / _at_lines, _get_connections_between_staffs,
 * _merge_multi_staff_if_they_share_a_staff, _create_grandstaffs, find_braces_brackets_and_grand_staff_lines).
 * Not ported: the Debug parameter.
 *
 * Parity-relevant behaviours reproduced:
 *  - prepare_brace_dot_image: saturating uint8 subtract, erode with a MORPH_ELLIPSE (1, 5) element,
 *    dilate with a MORPH_ELLIPSE (5, 35) element (width, height).
 *  - _filter_for_tall_elements: Python min() over staffs keeps the FIRST minimum of y_distance_to.
 *  - _merge_multi_staff_if_they_share_a_staff: staff sets intersect by IDENTITY of Staff objects; the
 *    merged entry is removed from `result` (identity, MultiStaff has no __eq__) and the merge appended at
 *    the end (so the order changes), then the loop breaks.
 *  - Bar-line / clef connection finders are ported although stage (b) only ever adds Notes to staffs.
 */
import type { GrayImage, Mask } from '../pre/types'
import type { RotatedBoundingBox } from './boxes'
import * as constants from './constants'
import { dilate, ellipseKernel, erode, subtractSat } from './cv/morph'
import { MultiStaff, type Staff } from './model'

export type Trace = (name: string, value: unknown) => void

export function prepareBraceDotImage(symbols: Mask, staff: Mask): GrayImage {
  const braceDot = subtractSat(symbols, staff)
  // Remove horizontal lines and make elements larger.
  const out = erode(braceDot, ellipseKernel(1, 5))
  return dilate(out, ellipseKernel(5, 35))
}

/**
 * We filter elements in two steps:
 * 1. Use a rough unit size estimate to reduce the data size
 * 2. Find the closest staff and take its unit size to take warping into account
 */
export function filterForTallElements(braceDot: readonly RotatedBoundingBox[], staffs: readonly Staff[]): RotatedBoundingBox[] {
  const roughUnitSize = staffs[0].averageUnitSize
  const larger = braceDot.filter(
    (symbol) =>
      symbol.size[1] > constants.minHeightForBraceRough(roughUnitSize) &&
      symbol.size[0] < constants.maxWidthForBraceRough(roughUnitSize),
  )
  const result: RotatedBoundingBox[] = []
  for (const symbol of larger) {
    let closest = staffs[0]
    let best = closest.yDistanceTo(symbol.center)
    for (let i = 1; i < staffs.length; i++) {
      const d = staffs[i].yDistanceTo(symbol.center)
      if (d < best) {
        best = d
        closest = staffs[i]
      }
    }
    const unitSize = closest.averageUnitSize
    if (symbol.size[1] > constants.minHeightForBrace(unitSize)) result.push(symbol)
  }
  return result
}

export function getConnectionsBetweenStaffsAtBarLines(
  staff1: Staff,
  staff2: Staff,
  braceDot: readonly RotatedBoundingBox[],
): RotatedBoundingBox[] {
  const barLines1 = staff1.getBarLines()
  const barLines2 = staff2.getBarLines()
  const result: RotatedBoundingBox[] = []
  for (const symbol of braceDot) {
    const thicker = symbol.makeBoxThicker(30)
    const o1 = barLines1.filter((line) => thicker.isOverlapping(line.box))
    const o2 = barLines2.filter((line) => thicker.isOverlapping(line.box))
    if (o1.length >= 1 && o2.length >= 1) result.push(symbol)
  }
  return result
}

export function getConnectionsBetweenStaffsAtClefs(
  staff1: Staff,
  staff2: Staff,
  braceDot: readonly RotatedBoundingBox[],
): RotatedBoundingBox[] {
  const clefs1 = staff1.getClefs()
  const clefs2 = staff2.getClefs()
  const result: RotatedBoundingBox[] = []
  for (const symbol of braceDot) {
    const thicker = symbol.makeBoxThicker(constants.toleranceForStaffAtAnyPoint(staff1.averageUnitSize))
    const o1 = clefs1.filter((clef) => thicker.isOverlapping(clef.box))
    const o2 = clefs2.filter((clef) => thicker.isOverlapping(clef.box))
    if (o1.length >= 1 && o2.length >= 1) result.push(symbol)
  }
  return result
}

export function getConnectionsBetweenStaffsAtLines(
  staff1: Staff,
  staff2: Staff,
  braceDot: readonly RotatedBoundingBox[],
): RotatedBoundingBox[] {
  const result: RotatedBoundingBox[] = []
  for (const symbol of braceDot) {
    const thicker = symbol.makeBoxThicker(constants.toleranceForTouchingClefs(staff1.averageUnitSize))
    const point1 = staff1.getAt(symbol.center[0])
    const point2 = staff2.getAt(symbol.center[0])
    if (point1 === null || point2 === null) continue
    if (thicker.isOverlapping(point1.toBoundingBox()) && thicker.isOverlapping(point2.toBoundingBox())) {
      result.push(symbol)
    }
  }
  return result
}

export function getConnectionsBetweenStaffs(
  staff1: Staff,
  staff2: Staff,
  braceDot: readonly RotatedBoundingBox[],
): RotatedBoundingBox[] {
  const result: RotatedBoundingBox[] = []
  result.push(...getConnectionsBetweenStaffsAtBarLines(staff1, staff2, braceDot))
  result.push(...getConnectionsBetweenStaffsAtClefs(staff1, staff2, braceDot))
  result.push(...getConnectionsBetweenStaffsAtLines(staff1, staff2, braceDot))
  return result
}

/** If two MultiStaff objects share a staff, merge them into one MultiStaff object. */
export function mergeMultiStaffIfTheyShareAStaff(staffs: readonly MultiStaff[]): MultiStaff[] {
  const result: MultiStaff[] = []
  for (const staff of staffs) {
    let anyMerged = false
    for (const existing of result) {
      const shared = staff.staffs.some((s) => existing.staffs.includes(s))
      if (shared) {
        result.splice(result.indexOf(existing), 1)
        result.push(existing.merge(staff))
        anyMerged = true
        break
      }
    }
    if (!anyMerged) result.push(staff)
  }
  return result
}

export function createGrandstaffs(staffs: MultiStaff[]): MultiStaff[] {
  if (staffs.length === 0) return staffs
  return staffs.map((s) => s.createGrandstaffs())
}

/** Connect staffs from multiple voices or grand staffs by searching for brackets and grand staffs. */
export function findBracesBracketsAndGrandStaffLines(
  staffs: readonly Staff[],
  braceDotIn: readonly RotatedBoundingBox[],
  trace?: Trace,
): MultiStaff[] {
  const braceDot = filterForTallElements(braceDotIn, staffs)
  trace?.('brace_dot_tall', braceDot)
  const result: MultiStaff[] = []
  for (let i = 0; i < staffs.length; i++) {
    const staff = staffs[i]
    const neighbors: Staff[] = []
    if (i > 0) neighbors.push(staffs[i - 1])
    if (i < staffs.length - 1) neighbors.push(staffs[i + 1])
    let anyConnectedNeighbor = false
    for (const neighbor of neighbors) {
      const connections = getConnectionsBetweenStaffs(staff, neighbor, braceDot)
      if (connections.length >= constants.minimumConnectionsToFormCombinedStaff) {
        result.push(new MultiStaff([staff, neighbor], connections))
        anyConnectedNeighbor = true
      }
    }
    if (!anyConnectedNeighbor) result.push(new MultiStaff([staff], []))
  }
  const merged = mergeMultiStaffIfTheyShareAStaff(result)
  trace?.('multi_staffs_merged', merged)
  return createGrandstaffs(merged)
}
