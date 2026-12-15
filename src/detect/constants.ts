/**
 * Numeric constants and tolerance helpers of homr's staff detection.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/constants.py (all of it).
 *
 * Parity notes:
 *  - `int(round(x))` is Python's round-half-to-even (pyRound).
 *  - Python function names map mechanically to camelCase
 *    (tolerance_for_staff_line_detection -> toleranceForStaffLineDetection); module-level
 *    variables likewise (number_of_lines_on_a_staff -> numberOfLinesOnAStaff);
 *    NOTEHEAD_SIZE_RATIO keeps its upper-case name.
 */
import { pyRound } from './np'

export const numberOfLinesOnAStaff = 5

export const maxNumberOfLedgerLines = 4

export function toleranceForStaffLineDetection(unitSize: number): number {
  return unitSize / 3
}

export function maxLineGapSize(unitSize: number): number {
  return 5 * unitSize
}

export function isShortLine(unitSize: number): number {
  return unitSize / 5
}

export function isShortConnectedLine(unitSize: number): number {
  return 2 * unitSize
}

export function minHeightForBraceRough(unitSize: number): number {
  return 2 * unitSize
}

export function maxWidthForBraceRough(unitSize: number): number {
  return 3 * unitSize
}

export function minHeightForBrace(unitSize: number): number {
  return 4 * unitSize
}

export function toleranceForTouchingClefs(unitSize: number): number {
  return pyRound(unitSize * 2)
}

export function toleranceForStaffAtAnyPoint(unitSize: number): number {
  void unitSize
  return 0
}

export function toleranceNoteGrouping(unitSize: number): number {
  return 1 * unitSize
}

export function barLineMaxWidth(unitSize: number): number {
  return 2 * unitSize
}

export function barLineMinHeight(unitSize: number): number {
  return 3 * unitSize
}

export function blackSpotRemovalThreshold(unitSize: number): number {
  return 2 * unitSize
}

export const staffLineSegmentXTolerance = 10

// We don't have to worried about mis-detections,
// because if not all staffs group the same way then we break the staffs up again
export const minimumConnectionsToFormCombinedStaff = 1

export const durationOfQuarter = 16

export const imageNoiseLimit = 50

export const staffPositionTolerance = 50

export const maxAngleForLinesToBeParallel = 10

export const NOTEHEAD_SIZE_RATIO = 1.285714 // width/height
