/**
 * Staff / StaffPoint arithmetic of homr's stage (c): unit size, grid -> Staff
 * summary, `Staff.get_at` and the coordinate transform used by `_dewarp_staff`.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/model.py (StaffPoint, Staff), homr/staff_parsing.py
 * (_dewarp_staff), homr/constants.py (staff_position_tolerance).
 */
import { npDiff, npMean, npMedian } from './numpyMath'
import type { StaffData, StaffPointData } from './types'

/** constants.staff_position_tolerance */
export const STAFF_POSITION_TOLERANCE = 50

/** StaffPoint.average_unit_size = np.mean(np.diff(y)). */
export function staffPointUnitSize(y: number[]): number {
  return npMean(npDiff(y))
}

/** homr Staff.__init__ summary (is_grandstaff passed in; grid kept as is). */
export function staffFromGrid(grid: StaffPointData[], isGrandstaff: boolean): StaffData {
  let minY = Infinity
  let maxY = -Infinity
  for (const p of grid) {
    for (const v of p.y) {
      if (v < minY) minY = v
      if (v > maxY) maxY = v
    }
  }
  return {
    grid,
    minX: grid[0].x,
    maxX: grid[grid.length - 1].x,
    minY,
    maxY,
    averageUnitSize: npMedian(grid.map((p) => staffPointUnitSize(p.y))),
    isGrandstaff,
  }
}

/** Staff.get_at: first point minimising |p.x - x|; null beyond the tolerance. */
export function getAt(staff: StaffData, x: number): StaffPointData | null {
  let best: StaffPointData | null = null
  let bestD = Infinity
  for (const p of staff.grid) {
    const d = Math.abs(p.x - x)
    if (best === null || d < bestD) {
      best = p
      bestD = d
    }
  }
  if (best === null) throw new Error('getAt: empty grid')
  if (Math.abs(best.x - x) > STAFF_POSITION_TOLERANCE) return null
  return best
}

/**
 * staff_parsing._dewarp_staff(staff, None, offset, scaling): each (x, y) maps to
 * ((x - offset[0]) * scaling, (y - offset[1]) * scaling); the new point x is the
 * numpy mean of the transformed x's.
 */
export function transformStaff(
  staff: StaffData,
  offset: readonly [number, number],
  scaling: number,
): StaffData {
  const grid: StaffPointData[] = staff.grid.map((p) => {
    const xs: number[] = []
    const ys: number[] = []
    for (const yv of p.y) {
      xs.push((p.x - offset[0]) * scaling)
      ys.push((yv - offset[1]) * scaling)
    }
    return { x: npMean(xs), y: ys }
  })
  return staffFromGrid(grid, staff.isGrandstaff)
}
