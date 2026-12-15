/**
 * Vertical extents of already detected staffs.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/staff_regions.py (get_center_min_max_y, StaffRegions).
 *
 * Parity notes: comparisons are strict (`<` / `>`) as in Python; the "no staff" sentinels are
 * 0 (above) and 1e12 (below).
 */
import type { MultiStaff, Staff } from './model'

export function getCenterMinMaxY(staff: Staff): [number, number] {
  return [staff.minY, staff.maxY]
}

export class StaffRegions {
  centers: [number, number][]

  constructor(staffs: MultiStaff[]) {
    this.centers = []
    for (const ms of staffs) for (const s of ms.staffs) this.centers.push(getCenterMinMaxY(s))
  }

  getStartOfClosestStaffAbove(y: number): number {
    const staffsAbove = this.centers.filter((c) => c[0] < y).map((c) => c[1])
    if (staffsAbove.length === 0) return 0
    return staffsAbove.reduce((m, v) => (v > m ? v : m))
  }

  getStartOfClosestStaffBelow(y: number): number {
    const staffsBelow = this.centers.filter((c) => c[1] > y).map((c) => c[0])
    if (staffsBelow.length === 0) return 1e12 // should be larger than the height of every reasonable image
    return staffsBelow.reduce((m, v) => (v < m ? v : m))
  }
}
