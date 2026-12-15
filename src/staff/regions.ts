/**
 * System-count normalisation and staff regions.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/staff_parsing.py (_ensure_same_number_of_staffs,
 * _is_close_to_image_top_or_bottom, _calculate_region), homr/staff_regions.py,
 * homr/model.py (MultiStaff.break_apart).
 */
import type { MultiStaffData, StaffData } from './types'

export type EnsureBranch = 'same' | 'dropFirst' | 'dropLast' | 'breakApart'

function haveAllTheSameNumberOfStaffs(staffs: MultiStaffData[]): boolean {
  for (const s of staffs) if (s.staffs.length !== staffs[0].staffs.length) return false
  return true
}

/** Quirk kept: min_x / max_x are compared against image.shape[0] (the height). */
function isCloseToImageTopOrBottom(staff: MultiStaffData, imageHeight: number): boolean {
  const tolerance = 50.0
  let m = Infinity
  for (const s of staff.staffs) m = Math.min(m, Math.min(s.minX, imageHeight - s.maxX))
  return m < tolerance
}

export function ensureSameNumberOfStaffs(
  staffs: MultiStaffData[],
  imageHeight: number,
): { multiStaffs: MultiStaffData[]; branch: EnsureBranch } {
  if (haveAllTheSameNumberOfStaffs(staffs)) return { multiStaffs: staffs, branch: 'same' }
  if (staffs.length > 2) {
    if (isCloseToImageTopOrBottom(staffs[0], imageHeight) && haveAllTheSameNumberOfStaffs(staffs.slice(1))) {
      return { multiStaffs: staffs.slice(1), branch: 'dropFirst' }
    }
    if (
      isCloseToImageTopOrBottom(staffs[staffs.length - 1], imageHeight) &&
      haveAllTheSameNumberOfStaffs(staffs.slice(0, -1))
    ) {
      return { multiStaffs: staffs.slice(0, -1), branch: 'dropLast' }
    }
  }
  const result: MultiStaffData[] = []
  for (const ms of staffs) for (const s of ms.staffs) result.push({ staffs: [s] })
  // Array.prototype.sort is stable (ES2019), like Python's sorted.
  result.sort((a, b) => a.staffs[0].minY - b.staffs[0].minY)
  return { multiStaffs: result, branch: 'breakApart' }
}

/** homr.staff_regions.StaffRegions */
export class StaffRegions {
  centers: [number, number][]

  constructor(staffs: MultiStaffData[]) {
    this.centers = []
    for (const ms of staffs) for (const s of ms.staffs) this.centers.push([s.minY, s.maxY])
  }

  getStartOfClosestStaffAbove(y: number): number {
    let best: number | null = null
    for (const c of this.centers) {
      if (c[0] < y && (best === null || c[1] > best)) best = c[1]
    }
    return best === null ? 0 : best
  }

  getStartOfClosestStaffBelow(y: number): number {
    let best: number | null = null
    for (const c of this.centers) {
      if (c[1] > y && (best === null || c[0] < best)) best = c[0]
    }
    return best === null ? 1e12 : best
  }
}

/** staff_parsing._calculate_region -> [x_min, y_min, x_max, y_max] (int()-truncated). */
export function calculateRegion(staff: StaffData, regions: StaffRegions): [number, number, number, number] {
  const u = staff.averageUnitSize
  const xMin = staff.minX - 2 * u
  const xMax = staff.maxX + 2 * u
  const yMin = Math.max(staff.minY - 4 * u, regions.getStartOfClosestStaffAbove(staff.minY))
  const yMax = Math.min(staff.maxY + 4 * u, regions.getStartOfClosestStaffBelow(staff.maxY))
  return [Math.trunc(xMin), Math.trunc(yMin), Math.trunc(xMax), Math.trunc(yMax)]
}
