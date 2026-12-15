/**
 * Adapter between stage (b) and stage (c) of the homr TS port: the detected
 * `MultiStaff`/`Staff` objects (detect/model.ts) -> the plain data stage (c)
 * reads (`MultiStaffData`/`StaffData`, staff/types.ts).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/model.py (MultiStaff, Staff, StaffPoint) — the attributes
 * homr/staff_parsing.py reads from detect_staffs_in_image's result.
 *
 * Values are copied unchanged (float64, no rounding); `MultiStaff` already
 * keeps its staffs sorted by min_y (its constructor sorts, like homr's).
 * Grid point arrays are copied so stage (c) can never alias stage (b) state.
 */
import type { MultiStaff, Staff } from './detect/model'
import type { MultiStaffData, StaffData } from './staff/types'

export function staffToData(staff: Staff): StaffData {
  return {
    grid: staff.grid.map((p) => ({ x: p.x, y: p.y.slice() })),
    minX: staff.minX,
    maxX: staff.maxX,
    minY: staff.minY,
    maxY: staff.maxY,
    averageUnitSize: staff.averageUnitSize,
    isGrandstaff: staff.isGrandstaff,
  }
}

export function multiStaffsToData(multiStaffs: readonly MultiStaff[]): MultiStaffData[] {
  return multiStaffs.map((ms) => ({ staffs: ms.staffs.map(staffToData) }))
}
