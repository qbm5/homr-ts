/**
 * Input/output types for stage (c) of the homr TS port:
 * detected staffs + page image -> per-staff token streams (ScorePageInput).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/model.py (MultiStaff, Staff, StaffPoint),
 * homr/staff_parsing.py (parse_staffs).
 *
 * The input is plain data so stage (b) can be adapted to it at integration.
 * Every field below is an attribute stage (c) reads from homr's objects; it
 * lists nothing more. Floats must be passed at full float64 precision.
 */
import type { GrayImage } from '../pre/types'
import type { ScorePageInput } from '../score'

/** homr.model.StaffPoint (only the attributes stage (c) reads). */
export interface StaffPointData {
  /** `StaffPoint.x` */
  x: number
  /**
   * `StaffPoint.y`: the staff-line y positions at x (5, or 10 for a merged
   * grand staff), ascending. `StaffPoint.average_unit_size` is derived from
   * it (`np.mean(np.diff(y))`), see `staffPointUnitSize`.
   * (`StaffPoint.angle` is carried through `transform_coordinates` but never
   * read by stage (c), so it is not part of this interface.)
   */
  y: number[]
}

/** homr.model.Staff (only the attributes stage (c) reads). */
export interface StaffData {
  /** `Staff.grid`, in homr's order (ascending x). Read by `transform_coordinates` and `get_at`. */
  grid: StaffPointData[]
  /** `Staff.min_x` (= grid[0].x). Read by `_calculate_region`, `_is_close_to_image_top_or_bottom`. */
  minX: number
  /** `Staff.max_x` (= grid[-1].x). Read by `_calculate_region`, `_is_close_to_image_top_or_bottom`. */
  maxX: number
  /** `Staff.min_y` (min over all grid y). Read by `_calculate_region`, `StaffRegions`, system sorting. */
  minY: number
  /** `Staff.max_y` (max over all grid y). Read by `_calculate_region`, `StaffRegions`. */
  maxY: number
  /** `Staff.average_unit_size` (np.median of the points' unit sizes). Read by `_calculate_region`. */
  averageUnitSize: number
  /** `Staff.is_grandstaff`. Carried through `transform_coordinates`, read by `predict_best`. */
  isGrandstaff: boolean
}

/** homr.model.MultiStaff (only `staffs` is read; `connections` is dropped by `break_apart`). */
export interface MultiStaffData {
  /** `MultiStaff.staffs`, already sorted by `min_y` (homr's constructor sorts them). */
  staffs: StaffData[]
}

/** What stage (c) consumes. */
export interface StaffStageInput {
  /** `multi_staffs` as passed to `parse_staffs` (the output of stage b). */
  multiStaffs: MultiStaffData[]
  /**
   * The `image` argument of `parse_staffs`: `InputPredictions.preprocessed`
   * from stage (a) (the CLAHE grayscale page at segmentation size).
   */
  image: GrayImage
  /** homr's `selected_staff`; the sidecar uses -1 (all staffs). Default -1. */
  selectedStaff?: number
}

/** cv::Rect (integer x, y, width, height). */
export interface CvRect {
  x: number
  y: number
  width: number
  height: number
}

/** [rhythm, pitch, lift, articulation, position] vocabulary indices of one decoder step. */
export type TokenTuple = [number, number, number, number, number]

/** Per-staff diagnostics (one per transformer call, in homr's call order). */
export interface StaffDiagnostics {
  /** homr's running staff index `i` (voice-major). */
  index: number
  voice: number
  system: number
  /** Width/height of the dewarped, cropped staff image before it is put on the canvas. */
  staffImageWidth: number
  staffImageHeight: number
  /** Width/height of the array handed to the encoder (always 1280 x 256). */
  inputWidth: number
  inputHeight: number
  /** False when homr's dewarp would have thrown and fell back to the identity. */
  dewarped: boolean
  /** Decoder session runs (incl. the EOS step). */
  steps: number
  /** Symbols returned (non-EOS steps). */
  symbols: number
  eos: boolean
  prepareMs: number
  encoderMs: number
  decoderMs: number
}

/** What stage (c) produces: the input of `scoreToMusicXml` plus diagnostics. */
export interface StaffStageResult {
  page: ScorePageInput
  staffs: StaffDiagnostics[]
}
