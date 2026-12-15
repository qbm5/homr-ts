/**
 * Bar line candidate image preparation and size filtering.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/bar_line_detection.py (prepare_bar_line_image, detect_bar_lines).
 *
 * Parity-relevant behaviours reproduced:
 *  - prepare_bar_line_image: cv2.dilate with np.ones((5, 3), uint8), i.e. a kernel 3 wide and 5 tall
 *    (rows x cols in numpy), default anchor (centre), iterations = 1, out-of-image pixels ignored.
 *  - detect_bar_lines: keeps candidates with size[1] >= 3*unit and size[0] <= 2*unit (strict
 *    comparisons exactly as in Python: `<` min height drops, `>` max width drops), order preserved.
 */
import type { GrayImage } from '../pre/types'
import type { RotatedBoundingBox } from './boxes'
import * as constants from './constants'
import { dilate, rectKernel } from './cv/morph'

export function prepareBarLineImage(image: GrayImage): GrayImage {
  return dilate(image, rectKernel(3, 5))
}

/** Filters the bar line candidates based on their size. */
export function detectBarLines(barLines: readonly RotatedBoundingBox[], unitSize: number): RotatedBoundingBox[] {
  const result: RotatedBoundingBox[] = []
  for (const barLine of barLines) {
    if (barLine.size[1] < constants.barLineMinHeight(unitSize)) continue
    if (barLine.size[0] > constants.barLineMaxWidth(unitSize)) continue
    result.push(barLine)
  }
  return result
}
