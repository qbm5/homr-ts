/**
 * Shared geometry types for the homr stage-(b) OpenCV primitive ports.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission, and from
 * OpenCV 5.0.0 (Apache-2.0) data layouts.
 *
 * Conventions:
 *  - A point list (OpenCV contour, (N,1,2) int32 in numpy) is a flat
 *    Int32Array [x0, y0, x1, y1, ...].
 *  - A RotatedRect mirrors the Python tuple ((cx, cy), (w, h), angle) exactly.
 *    Values are JS doubles; OpenCV functions that take a RotatedRect round each
 *    component to float32 first (Math.fround), exactly like the cv2 Python
 *    binding converting a tuple to cv::RotatedRect.
 */

export type Points = Int32Array

export type RotatedRect = [[number, number], [number, number], number]

/** cv2.INTERSECT_NONE / PARTIAL / FULL */
export const INTERSECT_NONE = 0
export const INTERSECT_PARTIAL = 1
export const INTERSECT_FULL = 2
export type IntersectType = 0 | 1 | 2

export function rect(cx: number, cy: number, w: number, h: number, angle: number): RotatedRect {
  return [[cx, cy], [w, h], angle]
}
