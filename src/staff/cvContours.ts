/**
 * Bounding rectangles of cv2.findContours(binary, RETR_TREE, CHAIN_APPROX_SIMPLE).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission:
 * homr/staff_parsing.py (remove_black_contours_at_edges_of_image).
 * Behaviour reference: OpenCV 5.0.0 modules/imgproc/src/contours_new.cpp,
 * contours_common.* (Apache-2.0). This is NOT a port of the border tracer: the
 * multiset of contour bounding rects is computed from connected components,
 *   - one outer contour per 8-connected foreground component -> its bbox;
 *   - one hole contour per 4-connected background component that does not
 *     reach the image border -> hole bbox grown by 1 px on every side
 *     (the hole contour runs over the foreground pixels around the hole);
 * and checked against cv2 on randomized fixtures (see tests/homr-staff-contours.spec.ts).
 *
 * Order: the result is sorted by (y, x, width, height), NOT OpenCV's order.
 */
import type { GrayImage } from '../pre/types'
import type { CvRect } from './types'

export function cvContourBoundingRects(binary: GrayImage): CvRect[] {
  const { width: w, height: h, data } = binary
  const n = w * h
  const seen = new Uint8Array(n)
  const stack = new Int32Array(n > 0 ? n : 1)
  const out: CvRect[] = []

  // Flood fill from `start` over pixels with (data != 0) === fg.
  // conn8 for foreground, 4-connectivity for background. Returns bbox + border flag.
  const fill = (start: number, fg: boolean, conn8: boolean) => {
    let sp = 0
    stack[sp++] = start
    seen[start] = 1
    let minX = w
    let minY = h
    let maxX = -1
    let maxY = -1
    while (sp > 0) {
      const p = stack[--sp]
      const y = (p / w) | 0
      const x = p - y * w
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
      const y0 = conn8 ? (y > 0 ? y - 1 : 0) : y
      const y1 = conn8 ? (y < h - 1 ? y + 1 : h - 1) : y
      const x0 = conn8 ? (x > 0 ? x - 1 : 0) : x
      const x1 = conn8 ? (x < w - 1 ? x + 1 : w - 1) : x
      if (conn8) {
        for (let yy = y0; yy <= y1; yy++) {
          const row = yy * w
          for (let xx = x0; xx <= x1; xx++) {
            const q = row + xx
            if (!seen[q] && (data[q] !== 0) === fg) {
              seen[q] = 1
              stack[sp++] = q
            }
          }
        }
      } else {
        if (x > 0) {
          const q = p - 1
          if (!seen[q] && (data[q] !== 0) === fg) {
            seen[q] = 1
            stack[sp++] = q
          }
        }
        if (x < w - 1) {
          const q = p + 1
          if (!seen[q] && (data[q] !== 0) === fg) {
            seen[q] = 1
            stack[sp++] = q
          }
        }
        if (y > 0) {
          const q = p - w
          if (!seen[q] && (data[q] !== 0) === fg) {
            seen[q] = 1
            stack[sp++] = q
          }
        }
        if (y < h - 1) {
          const q = p + w
          if (!seen[q] && (data[q] !== 0) === fg) {
            seen[q] = 1
            stack[sp++] = q
          }
        }
      }
    }
    return { minX, minY, maxX, maxY }
  }

  // Pass 1: foreground components (8-connected).
  for (let p = 0; p < n; p++) {
    if (data[p] !== 0 && !seen[p]) {
      const b = fill(p, true, true)
      out.push({ x: b.minX, y: b.minY, width: b.maxX - b.minX + 1, height: b.maxY - b.minY + 1 })
    }
  }
  // Pass 2: background components. First flood everything connected to the border (outside).
  const seenFg = seen // foreground already marked; background still 0
  for (let x = 0; x < w; x++) {
    if (data[x] === 0 && !seenFg[x]) fill(x, false, false)
    const q = (h - 1) * w + x
    if (data[q] === 0 && !seenFg[q]) fill(q, false, false)
  }
  for (let y = 0; y < h; y++) {
    const a = y * w
    if (data[a] === 0 && !seenFg[a]) fill(a, false, false)
    const q = a + w - 1
    if (data[q] === 0 && !seenFg[q]) fill(q, false, false)
  }
  // Remaining unseen background pixels belong to holes.
  for (let p = 0; p < n; p++) {
    if (data[p] === 0 && !seen[p]) {
      const b = fill(p, false, false)
      out.push({ x: b.minX - 1, y: b.minY - 1, width: b.maxX - b.minX + 3, height: b.maxY - b.minY + 3 })
    }
  }
  out.sort((a, b) => a.y - b.y || a.x - b.x || a.width - b.width || a.height - b.height)
  return out
}
