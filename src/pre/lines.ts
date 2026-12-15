/**
 * make_lines_stronger for homr's call make_lines_stronger(staff, (1, 2)).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/staff_detection.py (make_lines_stronger).
 *
 * getStructuringElement(MORPH_ELLIPSE, (1,2)) is the 2-row, 1-column element
 * [[1],[1]] with anchor (0,1) (verified against cv2 5.0.0), so dilate gives
 * out[y][x] = max(src[y-1][x], src[y][x]) (out-of-image ignored). The
 * following threshold(0.1, 1, BINARY) maps v > 0 -> 1. Only this case is
 * implemented directly.
 */
import type { Mask } from './types'

export function makeLinesStronger(mask: Mask): Mask {
  const { width: w, height: h, data } = mask
  const out = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      let v = data[row + x]
      if (y > 0 && data[row - w + x] > v) v = data[row - w + x]
      out[row + x] = v > 0 ? 1 : 0
    }
  }
  return { data: out, width: w, height: h }
}
