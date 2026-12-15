/**
 * Peak finding (scipy-free) for the homr stage (b) port.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/find_peaks.py (find_peaks).
 *
 * Parity-relevant behaviours reproduced:
 *  - plateau handling exactly as written (including the quirk that a plateau whose first element is NOT
 *    higher than its left neighbour but equal to it is handled by the `elif` branch),
 *  - Python `(i + j) // 2` on ints for plateau midpoints,
 *  - `x[peaks] >= height`, prominence = x[peak] - max(left_min, right_min) with scans that stop at the first
 *    strictly higher value, all in float64,
 *  - the distance filter sorts peak heights with np.argsort (numpy's AVX2 argsort, tie order reproduced by
 *    `npArgsortFloat64`), reverses it, and keeps a peak when |k - peak| >= distance (float) for every kept k.
 */
import { npArgsortFloat64 } from './np'

export interface FindPeaksOptions {
  height?: number
  distance?: number
  prominence?: number
}

/** homr.find_peaks.find_peaks(x, height, distance, prominence)[0] — peak indices. */
export function findPeaks(x: ArrayLike<number>, opts: FindPeaksOptions = {}): number[] {
  const { height, distance, prominence } = opts
  const n = x.length
  if (n < 3) return []

  let peaks: number[] = []
  let i = 1
  while (i < n - 1) {
    if (x[i] > x[i - 1]) {
      let j = i
      while (j < n - 1 && x[j] === x[j + 1]) j++
      if (j < n - 1 && x[j] > x[j + 1]) {
        peaks.push(Math.floor((i + j) / 2))
        i = j + 1
      } else {
        i = j + 1
      }
    } else if (x[i] === x[i - 1]) {
      let j = i
      while (j < n - 1 && x[j] === x[j + 1]) j++
      if (j < n - 1 && x[j] > x[j + 1]) {
        peaks.push(Math.floor((i + j) / 2))
      }
      i = j + 1
    } else {
      i++
    }
  }

  if (peaks.length === 0) return []

  if (height !== undefined) peaks = peaks.filter((p) => x[p] >= height)
  if (peaks.length === 0) return []

  if (prominence !== undefined) {
    const valid: number[] = []
    for (const peak of peaks) {
      let leftMin = x[peak]
      for (let k = peak - 1; k >= 0; k--) {
        if (x[k] > x[peak]) break
        leftMin = x[k] < leftMin ? x[k] : leftMin
      }
      let rightMin = x[peak]
      for (let k = peak + 1; k < n; k++) {
        if (x[k] > x[peak]) break
        rightMin = x[k] < rightMin ? x[k] : rightMin
      }
      const peakProminence = x[peak] - (rightMin > leftMin ? rightMin : leftMin)
      if (peakProminence >= prominence) valid.push(peak)
    }
    peaks = valid
  }
  if (peaks.length === 0) return []

  if (distance !== undefined && peaks.length > 1) {
    const order = npArgsortFloat64(peaks.map((p) => x[p])).reverse()
    const keep: number[] = []
    for (const oi of order) {
      const peak = peaks[oi]
      if (keep.length === 0 || keep.every((k) => Math.abs(k - peak) >= distance)) keep.push(peak)
    }
    peaks = keep.sort((a, b) => a - b)
  }
  return peaks
}
