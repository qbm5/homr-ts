/**
 * numpy-exact float64 helpers (sum / mean / diff / median) used by the stage-(c)
 * glue so that homr's `np.mean(np.diff(y))`, `np.median(...)` etc. reproduce
 * bit for bit.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission; the
 * algorithms are numpy 2.5.2's (DOUBLE_add reduce -> pairwise summation,
 * verified empirically: the reduction starts from 0.0 and runs the pairwise
 * sum over ALL elements, the first element is not special-cased).
 */
import { roundHalfEven } from '../pre/types'

/** Python `round()` on a float (half to even). */
export const pyRoundHalfEven = roundHalfEven

/** Python `int()` on a float (truncate toward zero). */
export function pyIntTrunc(x: number): number {
  return Math.trunc(x)
}

function pairwise(a: ArrayLike<number>, lo: number, n: number): number {
  if (n < 8) {
    let res = -0
    for (let i = 0; i < n; i++) res += a[lo + i]
    return res
  }
  if (n <= 128) {
    let r0 = a[lo], r1 = a[lo + 1], r2 = a[lo + 2], r3 = a[lo + 3]
    let r4 = a[lo + 4], r5 = a[lo + 5], r6 = a[lo + 6], r7 = a[lo + 7]
    let i = 8
    const end = n - (n % 8)
    for (; i < end; i += 8) {
      r0 += a[lo + i]
      r1 += a[lo + i + 1]
      r2 += a[lo + i + 2]
      r3 += a[lo + i + 3]
      r4 += a[lo + i + 4]
      r5 += a[lo + i + 5]
      r6 += a[lo + i + 6]
      r7 += a[lo + i + 7]
    }
    let res = (r0 + r1 + (r2 + r3)) + (r4 + r5 + (r6 + r7))
    for (; i < n; i++) res += a[lo + i]
    return res
  }
  let n2 = Math.floor(n / 2)
  n2 -= n2 % 8
  return pairwise(a, lo, n2) + pairwise(a, lo + n2, n - n2)
}

/** np.add.reduce / np.sum of a contiguous 1-D float64 array. */
export function npSum(a: ArrayLike<number>): number {
  return 0 + pairwise(a, 0, a.length)
}

/** np.mean of a 1-D float64 array (sum / n). */
export function npMean(a: ArrayLike<number>): number {
  return npSum(a) / a.length
}

/** np.diff of a 1-D float64 array. */
export function npDiff(a: ArrayLike<number>): number[] {
  const out: number[] = []
  for (let i = 1; i < a.length; i++) out.push(a[i] - a[i - 1])
  return out
}

/** np.median of a 1-D float64 array (no NaNs). */
export function npMedian(a: ArrayLike<number>): number {
  const n = a.length
  const s = Array.from(a).sort((x, y) => x - y)
  const h = n >> 1
  if (n % 2 === 1) return s[h]
  return npMean([s[h - 1], s[h]])
}
