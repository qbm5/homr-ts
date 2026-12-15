/**
 * numpy 2.5.2 / CPython numeric emulation used by the homr stage (b) port.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission (numpy semantics that homr's code relies on).
 * Emulates numpy (BSD-3) `loops_utils.h.src` pairwise_sum, `_methods.py` _mean/_var/_std, np.median,
 * np.argsort(kind='quicksort') for float64 and CPython float_floor_div / float round().
 * Python source: homr/staff_detection.py, homr/find_peaks.py (np.mean, np.std, np.median, np.argsort, //, round).
 *
 * Parity-relevant behaviours reproduced:
 *  - np.add.reduce on contiguous float64 = numpy's pairwise summation (n<8 sequential from -0.0, <=128 eight
 *    accumulators, otherwise recursive split on a multiple of 8). Integer inputs are summed exactly.
 *  - np.mean = sum/n, np.std = sqrt(sum((x-mean)^2)/n) (ddof=0); empty -> NaN.
 *  - np.median: sorted middle element, even length = (a+b)/2; any NaN -> NaN.
 *  - np.argsort(float64) on an AVX2 (X86_V3) machine is NOT numpy's scalar introsort: numpy 2.5.2 dispatches to
 *    Intel x86-simd-sort (submodule fa944ef) avx2 argsort (bitonic key/index networks for n<=256, vectorised
 *    quicksort above). This file re-implements that algorithm lane by lane, so tie order is reproduced.
 */

const PW_BLOCKSIZE = 128

function pairwiseSum(a: ArrayLike<number>, off: number, n: number): number {
  if (n < 8) {
    let res = -0.0
    for (let i = 0; i < n; i++) res += a[off + i]
    return res
  } else if (n <= PW_BLOCKSIZE) {
    let r0 = a[off], r1 = a[off + 1], r2 = a[off + 2], r3 = a[off + 3]
    let r4 = a[off + 4], r5 = a[off + 5], r6 = a[off + 6], r7 = a[off + 7]
    let i = 8
    const lim = n - (n % 8)
    for (; i < lim; i += 8) {
      r0 += a[off + i]
      r1 += a[off + i + 1]
      r2 += a[off + i + 2]
      r3 += a[off + i + 3]
      r4 += a[off + i + 4]
      r5 += a[off + i + 5]
      r6 += a[off + i + 6]
      r7 += a[off + i + 7]
    }
    let res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    for (; i < n; i++) res += a[off + i]
    return res
  }
  let n2 = Math.floor(n / 2)
  n2 -= n2 % 8
  return pairwiseSum(a, off, n2) + pairwiseSum(a, off + n2, n - n2)
}

/** np.add.reduce over a contiguous float64 array (numpy's pairwise summation). */
export function npSum(a: ArrayLike<number>): number {
  // the reduction starts from the additive identity +0.0 (np.sum([-0.0]) is +0.0 in numpy 2.5.2) and adds
  // the pairwise sum of all elements (empty -> 0.0)
  return 0 + pairwiseSum(a, 0, a.length)
}

/** np.mean of a list of Python floats / ints (float64 result; NaN for empty). */
export function npMean(a: ArrayLike<number>): number {
  const n = a.length
  if (n === 0) return NaN
  return npSum(a) / n
}

/** np.std (ddof=0). */
export function npStd(a: ArrayLike<number>): number {
  const n = a.length
  if (n === 0) return NaN
  const mean = npSum(a) / n
  const x = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const d = a[i] - mean
    x[i] = d * d
  }
  return Math.sqrt(npSum(x) / n)
}

/** np.median. */
export function npMedian(a: ArrayLike<number>): number {
  const n = a.length
  if (n === 0) return NaN
  const s = Float64Array.from(a as ArrayLike<number>)
  for (let i = 0; i < n; i++) if (Number.isNaN(s[i])) return NaN
  s.sort()
  const h = n >> 1
  // np.median = mean() of the 1 (odd) or 2 (even) middle elements: (0 + pairwise) / count
  if (n % 2 === 1) return (0 + (-0.0 + s[h])) / 1
  return (0 + (-0.0 + s[h - 1] + s[h])) / 2
}

/** np.diff for a 1-D float64 array. */
export function npDiff(a: ArrayLike<number>): number[] {
  const out: number[] = []
  for (let i = 1; i < a.length; i++) out.push(a[i] - a[i - 1])
  return out
}

// ---------------------------------------------------------------------------------------------------------------
// np.argsort(float64) == x86-simd-sort avx2_argsort<double> (4 lanes, index type uint64 with 4 lanes)
// ---------------------------------------------------------------------------------------------------------------

const MAXIDX = Number.MAX_SAFE_INTEGER // padding index (zmm_max); never reaches the output

/** Lane-wise state of one vector register pair (keys + indices), 4 lanes. */
type KV = { k: Float64Array; v: Float64Array }

function newKV(): KV {
  return { k: new Float64Array(4), v: new Float64Array(4) }
}

/** _mm256_min_pd(a, b): a < b ? a : b (second operand on ties / NaN) */
const vmin = (a: number, b: number): number => (a < b ? a : b)
/** _mm256_max_pd(a, b): a > b ? a : b */
const vmax = (a: number, b: number): number => (a > b ? a : b)

/**
 * cmp_merge<keys, idx>(in1 = reg, in2 = swizzled(reg), indexes1 = reg.v, indexes2 = swizzled(reg.v), mask).
 * lane i: keyMin = min(in2,in1) ; keyMax = max(in2,in1); out = mask? keyMax : keyMin;
 * idx = (out == in1) ? idx1 : idx2
 */
function cmpMerge(reg: KV, sk: Float64Array, sv: Float64Array, mask: number): void {
  const k = reg.k
  const v = reg.v
  for (let i = 0; i < 4; i++) {
    const in1 = k[i]
    const in2 = sk[i]
    const out = (mask >> i) & 1 ? vmax(in2, in1) : vmin(in2, in1)
    v[i] = out === in1 ? v[i] : sv[i]
    k[i] = out
  }
}

const SW2 = [1, 0, 3, 2]
const SW4 = [2, 3, 0, 1]
const REV = [3, 2, 1, 0]

function permuted(src: Float64Array, p: number[]): Float64Array {
  return Float64Array.of(src[p[0]], src[p[1]], src[p[2]], src[p[3]])
}

function cmpMergeWith(reg: KV, p: number[], mask: number): void {
  cmpMerge(reg, permuted(reg.k, p), permuted(reg.v, p), mask)
}

function sortReg4(reg: KV): void {
  cmpMergeWith(reg, SW2, 0xa) // reverse_n<2> == swap_n<2>
  cmpMergeWith(reg, REV, 0xc)
  cmpMergeWith(reg, SW2, 0xa)
}

function bitonicMergeReg4(reg: KV): void {
  cmpMergeWith(reg, SW4, 0xc)
  cmpMergeWith(reg, SW2, 0xa)
}

function reverseKV(r: KV): void {
  r.k.reverse()
  r.v.reverse()
}

function coex(a: KV, b: KV): void {
  for (let i = 0; i < 4; i++) {
    const k1 = a.k[i]
    const k2 = b.k[i]
    const t1 = vmin(k1, k2)
    const t2 = vmax(k1, k2)
    const eq = t1 === k1
    const i1 = a.v[i]
    const i2 = b.v[i]
    a.v[i] = eq ? i1 : i2
    b.v[i] = eq ? i2 : i1
    a.k[i] = t1
    b.k[i] = t2
  }
}

function bitonicCleanNVec(r: KV[], base: number, numVecs: number): void {
  for (let num = numVecs >> 1; num >= 2; num >>= 1) {
    for (let j = 0; j < numVecs; j += num) {
      for (let i = 0; i < num / 2; i++) coex(r[base + i + j], r[base + i + j + num / 2])
    }
  }
}

function bitonicMergeNVec(r: KV[], base: number, numVecs: number): void {
  if (numVecs === 2) {
    reverseKV(r[base + 1])
    coex(r[base], r[base + 1])
    reverseKV(r[base + 1])
  } else if (numVecs > 2) {
    for (let i = 0; i < numVecs / 2; i++) {
      const hi = base + numVecs - i - 1
      reverseKV(r[hi])
      coex(r[base + i], r[hi])
      reverseKV(r[hi])
    }
  }
  bitonicCleanNVec(r, base, numVecs)
  for (let i = 0; i < numVecs; i++) bitonicMergeReg4(r[base + i])
}

/** argsort_n<.., maxN=256>: sorts `idx[left .. left+N)` (global indices) by arr[idx]. */
function argsortN(arr: Float64Array, arg: Float64Array, left: number, N: number): void {
  let numVecs = 64
  while (numVecs > 1 && N * 2 <= numVecs * 4) numVecs >>= 1
  const regs: KV[] = []
  for (let i = 0; i < numVecs; i++) {
    const r = newKV()
    for (let l = 0; l < 4; l++) {
      const pos = i * 4 + l
      if (pos < N) {
        r.v[l] = arg[left + pos]
        r.k[l] = arr[r.v[l]]
      } else {
        r.v[l] = MAXIDX
        r.k[l] = Infinity
      }
    }
    regs.push(r)
  }
  for (let i = 0; i < numVecs; i++) sortReg4(regs[i])
  for (let numPer = 2; numPer <= numVecs; numPer *= 2) {
    for (let i = 0; i < numVecs / numPer; i++) bitonicMergeNVec(regs, i * numPer, numPer)
  }
  for (let i = 0; i < numVecs; i++) {
    for (let l = 0; l < 4; l++) {
      const pos = i * 4 + l
      if (pos < N) arg[left + pos] = regs[i].v[l]
    }
  }
}

/** One 4-lane partition step (partition_vec_avx2 incl. double_compressstore64); returns amount >= pivot. */
function partitionVec(
  arg: Float64Array,
  left: number,
  right: number,
  argv: Float64Array,
  curr: Float64Array,
  pivot: number,
  mm: { min: Float64Array; max: Float64Array },
): number {
  let amount = 0
  const lo: number[] = []
  const hi: number[] = []
  for (let l = 0; l < 4; l++) {
    if (curr[l] >= pivot) {
      amount++
      hi.push(argv[l])
    } else lo.push(argv[l])
    mm.min[l] = vmin(curr[l], mm.min[l])
    mm.max[l] = vmax(curr[l], mm.max[l])
  }
  // permuted register: non-ge in lane order on the left, ge elements from the right end in reversed order
  const temp = new Float64Array(4)
  let n = 0
  for (const x of lo) temp[n++] = x
  let r = 3
  for (const x of hi) temp[r--] = x
  const lstore = left
  const rstore = right - 4
  for (let l = 0; l < 4; l++) arg[lstore + l] = temp[l]
  for (let l = 0; l < 4; l++) arg[rstore + l] = temp[l]
  return amount
}

function min4(v: Float64Array): number {
  return vmin(vmin(v[0], v[1]), vmin(v[2], v[3]))
}
function max4(v: Float64Array): number {
  return vmax(vmax(v[0], v[1]), vmax(v[2], v[3]))
}

interface MinMax {
  smallest: number
  biggest: number
}

function loadArg(arg: Float64Array, off: number): Float64Array {
  return Float64Array.of(arg[off], arg[off + 1], arg[off + 2], arg[off + 3])
}

function gather(arr: Float64Array, argv: Float64Array): Float64Array {
  return Float64Array.of(arr[argv[0]], arr[argv[1]], arr[argv[2]], arr[argv[3]])
}

function argpartition(
  arr: Float64Array,
  arg: Float64Array,
  left: number,
  right: number,
  pivot: number,
  m: MinMax,
): number {
  for (let i = (right - left) % 4; i > 0; --i) {
    const v = arr[arg[left]]
    m.smallest = v < m.smallest ? v : m.smallest
    m.biggest = m.biggest < v ? v : m.biggest
    if (!(v < pivot)) {
      --right
      const t = arg[left]
      arg[left] = arg[right]
      arg[right] = t
    } else ++left
  }
  if (left === right) return left
  const mm = { min: new Float64Array(4).fill(m.smallest), max: new Float64Array(4).fill(m.biggest) }
  const finish = (): void => {
    m.smallest = min4(mm.min)
    m.biggest = max4(mm.max)
  }
  if (right - left === 4) {
    const av = loadArg(arg, left)
    const vec = gather(arr, av)
    const amt = partitionVec(arg, left, left + 4, av, vec, pivot, mm)
    finish()
    return left + (4 - amt)
  }
  const argL = loadArg(arg, left)
  const vecL = gather(arr, argL)
  const argR = loadArg(arg, right - 4)
  const vecR = gather(arr, argR)
  let rStore = right - 4
  let lStore = left
  left += 4
  right -= 4
  while (right - left !== 0) {
    let av: Float64Array
    let cv: Float64Array
    if (rStore + 4 - right < left - lStore) {
      right -= 4
      av = loadArg(arg, right)
      cv = gather(arr, av)
    } else {
      av = loadArg(arg, left)
      cv = gather(arr, av)
      left += 4
    }
    const amt = partitionVec(arg, lStore, rStore + 4, av, cv, pivot, mm)
    rStore -= amt
    lStore += 4 - amt
  }
  let amt = partitionVec(arg, lStore, rStore + 4, argL, vecL, pivot, mm)
  lStore += 4 - amt
  amt = partitionVec(arg, lStore, lStore + 4, argR, vecR, pivot, mm)
  lStore += 4 - amt
  finish()
  return lStore
}

function argpartitionUnrolled4(
  arr: Float64Array,
  arg: Float64Array,
  left: number,
  right: number,
  pivot: number,
  m: MinMax,
): number {
  const U = 4
  if (right - left <= 8 * U * 4) return argpartition(arr, arg, left, right, pivot, m)
  for (let i = (right - left) % (U * 4); i > 0; --i) {
    const v = arr[arg[left]]
    m.smallest = v < m.smallest ? v : m.smallest
    m.biggest = m.biggest < v ? v : m.biggest
    if (!(v < pivot)) {
      --right
      const t = arg[left]
      arg[left] = arg[right]
      arg[right] = t
    } else ++left
  }
  if (left === right) return left
  const mm = { min: new Float64Array(4).fill(m.smallest), max: new Float64Array(4).fill(m.biggest) }
  const vecLeft: Float64Array[] = []
  const argLeft: Float64Array[] = []
  const vecRight: Float64Array[] = []
  const argRight: Float64Array[] = []
  for (let ii = 0; ii < U; ii++) {
    argLeft.push(loadArg(arg, left + 4 * ii))
    vecLeft.push(gather(arr, argLeft[ii]))
    argRight.push(loadArg(arg, right - 4 * (U - ii)))
    vecRight.push(gather(arr, argRight[ii]))
  }
  let rStore = right - 4
  let lStore = left
  left += U * 4
  right -= U * 4
  while (right - left !== 0) {
    const av: Float64Array[] = []
    const cv: Float64Array[] = []
    if (rStore + 4 - right < left - lStore) {
      right -= U * 4
      for (let ii = 0; ii < U; ii++) {
        av.push(loadArg(arg, right + ii * 4))
        cv.push(gather(arr, av[ii]))
      }
    } else {
      for (let ii = 0; ii < U; ii++) {
        av.push(loadArg(arg, left + ii * 4))
        cv.push(gather(arr, av[ii]))
      }
      left += U * 4
    }
    for (let ii = 0; ii < U; ii++) {
      const amt = partitionVec(arg, lStore, rStore + 4, av[ii], cv[ii], pivot, mm)
      lStore += 4 - amt
      rStore -= amt
    }
  }
  for (let ii = 0; ii < U; ii++) {
    const amt = partitionVec(arg, lStore, rStore + 4, argLeft[ii], vecLeft[ii], pivot, mm)
    lStore += 4 - amt
    rStore -= amt
  }
  for (let ii = 0; ii < U; ii++) {
    const amt = partitionVec(arg, lStore, rStore + 4, argRight[ii], vecRight[ii], pivot, mm)
    lStore += 4 - amt
    rStore -= amt
  }
  m.smallest = min4(mm.min)
  m.biggest = max4(mm.max)
  return lStore
}

function getPivot(arr: Float64Array, arg: Float64Array, left: number, right: number): number {
  if (right - left >= 4) {
    const size = Math.floor((right - left) / 4)
    const v = [
      arr[arg[left + size]],
      arr[arg[left + 2 * size]],
      arr[arg[left + 3 * size]],
      arr[arg[left + 4 * size]],
    ]
    v.sort((a, b) => a - b)
    return v[2]
  }
  return arr[arg[right]]
}

/**
 * std::sort of the index range [first, last) with comparator arr[a] < arr[b] — MSVC STL's introsort
 * (microsoft/STL `_Sort_unchecked`; the numpy Windows wheel is built with MSVC). Only reached when the vector
 * quicksort makes no progress (e.g. two-valued arrays with > 256 elements). The heap-sort fallback
 * (_Ideal <= 0) is approximated by a stable sort (never observed in the experiments).
 */
function stdArgsort(arr: Float64Array, arg: Float64Array, left: number, right: number): void {
  const lt = (a: number, b: number): boolean => arr[a] < arr[b]
  const swap = (i: number, j: number): void => {
    const t = arg[i]
    arg[i] = arg[j]
    arg[j] = t
  }
  const insertion = (first: number, last: number): void => {
    for (let mid = first + 1; mid < last; mid++) {
      const val = arg[mid]
      if (lt(val, arg[first])) {
        for (let k = mid; k > first; k--) arg[k] = arg[k - 1]
        arg[first] = val
      } else {
        let hole = mid
        for (let prev = hole - 1; lt(val, arg[prev]); prev--) {
          arg[hole] = arg[prev]
          hole = prev
        }
        arg[hole] = val
      }
    }
  }
  const med3 = (f: number, m: number, l: number): void => {
    if (lt(arg[m], arg[f])) swap(m, f)
    if (lt(arg[l], arg[m])) {
      swap(l, m)
      if (lt(arg[m], arg[f])) swap(m, f)
    }
  }
  const partitionByPivot = (first: number, pfirst: number, last: number): [number, number] => {
    let plast = pfirst + 1
    while (first < pfirst && !lt(arg[pfirst - 1], arg[pfirst]) && !lt(arg[pfirst], arg[pfirst - 1])) --pfirst
    while (plast < last && !lt(arg[plast], arg[pfirst]) && !lt(arg[pfirst], arg[plast])) ++plast
    let gfirst = plast
    let glast = pfirst
    for (;;) {
      for (; gfirst < last; ++gfirst) {
        if (lt(arg[pfirst], arg[gfirst])) continue
        else if (lt(arg[gfirst], arg[pfirst])) break
        else if (plast !== gfirst) {
          swap(plast, gfirst)
          ++plast
        } else ++plast
      }
      for (; first < glast; --glast) {
        const gp = glast - 1
        if (lt(arg[gp], arg[pfirst])) continue
        else if (lt(arg[pfirst], arg[gp])) break
        else if (--pfirst !== gp) swap(pfirst, gp)
      }
      if (glast === first && gfirst === last) return [pfirst, plast]
      if (glast === first) {
        if (plast !== gfirst) swap(pfirst, plast)
        ++plast
        swap(pfirst, gfirst)
        ++pfirst
        ++gfirst
      } else if (gfirst === last) {
        if (--glast !== --pfirst) swap(glast, pfirst)
        swap(pfirst, --plast)
      } else {
        swap(gfirst, --glast)
        ++gfirst
      }
    }
  }
  const sortRange = (first: number, last: number, ideal: number): void => {
    for (;;) {
      if (last - first <= 32) {
        insertion(first, last)
        return
      }
      if (ideal <= 0) {
        const part = Array.from(arg.subarray(first, last))
        part.sort((x, y) => (arr[x] < arr[y] ? -1 : arr[y] < arr[x] ? 1 : 0))
        for (let i = 0; i < part.length; i++) arg[first + i] = part[i]
        return
      }
      const mid = first + ((last - first) >> 1)
      const lastIncl = last - 1
      const count = lastIncl - first
      if (40 < count) {
        const step = (count + 1) >> 3
        const two = step << 1
        med3(first, first + step, first + two)
        med3(mid - step, mid, mid + step)
        med3(lastIncl - two, lastIncl - step, lastIncl)
        med3(first + step, mid, lastIncl - step)
      } else med3(first, mid, lastIncl)
      const [mf, ml] = partitionByPivot(first, mid, last)
      ideal = (ideal >> 1) + (ideal >> 2)
      if (mf - first < last - ml) {
        sortRange(first, mf, ideal)
        first = ml
      } else {
        sortRange(ml, last, ideal)
        last = mf
      }
    }
  }
  sortRange(left, right, right - left)
}

function argsortRec(
  arr: Float64Array,
  arg: Float64Array,
  left: number,
  right: number,
  maxIters: number,
): void {
  if (maxIters <= 0) {
    stdArgsort(arr, arg, left, right + 1)
    return
  }
  if (right + 1 - left <= 256) {
    argsortN(arr, arg, left, right + 1 - left)
    return
  }
  const pivot = getPivot(arr, arg, left, right)
  const m: MinMax = { smallest: Infinity, biggest: -Infinity }
  const pivotIndex = argpartitionUnrolled4(arr, arg, left, right + 1, pivot, m)
  if (pivot !== m.smallest) argsortRec(arr, arg, left, pivotIndex - 1, maxIters - 1)
  if (pivot !== m.biggest) argsortRec(arr, arg, pivotIndex, right, maxIters - 1)
}

/**
 * np.argsort(a) with the default kind ('quicksort') for a float64 array, numpy 2.5.2 on an AVX2 CPU
 * (x86-simd-sort avx2 argsort; see the file header). Arrays containing NaN take numpy's std::sort fallback
 * path (NaNs last); that path is approximated with a stable sort.
 */
export function npArgsortFloat64(a: ArrayLike<number>): number[] {
  const n = a.length
  const arr = Float64Array.from(a as ArrayLike<number>)
  const arg = new Float64Array(n)
  for (let i = 0; i < n; i++) arg[i] = i
  if (n > 1) {
    let hasNan = false
    for (let i = 0; i < n; i++) if (Number.isNaN(arr[i])) hasNan = true
    if (hasNan) {
      const idx = Array.from(arg)
      idx.sort((x, y) => {
        const nx = Number.isNaN(arr[x])
        const ny = Number.isNaN(arr[y])
        if (nx || ny) return nx === ny ? 0 : nx ? 1 : -1
        return arr[x] < arr[y] ? -1 : arr[y] < arr[x] ? 1 : 0
      })
      return idx
    }
    let sorted = true
    for (let i = 1; i < n; i++) if (arr[i] < arr[i - 1]) { sorted = false; break }
    if (!sorted) argsortRec(arr, arg, 0, n - 1, 2 * Math.floor(Math.log2(n)))
  }
  return Array.from(arg)
}

// ---------------------------------------------------------------------------------------------------------------
// CPython float helpers
// ---------------------------------------------------------------------------------------------------------------

/** Python `a // b` for floats (CPython float_floor_div / float_divmod). */
export function pyFloorDiv(a: number, b: number): number {
  if (b === 0) throw new RangeError('float floor division by zero')
  let mod = a % b
  let div = (a - mod) / b
  if (mod !== 0) {
    if (b < 0 !== mod < 0) {
      mod += b
      div -= 1.0
    }
  }
  let floordiv: number
  if (div !== 0) {
    floordiv = Math.floor(div)
    if (div - floordiv > 0.5) floordiv += 1.0
  } else {
    const q = a / b
    floordiv = q < 0 || Object.is(q, -0) ? -0 : 0
  }
  return floordiv
}

/** C round(): half away from zero, exact. */
function cRound(x: number): number {
  const t = Math.trunc(x)
  const d = Math.abs(x - t)
  if (d >= 0.5) return t + (x < 0 ? -1 : 1)
  return t
}

/** Python round(x) for a float (half to even), returns an integer-valued number (never -0, like a Python int). */
export function pyRound(x: number): number {
  if (!Number.isFinite(x)) throw new RangeError('cannot convert float to integer')
  let rounded = cRound(x)
  if (Math.abs(x - rounded) === 0.5) rounded = 2.0 * cRound(x / 2.0)
  return rounded + 0
}
