/**
 * cv::theRNG(), cv2.fitEllipse and cv2.ellipse2Poly, bit-exact ports for the homr detect stage.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Port of OpenCV 5.0.0 modules/geometry/src/shapedescr.cpp (fitEllipse, fitEllipseDirect,
 * fitEllipseNoDirect, getOfs), modules/core/src/lapack.cpp (JacobiSVDImpl_, SVBkSbImpl_, solve),
 * modules/core/src/lda.cpp (EigenvalueDecomposition orthes/hqr2, eigenNonSymmetric),
 * modules/core/src/matmul.simd.hpp (MulTransposedR), modules/core/include/opencv2/core/operations.hpp
 * (RNG), modules/core/src/matrix_operations.cpp (sortIdx) and modules/imgproc/src/drawing.cpp
 * (ellipse2Poly) (Apache-2.0).
 * Python source: homr/bounding_boxes.py (create_bounding_ellipses -> cv2.fitEllipse,
 * BoundingEllipse -> cv2.ellipse2Poly).
 *
 * Parity-relevant behaviours reproduced:
 *  - RNG: state = (uint64)(uint32)state * 4164903690 + (state >> 32); float = (float)next * 2^-32
 *    in float arithmetic; uniform(a, b) = (float)rng * (b - a) + a in float arithmetic. The default
 *    state is 0xffffffff (cv2.setRNGSeed(0) and the process start state); cv2.setRNGSeed(s) sets
 *    state = (uint64)(int)s, i.e. sign-extended, 0 -> 0xffffffff.
 *  - fitEllipse: n == 5 -> fitEllipseDirect (consumes 2 draws per point per attempt, even with
 *    eps = 0; at most two attempts, then fitEllipseNoDirect on the original points), otherwise
 *    fitEllipseNoDirect (n * 2 draws only when the first SVD is rank deficient). All the
 *    float32 intermediates (Point2f centre / offsets, float casts of the result) use Math.fround.
 *  - SVD is the one-sided Jacobi of OpenCV when the system has fewer than 25 equations and the
 *    bundled clapack dgesdd (lapack.ts) otherwise, like the cv2 wheel (HAL_SVD_SMALL_MATRIX_THRESH) of OpenCV (sorted by selection swap, rank-deficient columns
 *    regenerated from a local RNG(0x12345678)); solve(DECOMP_SVD) / SVBackSubst use the same
 *    back-substitution with the DBL_EPSILON * 2 threshold.
 *  - eigenNonSymmetric = JAMA orthes + hqr2, eigenvalues sorted with std::sort + reverse.
 *  - ellipse2Poly: float32 SinTable, angle/arc normalisation loops, double arithmetic with
 *    float-promoted table values, cvRound (half to even), consecutive-duplicate removal.
 */
import { lapackSvdOverwrite } from './lapack'
import type { Points, RotatedRect } from './types'

const CV_RNG_COEFF = 4164903690n
const MASK32 = 0xffffffffn
const MASK64 = 0xffffffffffffffffn
const FLT_EPSILON = 1.1920928955078125e-7
const DBL_EPSILON = 2.220446049250313e-16
const DBL_MIN = 2.2250738585072014e-308
const CV_PI = 3.1415926535897932384626433832795
const TWO_POW_M32 = 2.3283064365386962890625e-10

const f32 = Math.fround

/**
 * cv::theRNG() equivalent (OpenCV's multiply-with-carry RNG). OpenCV's default
 * per-thread state is 0xffffffff. fitEllipse consumes it (getOfs).
 */
export class CvRng {
  state: bigint
  constructor(seed: bigint = 0xffffffffn) {
    // cv::RNG(uint64 state): a zero state is replaced by 0xffffffff
    this.state = seed === 0n ? 0xffffffffn : seed & MASK64
  }

  /** cv2.setRNGSeed(seed): theRNG() = RNG((uint64)(int)seed). */
  static fromSeed(seed: number): CvRng {
    return new CvRng(BigInt.asUintN(64, BigInt(Math.trunc(seed) | 0)))
  }

  /** RNG::next() -> unsigned */
  next(): number {
    const s = this.state
    this.state = ((s & MASK32) * CV_RNG_COEFF + (s >> 32n)) & MASK64
    return Number(this.state & MASK32)
  }

  /** RNG::operator float(): next() * 2.3283064365386962890625e-10f, in float arithmetic. */
  nextFloat(): number {
    return f32(f32(this.next()) * f32(TWO_POW_M32))
  }

  /** RNG::uniform(float a, float b) = ((float)*this) * (b - a) + a, in float arithmetic. */
  uniform(a: number, b: number): number {
    const f = this.nextFloat()
    return f32(f32(f * f32(b - a)) + a)
  }
}

// ---------------------------------------------------------------------------------------------
// SVD (cv::SVDecomp / SVBackSubst / solve(DECOMP_SVD)), double precision
// ---------------------------------------------------------------------------------------------

/**
 * hypot as used by JacobiSVDImpl_. Measured against cv2.SVDecomp (OpenCV's own Jacobi path,
 * m < 25 rows): V8's Math.hypot reproduces the MSVC CRT result bit for bit on 169/169 random
 * cases, whereas sqrt(x*x+y*y) and a correctly rounded hypot do not.
 */
export function crtHypot(x: number, y: number): number {
  return Math.hypot(x, y)

}

/**
 * JacobiSVDImpl_<double>. `At` is n rows of length m (row i = column i of the m x n matrix,
 * stride m); it is overwritten with the left singular vectors (row i = u_i). `W` receives the
 * n singular values (sorted descending), `Vt` (n x n, stride n) the right singular vectors.
 */
export function jacobiSVD(At: Float64Array, W: Float64Array, Vt: Float64Array, m: number, n: number): void {
  // hal::SVD64f: the cv2 wheel's LAPACK HAL (dgesdd) takes every problem with m >= 25 rows
  if (m >= 25) {
    lapackSvdOverwrite(At, W, Vt, m, n)
    return
  }
  const eps = DBL_EPSILON * 10
  const minval = DBL_MIN
  const n1 = n
  const Wb = new Float64Array(n)
  const maxIter = Math.max(m, 30)
  let sd: number
  let c: number
  let s: number

  for (let i = 0; i < n; i++) {
    sd = 0
    for (let k = 0; k < m; k++) {
      const t = At[i * m + k]
      sd += t * t
    }
    Wb[i] = sd
    for (let k = 0; k < n; k++) Vt[i * n + k] = 0
    Vt[i * n + i] = 1
  }

  for (let iter = 0; iter < maxIter; iter++) {
    let changed = false
    for (let i = 0; i < n - 1; i++) {
      for (let j = i + 1; j < n; j++) {
        const ai = i * m
        const aj = j * m
        let a = Wb[i]
        let p = 0
        const b = Wb[j]
        for (let k = 0; k < m; k++) p += At[ai + k] * At[aj + k]
        if (Math.abs(p) <= eps * Math.sqrt(a * b)) continue
        p *= 2
        const beta = a - b
        const gamma = crtHypot(p, beta)
        if (beta < 0) {
          const delta = (gamma - beta) * 0.5
          s = Math.sqrt(delta / gamma)
          c = p / (gamma * s * 2)
        } else {
          c = Math.sqrt((gamma + beta) / (gamma * 2))
          s = p / (gamma * c * 2)
        }
        a = 0
        let b2 = 0
        for (let k = 0; k < m; k++) {
          const xi = At[ai + k]
          const xj = At[aj + k]
          const t0 = c * xi + s * xj
          const t1 = -s * xi + c * xj
          At[ai + k] = t0
          At[aj + k] = t1
          a += t0 * t0
          b2 += t1 * t1
        }
        Wb[i] = a
        Wb[j] = b2
        changed = true
        const vi = i * n
        const vj = j * n
        for (let k = 0; k < n; k++) {
          const xi = Vt[vi + k]
          const xj = Vt[vj + k]
          Vt[vi + k] = c * xi + s * xj
          Vt[vj + k] = -s * xi + c * xj
        }
      }
    }
    if (!changed) break
  }

  for (let i = 0; i < n; i++) {
    sd = 0
    for (let k = 0; k < m; k++) {
      const t = At[i * m + k]
      sd += t * t
    }
    Wb[i] = Math.sqrt(sd)
  }

  for (let i = 0; i < n - 1; i++) {
    let j = i
    for (let k = i + 1; k < n; k++) if (Wb[j] < Wb[k]) j = k
    if (i !== j) {
      const tw = Wb[i]
      Wb[i] = Wb[j]
      Wb[j] = tw
      for (let k = 0; k < m; k++) {
        const t = At[i * m + k]
        At[i * m + k] = At[j * m + k]
        At[j * m + k] = t
      }
      for (let k = 0; k < n; k++) {
        const t = Vt[i * n + k]
        Vt[i * n + k] = Vt[j * n + k]
        Vt[j * n + k] = t
      }
    }
  }

  for (let i = 0; i < n; i++) W[i] = Wb[i]

  const rng = new CvRng(0x12345678n)
  for (let i = 0; i < n1; i++) {
    sd = i < n ? Wb[i] : 0
    for (let ii = 0; ii < 100 && sd <= minval; ii++) {
      // zero singular value: random vector projected out of the previous left vectors
      const val0 = 1 / m
      for (let k = 0; k < m; k++) At[i * m + k] = (rng.next() & 256) !== 0 ? val0 : -val0
      for (let iter = 0; iter < 2; iter++) {
        for (let j = 0; j < i; j++) {
          sd = 0
          for (let k = 0; k < m; k++) sd += At[i * m + k] * At[j * m + k]
          let asum = 0
          for (let k = 0; k < m; k++) {
            const t = At[i * m + k] - sd * At[j * m + k]
            At[i * m + k] = t
            asum += Math.abs(t)
          }
          asum = asum > eps * 100 ? 1 / asum : 0
          for (let k = 0; k < m; k++) At[i * m + k] *= asum
        }
      }
      sd = 0
      for (let k = 0; k < m; k++) {
        const t = At[i * m + k]
        sd += t * t
      }
      sd = Math.sqrt(sd)
    }
    s = sd > minval ? 1 / sd : 0
    for (let k = 0; k < m; k++) At[i * m + k] *= s
  }
}

/**
 * SVBkSbImpl_<double> for one right-hand side (nb == 1) with u given as rows (uT) -- At[i] is
 * the i-th left singular vector, Vt[i] the i-th right one. x has n entries.
 */
function svBkSb1(m: number, n: number, W: Float64Array, At: Float64Array, Vt: Float64Array, b: Float64Array, x: Float64Array): void {
  const eps = DBL_EPSILON * 2
  const nm = Math.min(m, n)
  let threshold = 0
  for (let i = 0; i < n; i++) x[i] = 0
  for (let i = 0; i < nm; i++) threshold += W[i]
  threshold *= eps
  for (let i = 0; i < nm; i++) {
    let wi = W[i]
    if (Math.abs(wi) <= threshold) continue
    wi = 1 / wi
    let s = 0
    for (let j = 0; j < m; j++) s += At[i * m + j] * b[j]
    s *= wi
    for (let j = 0; j < n; j++) x[j] = x[j] + s * Vt[i * n + j]
  }
}

/** cv::solve(A, b, x, DECOMP_SVD) for an m x n (m >= n) row-major A and a column b. */
export function solveSvd(A: Float64Array, m: number, n: number, b: Float64Array): Float64Array {
  const at = new Float64Array(n * m)
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) at[j * m + i] = A[i * n + j]
  const w = new Float64Array(n)
  const vt = new Float64Array(n * n)
  jacobiSVD(at, w, vt, m, n)
  const x = new Float64Array(n)
  svBkSb1(m, n, w, at, vt, b, x)
  return x
}

// ---------------------------------------------------------------------------------------------
// mulTransposed(A, DM, true, noArray(), 1.0, -1) for double A (n x 6) -> 6 x 6
// ---------------------------------------------------------------------------------------------

export function mulTransposedAtA(A: Float64Array, rows: number, cols: number): Float64Array {
  const dst = new Float64Array(cols * cols)
  for (let i = 0; i < cols; i++) {
    for (let j = i; j < cols; j++) {
      let s = 0
      for (let k = 0; k < rows; k++) s += A[k * cols + i] * A[k * cols + j]
      dst[i * cols + j] = s * 1
    }
  }
  // completeSymm(dst, false): copy the upper triangle to the lower one
  for (let i = 0; i < cols; i++) for (let j = 0; j < i; j++) dst[i * cols + j] = dst[j * cols + i]
  return dst
}

// ---------------------------------------------------------------------------------------------
// eigenNonSymmetric (JAMA EigenvalueDecomposition port, OpenCV lda.cpp)
// ---------------------------------------------------------------------------------------------

function complexDiv(xr: number, xi: number, yr: number, yi: number): [number, number] {
  if (Math.abs(yr) > Math.abs(yi)) {
    const r = yi / yr
    const dv = yr + r * yi
    return [(xr + r * xi) / dv, (xi - r * xr) / dv]
  }
  const r = yr / yi
  const dv = yi + r * yr
  return [(r * xr + xi) / dv, (r * xi - xr) / dv]
}

function orthes(n: number, H: Float64Array[], V: Float64Array[], ort: Float64Array): void {
  const low = 0
  const high = n - 1
  for (let m = low + 1; m < high; m++) {
    let scale = 0.0
    for (let i = m; i <= high; i++) scale = scale + Math.abs(H[i][m - 1])
    if (scale !== 0.0) {
      let h = 0.0
      for (let i = high; i >= m; i--) {
        ort[i] = H[i][m - 1] / scale
        h += ort[i] * ort[i]
      }
      let g = Math.sqrt(h)
      if (ort[m] > 0) g = -g
      h = h - ort[m] * g
      ort[m] = ort[m] - g
      for (let j = m; j < n; j++) {
        let f = 0.0
        for (let i = high; i >= m; i--) f += ort[i] * H[i][j]
        f = f / h
        for (let i = m; i <= high; i++) H[i][j] -= f * ort[i]
      }
      for (let i = 0; i <= high; i++) {
        let f = 0.0
        for (let j = high; j >= m; j--) f += ort[j] * H[i][j]
        f = f / h
        for (let j = m; j <= high; j++) H[i][j] -= f * ort[j]
      }
      ort[m] = scale * ort[m]
      H[m][m - 1] = scale * g
    }
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) V[i][j] = i === j ? 1.0 : 0.0
  for (let m = high - 1; m > low; m--) {
    if (H[m][m - 1] !== 0.0) {
      for (let i = m + 1; i <= high; i++) ort[i] = H[i][m - 1]
      for (let j = m; j <= high; j++) {
        let g = 0.0
        for (let i = m; i <= high; i++) g += ort[i] * V[i][j]
        g = (g / ort[m]) / H[m][m - 1]
        for (let i = m; i <= high; i++) V[i][j] += g * ort[i]
      }
    }
  }
}

function hqr2(nn: number, H: Float64Array[], V: Float64Array[], d: Float64Array, e: Float64Array): void {
  const maxItersCount = 1000 * nn
  let n1 = nn - 1
  const low = 0
  const high = nn - 1
  const eps = DBL_EPSILON
  let exshift = 0.0

  let norm = 0.0
  for (let i = 0; i < nn; i++) {
    for (let j = Math.max(i - 1, 0); j < nn; j++) norm += Math.abs(H[i][j])
  }

  let iter = 0
  while (n1 >= low) {
    let l = n1
    while (l > low) {
      if (norm < FLT_EPSILON) break
      let s = Math.abs(H[l - 1][l - 1]) + Math.abs(H[l][l])
      if (s === 0.0) s = norm
      if (Math.abs(H[l][l - 1]) < eps * s) break
      l--
    }

    if (l === n1) {
      H[n1][n1] = H[n1][n1] + exshift
      d[n1] = H[n1][n1]
      e[n1] = 0.0
      n1--
      iter = 0
    } else if (l === n1 - 1) {
      let w = H[n1][n1 - 1] * H[n1 - 1][n1]
      let p = (H[n1 - 1][n1 - 1] - H[n1][n1]) * 0.5
      let q = p * p + w
      let z = Math.sqrt(Math.abs(q))
      H[n1][n1] = H[n1][n1] + exshift
      H[n1 - 1][n1 - 1] = H[n1 - 1][n1 - 1] + exshift
      let x = H[n1][n1]

      if (q >= 0) {
        if (p >= 0) z = p + z
        else z = p - z
        d[n1 - 1] = x + z
        d[n1] = d[n1 - 1]
        if (z !== 0.0) d[n1] = x - w / z
        e[n1 - 1] = 0.0
        e[n1] = 0.0
        x = H[n1][n1 - 1]
        const s = Math.abs(x) + Math.abs(z)
        p = x / s
        q = z / s
        const r = Math.sqrt(p * p + q * q)
        p = p / r
        q = q / r
        for (let j = n1 - 1; j < nn; j++) {
          z = H[n1 - 1][j]
          H[n1 - 1][j] = q * z + p * H[n1][j]
          H[n1][j] = q * H[n1][j] - p * z
        }
        for (let i = 0; i <= n1; i++) {
          z = H[i][n1 - 1]
          H[i][n1 - 1] = q * z + p * H[i][n1]
          H[i][n1] = q * H[i][n1] - p * z
        }
        for (let i = low; i <= high; i++) {
          z = V[i][n1 - 1]
          V[i][n1 - 1] = q * z + p * V[i][n1]
          V[i][n1] = q * V[i][n1] - p * z
        }
      } else {
        d[n1 - 1] = x + p
        d[n1] = x + p
        e[n1 - 1] = z
        e[n1] = -z
      }
      n1 = n1 - 2
      iter = 0
    } else {
      let x = H[n1][n1]
      let y = 0.0
      let w = 0.0
      if (l < n1) {
        y = H[n1 - 1][n1 - 1]
        w = H[n1][n1 - 1] * H[n1 - 1][n1]
      }

      if (iter === 10) {
        exshift += x
        for (let i = low; i <= n1; i++) H[i][i] -= x
        const s = Math.abs(H[n1][n1 - 1]) + Math.abs(H[n1 - 1][n1 - 2])
        x = y = 0.75 * s
        w = -0.4375 * s * s
      }

      if (iter === 30) {
        let s = (y - x) * 0.5
        s = s * s + w
        if (s > 0) {
          s = Math.sqrt(s)
          if (y < x) s = -s
          s = x - w / ((y - x) * 0.5 + s)
          for (let i = low; i <= n1; i++) H[i][i] -= s
          exshift += s
          x = y = w = 0.964
        }
      }

      iter = iter + 1
      if (iter > maxItersCount) throw new Error('eigenNonSymmetric: algorithm does not converge (complex eigen values?)')

      let p = NaN
      let q = NaN
      let r = NaN

      let m = n1 - 2
      while (m >= l) {
        const z = H[m][m]
        r = x - z
        let s = y - z
        p = (r * s - w) / H[m + 1][m] + H[m][m + 1]
        q = H[m + 1][m + 1] - z - r - s
        r = H[m + 2][m + 1]
        s = Math.abs(p) + Math.abs(q) + Math.abs(r)
        p = p / s
        q = q / s
        r = r / s
        if (m === l) break
        if (
          Math.abs(H[m][m - 1]) * (Math.abs(q) + Math.abs(r)) <
          eps * (Math.abs(p) * (Math.abs(H[m - 1][m - 1]) + Math.abs(z) + Math.abs(H[m + 1][m + 1])))
        ) {
          break
        }
        m--
      }

      for (let i = m + 2; i <= n1; i++) {
        H[i][i - 2] = 0.0
        if (i > m + 2) H[i][i - 3] = 0.0
      }

      for (let k = m; k < n1; k++) {
        const notlast = k !== n1 - 1
        if (k !== m) {
          p = H[k][k - 1]
          q = H[k + 1][k - 1]
          r = notlast ? H[k + 2][k - 1] : 0.0
          x = Math.abs(p) + Math.abs(q) + Math.abs(r)
          if (x !== 0.0) {
            p = p / x
            q = q / x
            r = r / x
          }
        }
        if (x === 0.0) break
        let s = Math.sqrt(p * p + q * q + r * r)
        if (p < 0) s = -s
        if (s !== 0) {
          if (k !== m) H[k][k - 1] = -s * x
          else if (l !== m) H[k][k - 1] = -H[k][k - 1]
          p = p + s
          x = p / s
          y = q / s
          const z = r / s
          q = q / p
          r = r / p

          for (let j = k; j < nn; j++) {
            p = H[k][j] + q * H[k + 1][j]
            if (notlast) {
              p = p + r * H[k + 2][j]
              H[k + 2][j] = H[k + 2][j] - p * z
            }
            H[k][j] -= p * x
            H[k + 1][j] -= p * y
          }

          for (let i = 0; i <= Math.min(n1, k + 3); i++) {
            p = x * H[i][k] + y * H[i][k + 1]
            if (notlast) {
              p = p + z * H[i][k + 2]
              H[i][k + 2] = H[i][k + 2] - p * r
            }
            H[i][k] -= p
            H[i][k + 1] -= p * q
          }

          for (let i = low; i <= high; i++) {
            p = x * V[i][k] + y * V[i][k + 1]
            if (notlast) {
              p = p + z * V[i][k + 2]
              V[i][k + 2] = V[i][k + 2] - p * r
            }
            V[i][k] = V[i][k] - p
            V[i][k + 1] = V[i][k + 1] - p * q
          }
        }
      }
    }
  }

  if (norm < FLT_EPSILON) return

  for (n1 = nn - 1; n1 >= 0; n1--) {
    const p = d[n1]
    let q = e[n1]

    if (q === 0) {
      let z = NaN
      let s = NaN
      let l = n1
      H[n1][n1] = 1.0
      for (let i = n1 - 1; i >= 0; i--) {
        const w = H[i][i] - p
        let r = 0.0
        for (let j = l; j <= n1; j++) r = r + H[i][j] * H[j][n1]
        if (e[i] < 0.0) {
          z = w
          s = r
        } else {
          l = i
          if (e[i] === 0.0) {
            if (w !== 0.0) H[i][n1] = -r / w
            else H[i][n1] = -r / (eps * norm)
          } else {
            const x = H[i][i + 1]
            const y = H[i + 1][i]
            q = (d[i] - p) * (d[i] - p) + e[i] * e[i]
            const t = (x * s - z * r) / q
            H[i][n1] = t
            if (Math.abs(x) > Math.abs(z)) H[i + 1][n1] = (-r - w * t) / x
            else H[i + 1][n1] = (-s - y * t) / z
          }
          const t = Math.abs(H[i][n1])
          if (eps * t * t > 1) {
            const invT = 1.0 / t
            for (let j = i; j <= n1; j++) H[j][n1] *= invT
          }
        }
      }
    } else if (q < 0) {
      let z = NaN
      let r = NaN
      let s = NaN
      let l = n1 - 1

      if (Math.abs(H[n1][n1 - 1]) > Math.abs(H[n1 - 1][n1])) {
        H[n1 - 1][n1 - 1] = q / H[n1][n1 - 1]
        H[n1 - 1][n1] = -(H[n1][n1] - p) / H[n1][n1 - 1]
      } else {
        const [cr, ci] = complexDiv(0.0, -H[n1 - 1][n1], H[n1 - 1][n1 - 1] - p, q)
        H[n1 - 1][n1 - 1] = cr
        H[n1 - 1][n1] = ci
      }
      H[n1][n1 - 1] = 0.0
      H[n1][n1] = 1.0
      for (let i = n1 - 2; i >= 0; i--) {
        let ra = 0.0
        let sa = 0.0
        for (let j = l; j <= n1; j++) {
          ra = ra + H[i][j] * H[j][n1 - 1]
          sa = sa + H[i][j] * H[j][n1]
        }
        const w = H[i][i] - p

        if (e[i] < 0.0) {
          z = w
          r = ra
          s = sa
        } else {
          l = i
          if (e[i] === 0) {
            const [cr, ci] = complexDiv(-ra, -sa, w, q)
            H[i][n1 - 1] = cr
            H[i][n1] = ci
          } else {
            const x = H[i][i + 1]
            const y = H[i + 1][i]
            let vr = (d[i] - p) * (d[i] - p) + e[i] * e[i] - q * q
            const vi = (d[i] - p) * 2.0 * q
            if (vr === 0.0 && vi === 0.0) {
              vr = eps * norm * (Math.abs(w) + Math.abs(q) + Math.abs(x) + Math.abs(y) + Math.abs(z))
            }
            const [cr, ci] = complexDiv(x * r - z * ra + q * sa, x * s - z * sa - q * ra, vr, vi)
            H[i][n1 - 1] = cr
            H[i][n1] = ci
            if (Math.abs(x) > Math.abs(z) + Math.abs(q)) {
              H[i + 1][n1 - 1] = (-ra - w * H[i][n1 - 1] + q * H[i][n1]) / x
              H[i + 1][n1] = (-sa - w * H[i][n1] - q * H[i][n1 - 1]) / x
            } else {
              const [c2r, c2i] = complexDiv(-r - y * H[i][n1 - 1], -s - y * H[i][n1], z, q)
              H[i + 1][n1 - 1] = c2r
              H[i + 1][n1] = c2i
            }
          }

          const t = Math.max(Math.abs(H[i][n1 - 1]), Math.abs(H[i][n1]))
          if (eps * t * t > 1) {
            for (let j = i; j <= n1; j++) {
              H[j][n1 - 1] = H[j][n1 - 1] / t
              H[j][n1] = H[j][n1] / t
            }
          }
        }
      }
    }
  }

  for (let j = nn - 1; j >= low; j--) {
    for (let i = low; i <= high; i++) {
      let z = 0.0
      for (let k = low; k <= Math.min(j, high); k++) z += V[i][k] * H[k][j]
      V[i][j] = z
    }
  }
}

/**
 * cv::eigenNonSymmetric for a row-major n x n double matrix: returns eigenvalues (real parts,
 * sorted descending) and eigenvectors as rows of an n x n row-major matrix (row i belongs to
 * eigenvalue i).
 */
export function eigenNonSymmetric(M: Float64Array, n: number): { values: Float64Array; vectors: Float64Array } {
  const H: Float64Array[] = []
  const V: Float64Array[] = []
  for (let i = 0; i < n; i++) {
    H.push(Float64Array.from(M.subarray(i * n, i * n + n)))
    V.push(new Float64Array(n))
  }
  const d = new Float64Array(n)
  const e = new Float64Array(n)
  const ort = new Float64Array(n)
  orthes(n, H, V, ort)
  hqr2(n, H, V, d, e)

  // cv::sortIdx(SORT_EVERY_ROW | SORT_DESCENDING): std::sort ascending (insertion sort for
  // n <= 32, strict '<'), then the index list is reversed.
  const idx: number[] = []
  for (let i = 0; i < n; i++) idx.push(i)
  for (let i = 1; i < n; i++) {
    const v = idx[i]
    let j = i
    while (j > 0 && d[v] < d[idx[j - 1]]) {
      idx[j] = idx[j - 1]
      j--
    }
    idx[j] = v
  }
  idx.reverse()

  const values = new Float64Array(n)
  const vectors = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    values[i] = d[idx[i]]
    for (let j = 0; j < n; j++) vectors[i * n + j] = V[j][idx[i]]
  }
  return { values, vectors }
}

// ---------------------------------------------------------------------------------------------
// fitEllipse
// ---------------------------------------------------------------------------------------------

/**
 * getOfs(eps): Point2f(rng.uniform(-eps, eps), rng.uniform(-eps, eps)). The MSVC build evaluates
 * the constructor arguments right to left, so the y offset consumes the first draw (verified
 * against cv2: jittered line/duplicate-point fits match bit for bit only in this order).
 */
function getOfs(rng: CvRng, eps: number): [number, number] {
  const y = rng.uniform(-eps, eps)
  const x = rng.uniform(-eps, eps)
  return [x, y]
}

// ---------------------------------------------------------------------------------------------
// atan2 -- the MSVC CRT's atan2 agrees with the correctly rounded value on 99.75% of random
// arguments (measured against ucrtbase), V8's fdlibm port only on ~82%. fitEllipse feeds the
// result into float32 casts, so a 1 ulp double difference occasionally flips the last float bit.
// This computes the correctly rounded atan2 with BigInt fixed point arithmetic.
// ---------------------------------------------------------------------------------------------

const AT_F = 200n // fractional bits of the fixed point values
const AT_ONE = 1n << AT_F
let AT_PI: bigint | null = null

function bigSqrt(n: bigint): bigint {
  if (n < 2n) return n
  let x = 1n << BigInt((n.toString(2).length + 1) >> 1)
  for (;;) {
    const y = (x + n / x) >> 1n
    if (y >= x) return x
    x = y
  }
}

/** atan(1/k) in fixed point via the Gregory series. */
function atanInvFixed(k: bigint): bigint {
  const k2 = k * k
  let term = AT_ONE / k
  let sum = term
  let n = 1n
  let sign = -1n
  while (term !== 0n) {
    term /= k2
    n += 2n
    sum += (sign * term) / n
    sign = -sign
  }
  return sum
}

function atPi(): bigint {
  if (AT_PI === null) AT_PI = 4n * (4n * atanInvFixed(5n) - atanInvFixed(239n))
  return AT_PI
}

function decompose(v: number): [bigint, number] {
  // v = m * 2^e with integer m (v finite, non-zero, positive)
  const buf = new DataView(new ArrayBuffer(8))
  buf.setFloat64(0, v)
  const hi = buf.getUint32(0)
  const lo = buf.getUint32(4)
  const expBits = (hi >>> 20) & 0x7ff
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo)
  let e: number
  if (expBits === 0) e = -1074
  else {
    m |= 1n << 52n
    e = expBits - 1075
  }
  return [m, e]
}

export function crAtan2(y: number, x: number): number {
  if (!Number.isFinite(x) || !Number.isFinite(y) || x === 0 || y === 0) return Math.atan2(y, x)
  const ay = Math.abs(y)
  const ax = Math.abs(x)
  const ratio = ay / ax
  if (!(ratio > 2 ** -60 && ratio < 2 ** 60)) return Math.atan2(y, x)
  const [my, ey] = decompose(ay)
  const [mx, ex] = decompose(ax)
  // t = ay / ax in fixed point
  const sh = Number(AT_F) + ey - ex
  const t = sh >= 0 ? (my << BigInt(sh)) / mx : my / (mx << BigInt(-sh))
  // atan(t) for t in fixed point; use t <= 1 via reciprocal
  const inv = t > AT_ONE
  let u = inv ? (AT_ONE * AT_ONE) / t : t
  // three argument halvings: atan(u) = 2 atan(u / (1 + sqrt(1 + u^2)))
  for (let i = 0; i < 3; i++) u = (u << AT_F) / (AT_ONE + bigSqrt(AT_ONE * AT_ONE + u * u))
  const u2 = (u * u) >> AT_F
  let term = u
  let sum = u
  let n = 1n
  let sign = -1n
  while (term !== 0n) {
    term = (term * u2) >> AT_F
    n += 2n
    sum += (sign * term) / n
    sign = -sign
  }
  let a = sum << 3n
  const pi = atPi()
  if (inv) a = pi / 2n - a
  if (x < 0) a = pi - a
  if (y < 0) a = -a
  return Number(a) / 2 ** 200
}

function fitEllipseNoDirect(points: Points, rng: CvRng): RotatedRect {
  const n = points.length >> 1
  if (n < 5) throw new Error('There should be at least 5 points to fit the ellipse')

  const min_eps = 1e-8
  const ptsx = new Float64Array(n) // float32 values (Point2f copy)
  const ptsy = new Float64Array(n)
  const Ad = new Float64Array(n * 5)
  const bd = new Float64Array(n)
  let cx = 0 // Point2f c (float)
  let cy = 0
  for (let i = 0; i < n; i++) {
    const px = f32(points[2 * i])
    const py = f32(points[2 * i + 1])
    ptsx[i] = px
    ptsy[i] = py
    cx = f32(cx + px)
    cy = f32(cy + py)
  }
  cx = f32(cx / n)
  cy = f32(cy / n)

  let s = 0
  for (let i = 0; i < n; i++) {
    const px = f32(ptsx[i] - cx)
    const py = f32(ptsy[i] - cy)
    s += f32(Math.abs(px) + Math.abs(py))
  }
  const scale = 100 / (s > FLT_EPSILON ? s : FLT_EPSILON)

  const fill = (): void => {
    for (let i = 0; i < n; i++) {
      const px0 = f32(ptsx[i] - cx)
      const py0 = f32(ptsy[i] - cy)
      const px = px0 * scale
      const py = py0 * scale
      bd[i] = 10000.0
      Ad[i * 5] = -px * px
      Ad[i * 5 + 1] = -py * py
      Ad[i * 5 + 2] = -px * py
      Ad[i * 5 + 3] = px
      Ad[i * 5 + 4] = py
    }
  }
  const svd = (): { w: Float64Array; at: Float64Array; vt: Float64Array } => {
    const at = new Float64Array(5 * n)
    for (let i = 0; i < n; i++) for (let j = 0; j < 5; j++) at[j * n + i] = Ad[i * 5 + j]
    const w = new Float64Array(5)
    const vt = new Float64Array(25)
    jacobiSVD(at, w, vt, n, 5)
    return { w, at, vt }
  }

  fill()
  let r = svd()
  if (r.w[0] * FLT_EPSILON > r.w[4]) {
    const eps = f32((s / (n * 2)) * 1e-3)
    for (let i = 0; i < n; i++) {
      const [ox, oy] = getOfs(rng, eps)
      ptsx[i] = f32(ptsx[i] + ox)
      ptsy[i] = f32(ptsy[i] + oy)
    }
    fill()
    r = svd()
  }
  const gfp = new Float64Array(5)
  svBkSb1(n, 5, r.w, r.at, r.vt, bd, gfp)

  // centre of the conic
  const rp = new Float64Array(5)
  {
    const A2 = new Float64Array([2 * gfp[0], gfp[2], gfp[2], 2 * gfp[1]])
    const b2 = new Float64Array([gfp[3], gfp[4]])
    const x2 = solveSvd(A2, 2, 2, b2)
    rp[0] = x2[0]
    rp[1] = x2[1]
  }

  // re-fit for A - C with the centre
  const A3 = new Float64Array(n * 3)
  const b3 = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const px = f32(ptsx[i] - cx) * scale
    const py = f32(ptsy[i] - cy) * scale
    b3[i] = 1.0
    A3[i * 3] = (px - rp[0]) * (px - rp[0])
    A3[i * 3 + 1] = (py - rp[1]) * (py - rp[1])
    A3[i * 3 + 2] = (px - rp[0]) * (py - rp[1])
  }
  const g3 = solveSvd(A3, n, 3, b3)
  gfp[0] = g3[0]
  gfp[1] = g3[1]
  gfp[2] = g3[2]

  rp[4] = -0.5 * crAtan2(gfp[2], gfp[1] - gfp[0])
  let t: number
  if (Math.abs(gfp[2]) > min_eps) t = gfp[2] / Math.sin(-2.0 * rp[4])
  else t = gfp[1] - gfp[0]
  rp[2] = Math.abs(gfp[0] + gfp[1] - t)
  if (rp[2] > min_eps) rp[2] = Math.sqrt(2.0 / rp[2])
  rp[3] = Math.abs(gfp[0] + gfp[1] + t)
  if (rp[3] > min_eps) rp[3] = Math.sqrt(2.0 / rp[3])

  const centerX = f32(f32(rp[0] / scale) + cx)
  const centerY = f32(f32(rp[1] / scale) + cy)
  let width = f32((rp[2] * 2) / scale)
  let height = f32((rp[3] * 2) / scale)
  let angle = 0
  if (width > height) {
    const tmp = width
    width = height
    height = tmp
    angle = f32(90 + (rp[4] * 180) / CV_PI)
  }
  if (angle < -180) angle = f32(angle + 360)
  if (angle > 360) angle = f32(angle - 360)
  return [[centerX, centerY], [width, height], angle]
}

function fitEllipseDirect(points: Points, rng: CvRng): RotatedRect {
  const n = points.length >> 1
  if (n < 5) throw new Error('There should be at least 5 points to fit the ellipse')
  let eps = 0 // float

  let cx = 0
  let cy = 0
  for (let i = 0; i < n; i++) {
    cx += f32(points[2 * i])
    cy += f32(points[2 * i + 1])
  }
  cx /= n
  cy /= n

  let s = 0
  for (let i = 0; i < n; i++) {
    s += Math.abs(f32(points[2 * i]) - cx) + Math.abs(f32(points[2 * i + 1]) - cy)
  }
  const scale = 100 / (s > FLT_EPSILON ? s : FLT_EPSILON)

  const A = new Float64Array(n * 6)
  let D: Float64Array = new Float64Array(36)
  const T = new Float64Array(9)
  const M = new Float64Array(9)
  const Q = new Float64Array(3)
  const P = new Float64Array(3)
  const cond = new Float64Array(3)
  let Ts = 0
  let ev: { values: Float64Array; vectors: Float64Array } = { values: new Float64Array(3), vectors: new Float64Array(9) }
  let i = 0
  let iter = 0
  for (iter = 0; iter < 2; iter++) {
    for (let k = 0; k < n; k++) {
      const [dx, dy] = getOfs(rng, eps)
      const px = (f32(f32(points[2 * k]) + dx) - cx) * scale
      const py = (f32(f32(points[2 * k + 1]) + dy) - cy) * scale
      A[k * 6] = px * px
      A[k * 6 + 1] = px * py
      A[k * 6 + 2] = py * py
      A[k * 6 + 3] = px
      A[k * 6 + 4] = py
      A[k * 6 + 5] = 1.0
    }
    D = mulTransposedAtA(A, n, 6)
    const inv = 1.0 / n
    for (let k = 0; k < 36; k++) D[k] = D[k] * inv

    T[0] = D[5]*D[23]*D[28] - D[5]*D[22]*D[29] - D[4]*D[23]*D[34] +
      D[3]*D[29]*D[34] + D[4]*D[22]*D[35] - D[3]*D[28]*D[35]
    T[1] = D[11]*D[23]*D[28] - D[11]*D[22]*D[29] - D[10]*D[23]*D[34] +
      D[9]*D[29]*D[34] + D[10]*D[22]*D[35] - D[9]*D[28]*D[35]
    T[2] = D[17]*D[23]*D[28] - D[17]*D[22]*D[29] - D[16]*D[23]*D[34] +
      D[15]*D[29]*D[34] + D[16]*D[22]*D[35] - D[15]*D[28]*D[35]
    T[3] = D[5]*D[21]*D[29] - D[5]*D[23]*D[27] + D[4]*D[23]*D[33] -
      D[3]*D[29]*D[33] - D[4]*D[21]*D[35] + D[3]*D[27]*D[35]
    T[4] = D[11]*D[21]*D[29] - D[11]*D[23]*D[27] + D[10]*D[23]*D[33] -
      D[9]*D[29]*D[33] - D[10]*D[21]*D[35] + D[9]*D[27]*D[35]
    T[5] = D[17]*D[21]*D[29] - D[17]*D[23]*D[27] + D[16]*D[23]*D[33] -
      D[15]*D[29]*D[33] - D[16]*D[21]*D[35] + D[15]*D[27]*D[35]
    T[6] = D[5]*D[22]*D[27] - D[5]*D[21]*D[28] - D[4]*D[22]*D[33] +
      D[3]*D[28]*D[33] + D[4]*D[21]*D[34] - D[3]*D[27]*D[34]
    T[7] = D[11]*D[22]*D[27] - D[11]*D[21]*D[28] - D[10]*D[22]*D[33] +
      D[9]*D[28]*D[33] + D[10]*D[21]*D[34] - D[9]*D[27]*D[34]
    T[8] = D[17]*D[22]*D[27] - D[17]*D[21]*D[28] - D[16]*D[22]*D[33] +
      D[15]*D[28]*D[33] + D[16]*D[21]*D[34] - D[15]*D[27]*D[34]
    Ts = (-(D[23]*D[28]*D[33]) + D[22]*D[29]*D[33] + D[23]*D[27]*D[34] -
      D[21]*D[29]*D[34]  - D[22]*D[27]*D[35] + D[21]*D[28]*D[35])

    if (Math.abs(Ts) < DBL_EPSILON) {
      eps = f32((s / (n * 2)) * 1e-2)
      continue
    }

    M[0] = (D[12] + (D[15]*T[0] + D[16]*T[3] + D[17]*T[6])/Ts)/2.
    M[1] = (D[13] + (D[15]*T[1] + D[16]*T[4] + D[17]*T[7])/Ts)/2.
    M[2] = (D[14] + (D[15]*T[2] + D[16]*T[5] + D[17]*T[8])/Ts)/2.
    M[3] = -D[6] - (D[9]*T[0] + D[10]*T[3] + D[11]*T[6])/Ts
    M[4] = -D[7] - (D[9]*T[1] + D[10]*T[4] + D[11]*T[7])/Ts
    M[5] = -D[8] - (D[9]*T[2] + D[10]*T[5] + D[11]*T[8])/Ts
    M[6] = (D[0] + (D[3]*T[0] + D[4]*T[3] + D[5]*T[6])/Ts)/2.
    M[7] = (D[1] + (D[3]*T[1] + D[4]*T[4] + D[5]*T[7])/Ts)/2.
    M[8] = (D[2] + (D[3]*T[2] + D[4]*T[5] + D[5]*T[8])/Ts)/2.

    ev = eigenNonSymmetric(M, 3)
    const V = ev.vectors
    cond[0] = 4.0 * V[0] * V[2] - V[1] * V[1]
    cond[1] = 4.0 * V[3] * V[5] - V[4] * V[4]
    cond[2] = 4.0 * V[6] * V[8] - V[7] * V[7]
    if (cond[0] < cond[1]) {
      i = cond[1] < cond[2] ? 2 : 1
    } else {
      i = cond[0] < cond[2] ? 2 : 0
    }
    {
      const v0 = V[i * 3]
      const v1 = V[i * 3 + 1]
      const v2 = V[i * 3 + 2]
      const vnorm2 = v0 * v0 + v1 * v1 + v2 * v2
      if (cond[i] > 1e-6 * vnorm2) break
    }
    eps = f32((s / (n * 2)) * 1e-2)
  }

  if (iter < 2) {
    const V = ev.vectors
    let norm = Math.sqrt(V[i * 3] * V[i * 3] + V[i * 3 + 1] * V[i * 3 + 1] + V[i * 3 + 2] * V[i * 3 + 2])
    if ((V[i * 3] < 0.0 ? -1 : 1) * (V[i * 3 + 1] < 0.0 ? -1 : 1) * (V[i * 3 + 2] < 0.0 ? -1 : 1) <= 0.0) {
      norm = -1.0 * norm
    }
    P[0] = V[i * 3] / norm
    P[1] = V[i * 3 + 1] / norm
    P[2] = V[i * 3 + 2] / norm

    Q[0] = (T[0]*P[0] +T[1]*P[1] +T[2]*P[2] )/Ts
    Q[1] = (T[3]*P[0] +T[4]*P[1] +T[5]*P[2] )/Ts
    Q[2] = (T[6]*P[0] +T[7]*P[1] +T[8]*P[2] )/Ts
    const u1 = P[2]*Q[0]*Q[0] - P[1]*Q[0]*Q[1] + P[0]*Q[1]*Q[1] + P[1]*P[1]*Q[2]
    const u2 = P[0]*P[2]*Q[2]
    const l1 = Math.sqrt(P[1]*P[1] + (P[0] - P[2])*(P[0] - P[2]))
    const l2 = P[0] + P[2]
    const l3 = P[1]*P[1] - 4*P[0]*P[2]
    const p1 = 2*P[2]*Q[0] - P[1]*Q[1]
    const p2 = 2*P[0]*Q[1] - P[1]*Q[0]

    const x0 = p1 / l3 / scale + cx
    const y0 = p2 / l3 / scale + cy
    const a = (Math.sqrt(2.0) * Math.sqrt((u1 - 4.0 * u2) / ((l1 - l2) * l3))) / scale
    const b = (Math.sqrt(2.0) * Math.sqrt(-1.0 * ((u1 - 4.0 * u2) / ((l1 + l2) * l3)))) / scale
    let theta: number
    if (P[1] === 0) {
      if (P[0] < P[2]) theta = 0
      else theta = CV_PI / 2.0
    } else {
      theta = CV_PI / 2.0 + 0.5 * crAtan2(P[1], P[0] - P[2])
    }

    let width = f32(2.0 * a)
    let height = f32(2.0 * b)
    let angle: number
    if (width > height) {
      const tmp = width
      width = height
      height = tmp
      angle = f32((90 + (theta * 180) / CV_PI) % 180.0)
    } else {
      angle = f32(((theta * 180) / CV_PI) % 180.0)
    }
    return [[f32(x0), f32(y0)], [width, height], angle]
  }
  return fitEllipseNoDirect(points, rng)
}

/** cv2.fitEllipse(points) for an int32 point list (n >= 5). Uses and advances `rng`. */
export function fitEllipse(points: Points, rng: CvRng): RotatedRect {
  const n = points.length >> 1
  return n === 5 ? fitEllipseDirect(points, rng) : fitEllipseNoDirect(points, rng)
}

// ---------------------------------------------------------------------------------------------
// ellipse2Poly
// ---------------------------------------------------------------------------------------------

const SIN_TABLE = new Float32Array([
  0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565, 0.0871557,
  0.1045285, 0.1218693, 0.1391731, 0.1564345, 0.1736482, 0.1908090,
  0.2079117, 0.2249511, 0.2419219, 0.2588190, 0.2756374, 0.2923717,
  0.3090170, 0.3255682, 0.3420201, 0.3583679, 0.3746066, 0.3907311,
  0.4067366, 0.4226183, 0.4383711, 0.4539905, 0.4694716, 0.4848096,
  0.5000000, 0.5150381, 0.5299193, 0.5446390, 0.5591929, 0.5735764,
  0.5877853, 0.6018150, 0.6156615, 0.6293204, 0.6427876, 0.6560590,
  0.6691306, 0.6819984, 0.6946584, 0.7071068, 0.7193398, 0.7313537,
  0.7431448, 0.7547096, 0.7660444, 0.7771460, 0.7880108, 0.7986355,
  0.8090170, 0.8191520, 0.8290376, 0.8386706, 0.8480481, 0.8571673,
  0.8660254, 0.8746197, 0.8829476, 0.8910065, 0.8987940, 0.9063078,
  0.9135455, 0.9205049, 0.9271839, 0.9335804, 0.9396926, 0.9455186,
  0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957, 0.9743701,
  0.9781476, 0.9816272, 0.9848078, 0.9876883, 0.9902681, 0.9925462,
  0.9945219, 0.9961947, 0.9975641, 0.9986295, 0.9993908, 0.9998477,
  1.0000000, 0.9998477, 0.9993908, 0.9986295, 0.9975641, 0.9961947,
  0.9945219, 0.9925462, 0.9902681, 0.9876883, 0.9848078, 0.9816272,
  0.9781476, 0.9743701, 0.9702957, 0.9659258, 0.9612617, 0.9563048,
  0.9510565, 0.9455186, 0.9396926, 0.9335804, 0.9271839, 0.9205049,
  0.9135455, 0.9063078, 0.8987940, 0.8910065, 0.8829476, 0.8746197,
  0.8660254, 0.8571673, 0.8480481, 0.8386706, 0.8290376, 0.8191520,
  0.8090170, 0.7986355, 0.7880108, 0.7771460, 0.7660444, 0.7547096,
  0.7431448, 0.7313537, 0.7193398, 0.7071068, 0.6946584, 0.6819984,
  0.6691306, 0.6560590, 0.6427876, 0.6293204, 0.6156615, 0.6018150,
  0.5877853, 0.5735764, 0.5591929, 0.5446390, 0.5299193, 0.5150381,
  0.5000000, 0.4848096, 0.4694716, 0.4539905, 0.4383711, 0.4226183,
  0.4067366, 0.3907311, 0.3746066, 0.3583679, 0.3420201, 0.3255682,
  0.3090170, 0.2923717, 0.2756374, 0.2588190, 0.2419219, 0.2249511,
  0.2079117, 0.1908090, 0.1736482, 0.1564345, 0.1391731, 0.1218693,
  0.1045285, 0.0871557, 0.0697565, 0.0523360, 0.0348995, 0.0174524,
  0.0000000, -0.0174524, -0.0348995, -0.0523360, -0.0697565, -0.0871557,
  -0.1045285, -0.1218693, -0.1391731, -0.1564345, -0.1736482, -0.1908090,
  -0.2079117, -0.2249511, -0.2419219, -0.2588190, -0.2756374, -0.2923717,
  -0.3090170, -0.3255682, -0.3420201, -0.3583679, -0.3746066, -0.3907311,
  -0.4067366, -0.4226183, -0.4383711, -0.4539905, -0.4694716, -0.4848096,
  -0.5000000, -0.5150381, -0.5299193, -0.5446390, -0.5591929, -0.5735764,
  -0.5877853, -0.6018150, -0.6156615, -0.6293204, -0.6427876, -0.6560590,
  -0.6691306, -0.6819984, -0.6946584, -0.7071068, -0.7193398, -0.7313537,
  -0.7431448, -0.7547096, -0.7660444, -0.7771460, -0.7880108, -0.7986355,
  -0.8090170, -0.8191520, -0.8290376, -0.8386706, -0.8480481, -0.8571673,
  -0.8660254, -0.8746197, -0.8829476, -0.8910065, -0.8987940, -0.9063078,
  -0.9135455, -0.9205049, -0.9271839, -0.9335804, -0.9396926, -0.9455186,
  -0.9510565, -0.9563048, -0.9612617, -0.9659258, -0.9702957, -0.9743701,
  -0.9781476, -0.9816272, -0.9848078, -0.9876883, -0.9902681, -0.9925462,
  -0.9945219, -0.9961947, -0.9975641, -0.9986295, -0.9993908, -0.9998477,
  -1.0000000, -0.9998477, -0.9993908, -0.9986295, -0.9975641, -0.9961947,
  -0.9945219, -0.9925462, -0.9902681, -0.9876883, -0.9848078, -0.9816272,
  -0.9781476, -0.9743701, -0.9702957, -0.9659258, -0.9612617, -0.9563048,
  -0.9510565, -0.9455186, -0.9396926, -0.9335804, -0.9271839, -0.9205049,
  -0.9135455, -0.9063078, -0.8987940, -0.8910065, -0.8829476, -0.8746197,
  -0.8660254, -0.8571673, -0.8480481, -0.8386706, -0.8290376, -0.8191520,
  -0.8090170, -0.7986355, -0.7880108, -0.7771460, -0.7660444, -0.7547096,
  -0.7431448, -0.7313537, -0.7193398, -0.7071068, -0.6946584, -0.6819984,
  -0.6691306, -0.6560590, -0.6427876, -0.6293204, -0.6156615, -0.6018150,
  -0.5877853, -0.5735764, -0.5591929, -0.5446390, -0.5299193, -0.5150381,
  -0.5000000, -0.4848096, -0.4694716, -0.4539905, -0.4383711, -0.4226183,
  -0.4067366, -0.3907311, -0.3746066, -0.3583679, -0.3420201, -0.3255682,
  -0.3090170, -0.2923717, -0.2756374, -0.2588190, -0.2419219, -0.2249511,
  -0.2079117, -0.1908090, -0.1736482, -0.1564345, -0.1391731, -0.1218693,
  -0.1045285, -0.0871557, -0.0697565, -0.0523360, -0.0348995, -0.0174524,
  -0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565, 0.0871557,
  0.1045285, 0.1218693, 0.1391731, 0.1564345, 0.1736482, 0.1908090,
  0.2079117, 0.2249511, 0.2419219, 0.2588190, 0.2756374, 0.2923717,
  0.3090170, 0.3255682, 0.3420201, 0.3583679, 0.3746066, 0.3907311,
  0.4067366, 0.4226183, 0.4383711, 0.4539905, 0.4694716, 0.4848096,
  0.5000000, 0.5150381, 0.5299193, 0.5446390, 0.5591929, 0.5735764,
  0.5877853, 0.6018150, 0.6156615, 0.6293204, 0.6427876, 0.6560590,
  0.6691306, 0.6819984, 0.6946584, 0.7071068, 0.7193398, 0.7313537,
  0.7431448, 0.7547096, 0.7660444, 0.7771460, 0.7880108, 0.7986355,
  0.8090170, 0.8191520, 0.8290376, 0.8386706, 0.8480481, 0.8571673,
  0.8660254, 0.8746197, 0.8829476, 0.8910065, 0.8987940, 0.9063078,
  0.9135455, 0.9205049, 0.9271839, 0.9335804, 0.9396926, 0.9455186,
  0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957, 0.9743701,
  0.9781476, 0.9816272, 0.9848078, 0.9876883, 0.9902681, 0.9925462,
  0.9945219, 0.9961947, 0.9975641, 0.9986295, 0.9993908, 0.9998477,
  1.0000000,
])

/** cvRound: round half to even (lrint). */
function cvRound(v: number): number {
  const r = Math.round(v)
  return Math.abs(v - Math.trunc(v)) === 0.5 && r % 2 !== 0 ? r - 1 : r
}

/**
 * cv2.ellipse2Poly((cx, cy), (ax, ay), angle, arcStart, arcEnd, delta) with
 * integer arguments (the overload homr uses). Flat int32 [x0,y0,...].
 */
export function ellipse2Poly(
  cx: number,
  cy: number,
  ax: number,
  ay: number,
  angle: number,
  arcStart: number,
  arcEnd: number,
  delta: number,
): Int32Array {
  if (!(0 < delta && delta <= 180)) throw new Error('ellipse2Poly: 0 < delta <= 180 required')
  while (angle < 0) angle += 360
  while (angle > 360) angle -= 360

  if (arcStart > arcEnd) {
    const t = arcStart
    arcStart = arcEnd
    arcEnd = t
  }
  while (arcStart < 0) {
    arcStart += 360
    arcEnd += 360
  }
  while (arcEnd > 360) {
    arcEnd -= 360
    arcStart -= 360
  }
  if (arcEnd - arcStart > 360) {
    arcStart = 0
    arcEnd = 360
  }
  // sincos(angle, alpha, beta)
  const a0 = angle + (angle < 0 ? 360 : 0)
  const beta = SIN_TABLE[a0]
  const alpha = SIN_TABLE[450 - a0]

  const px: number[] = []
  const py: number[] = []
  for (let i = arcStart; i < arcEnd + delta; i += delta) {
    let ang = i
    if (ang > arcEnd) ang = arcEnd
    if (ang < 0) ang += 360
    const x = ax * SIN_TABLE[450 - ang]
    const y = ay * SIN_TABLE[ang]
    px.push(cx + x * alpha - y * beta)
    py.push(cy + x * beta + y * alpha)
  }
  if (px.length === 1) {
    px.push(cx)
    py.push(cy)
    // pts.assign(2, center): the Point2d overload; rounding below is exact for integers
  }

  const out: number[] = []
  let prevX = -2147483648
  let prevY = -2147483648
  for (let i = 0; i < px.length; i++) {
    const x = cvRound(px[i])
    const y = cvRound(py[i])
    if (x !== prevX || y !== prevY) {
      out.push(x, y)
      prevX = x
      prevY = y
    }
  }
  if (out.length === 2) out.push(cx, cy)
  return Int32Array.from(out)
}
