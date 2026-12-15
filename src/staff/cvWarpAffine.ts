/**
 * cv2.getAffineTransform + cv2.warpAffine(INTER_LINEAR, BORDER_CONSTANT) for
 * 8-bit single-channel images, bit-exact with opencv-python 5.0.0 (x64, AVX2 dispatch).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission:
 * homr/staff_dewarping.py (PiecewiseAffineTransform.estimate / warp_image).
 *
 * Port of OpenCV 5.0.0 modules/geometry/src/geometry.cpp (getAffineTransform),
 * modules/core/src/lapack.cpp (solve, DECOMP_LU) + modules/core/src/matrix_decomp.cpp (LUImpl),
 * modules/imgproc/src/imgwarp.cpp (warpAffine, hal::warpAffine),
 * modules/imgproc/src/warp_kernels.simd.hpp (warpAffineLinearInvoker_8UC1),
 * warp_common.vector.hpp / warp_common.scalar.hpp (Apache-2.0).
 *
 * Facts verified against the reference build (see tests/homr-staff-warpaffine.spec.ts):
 *  - cv2.getDefaultAlgorithmHint() == ALGO_HINT_ACCURATE, so the exact (non-"Approx") 8UC1 kernel runs.
 *  - getAffineTransform: 6x6 LU (partial pivoting, double, no FMA: core is baseline SSE).
 *  - warpAffine: M is inverted in double, cast to float32; coordinates in float32.
 *    SIMD body (16 pixels per iteration, x <= dstW-16): sx = fma(M0, x, float(y*M1+M2)),
 *    interpolation with true float32 FMAs. Scalar tail (the remaining < 16 pixels of each
 *    row): sx = x*M0 + y*M1 + M2, interpolation (see FMA_* flags below for what was measured).
 */
import type { GrayImage } from '../pre/types'
import { roundHalfEven } from '../pre/types'

const fr = Math.fround

// ---------------------------------------------------------------------------------------------
// exact float32 fused multiply-add
// ---------------------------------------------------------------------------------------------
const f64 = new Float64Array(1)
const u32 = new Uint32Array(f64.buffer)

/**
 * fma(a, b, c) in float32 with a single rounding (a, b, c float32 values).
 * a*b is exact in float64 (24+24 bit mantissas); s = p + c may be inexact, which would make
 * fround(s) a double rounding. TwoSum recovers the error; when inexact we round s to odd
 * (force the sticky bit) so that the final float32 rounding is the correctly rounded one.
 */
export function fma32(a: number, b: number, c: number): number {
  const p = a * b
  const s = p + c
  const bb = s - p
  const err = p - (s - bb) + (c - bb)
  if (err === 0 || !Number.isFinite(s)) return fr(s)
  f64[0] = s
  if ((u32[0] & 1) === 0) {
    // low mantissa bit even: step one double ulp toward the true value => odd
    // (increment of the 64-bit pattern moves away from zero)
    const away = (err > 0) === (s > 0)
    if (away) {
      u32[0] = (u32[0] + 1) >>> 0
      if (u32[0] === 0) u32[1] = (u32[1] + 1) >>> 0
    } else {
      if (u32[0] === 0) u32[1] = (u32[1] - 1) >>> 0
      u32[0] = (u32[0] - 1) >>> 0
    }
    return fr(f64[0])
  }
  return fr(s)
}

// ---------------------------------------------------------------------------------------------
// cv2.getAffineTransform
// ---------------------------------------------------------------------------------------------
const DBL_EPSILON = 2.220446049250313e-16

/**
 * cv2.getAffineTransform(src, dst) for float32 point triples. src/dst flat
 * [x0,y0,x1,y1,x2,y2]. Returns the 2x3 matrix row-major, float64, length 6.
 *
 * Singular system (a pivot < DBL_EPSILON*100): cv::solve returns false, zero-fills its result
 * ("if (!result) dst = Scalar(0)") and getAffineTransform ignores the status, so Python receives
 * an all-zero matrix and no cv2.error. This port returns zeros too.
 */
export function cvGetAffineTransform(src: ArrayLike<number>, dst: ArrayLike<number>): Float64Array {
  const a = new Float64Array(36)
  const b = new Float64Array(6)
  for (let i = 0; i < 3; i++) {
    const j = i * 12
    const k = i * 12 + 6
    const sx = fr(src[2 * i])
    const sy = fr(src[2 * i + 1])
    a[j] = a[k + 3] = sx
    a[j + 1] = a[k + 4] = sy
    a[j + 2] = a[k + 5] = 1
    a[j + 3] = a[j + 4] = a[j + 5] = 0
    a[k] = a[k + 1] = a[k + 2] = 0
    b[i * 2] = fr(dst[2 * i])
    b[i * 2 + 1] = fr(dst[2 * i + 1])
  }
  if (!luSolve6(a, b)) b.fill(0)
  return b
}

/** matrix_decomp.cpp LUImpl for m=6, n=1 (b is overwritten with the solution). */
function luSolve6(A: Float64Array, b: Float64Array): boolean {
  const m = 6
  const eps = DBL_EPSILON * 100
  for (let i = 0; i < m; i++) {
    let k = i
    for (let j = i + 1; j < m; j++) if (Math.abs(A[j * m + i]) > Math.abs(A[k * m + i])) k = j
    if (Math.abs(A[k * m + i]) < eps) return false
    if (k !== i) {
      for (let j = i; j < m; j++) {
        const t = A[i * m + j]
        A[i * m + j] = A[k * m + j]
        A[k * m + j] = t
      }
      const t = b[i]
      b[i] = b[k]
      b[k] = t
    }
    const d = -1 / A[i * m + i]
    for (let j = i + 1; j < m; j++) {
      const alpha = A[j * m + i] * d
      for (let kk = i + 1; kk < m; kk++) A[j * m + kk] += alpha * A[i * m + kk]
      b[j] += alpha * b[i]
    }
  }
  for (let i = m - 1; i >= 0; i--) {
    let s = b[i]
    for (let k = i + 1; k < m; k++) s -= A[i * m + k] * b[k]
    b[i] = s / A[i * m + i]
  }
  return true
}

// ---------------------------------------------------------------------------------------------
// cv2.warpAffine (INTER_LINEAR, BORDER_CONSTANT, uint8 x 1 channel)
// ---------------------------------------------------------------------------------------------

/** Whether the compiler contracted the scalar-tail float expressions to FMA (measured, see spec). */
export interface WarpVariant {
  /** scalar tail: sx = x*M0 + y*M1 + M2 contraction: 0 none, 1 fma(x,M0, y*M1), 2 fma(y,M1, x*M0) */
  tailCoord: 0 | 1 | 2
  /** vector setup M_x = float(y*M1 + M2) uses fma(y, M1, M2) */
  vecSetupFma: boolean
  /** scalar tail interpolation v = p00 + s*(p01-p00) uses fma */
  tailInterpFma: boolean
  /** vector body uses real FMA for coordinates + interpolation (AVX2 dispatch has FMA3) */
  vecFma: boolean
}

export const WARP_VARIANT: WarpVariant = {
  tailCoord: 0,
  vecSetupFma: false,
  tailInterpFma: false,
  vecFma: true,
}

const INT_MIN = -2147483648

/** v_floor(float32) -> int32 (cvtps_epi32 of floor): out-of-range/NaN gives INT_MIN. */
function floorI32(v: number): number {
  const f = Math.floor(v)
  return f >= 2147483648 || f < INT_MIN || f !== f ? INT_MIN : f
}

/**
 * cv2.warpAffine(src, M, (dstW, dstH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
 * borderValue=borderValue) for single-channel uint8. M = forward 2x3 matrix (no WARP_INVERSE_MAP).
 */
export function cvWarpAffineLinear(
  src: GrayImage,
  M: ArrayLike<number>,
  dstW: number,
  dstH: number,
  borderValue: number,
  variant: WarpVariant = WARP_VARIANT,
): GrayImage {
  const dst = new Uint8Array(dstW * dstH)
  const srcData = src.data
  const srcCols = src.width
  const srcRows = src.height
  const srcStep = srcCols

  // cv::warpAffine: invert in double
  const m = [M[0], M[1], M[2], M[3], M[4], M[5]]
  let D = m[0] * m[4] - m[1] * m[3]
  D = D !== 0 ? 1 / D : 0
  const A11 = m[4] * D
  const A22 = m[0] * D
  m[0] = A11
  m[1] *= -D
  m[3] *= -D
  m[4] = A22
  const b1 = -m[0] * m[2] - m[1] * m[5]
  const b2 = -m[3] * m[2] - m[4] * m[5]
  m[2] = b1
  m[5] = b2
  // kernel: float M[i] = (float) dM[i]
  const M0 = fr(m[0])
  const M1 = fr(m[1])
  const M2 = fr(m[2])
  const M3 = fr(m[3])
  const M4 = fr(m[4])
  const M5 = fr(m[5])
  // saturate_cast<uint8_t>(double)
  const bvr = roundHalfEven(borderValue)
  const bval = bvr < 0 ? 0 : bvr > 255 ? 255 : bvr

  const UF = 16
  const vecFma = variant.vecFma

  const pixel = (ix: number, iy: number): number =>
    ix >>> 0 < srcCols >>> 0 && iy >>> 0 < srcRows >>> 0 ? srcData[iy * srcStep + ix] : bval

  for (let y = 0; y < dstH; y++) {
    const row = y * dstW
    let x = 0

    // ---- SIMD body: 16 pixels per iteration
    if (dstW >= UF) {
      const mxv = variant.vecSetupFma ? fma32(y, M1, M2) : fr(fr(y * M1) + M2)
      const myv = variant.vecSetupFma ? fma32(y, M4, M5) : fr(fr(y * M4) + M5)
      for (; x <= dstW - UF; x += UF) {
        for (let l = 0; l < UF; l++) {
          const xf = x + l
          let sx: number
          let sy: number
          if (vecFma) {
            sx = fma32(M0, xf, mxv)
            sy = fma32(M3, xf, myv)
          } else {
            sx = fr(fr(M0 * xf) + mxv)
            sy = fr(fr(M3 * xf) + myv)
          }
          const ix = floorI32(sx)
          const iy = floorI32(sy)
          const fx = fr(sx - fr(ix))
          const fy = fr(sy - fr(iy))
          const p00 = pixel(ix, iy)
          const p01 = pixel(ix + 1, iy)
          const p10 = pixel(ix, iy + 1)
          const p11 = pixel(ix + 1, iy + 1)
          let v0: number
          let v1: number
          if (vecFma) {
            v0 = fma32(fx, p01 - p00, p00)
            v1 = fma32(fx, p11 - p10, p10)
            v0 = fma32(fy, fr(v1 - v0), v0)
          } else {
            v0 = fr(p00 + fr(fx * (p01 - p00)))
            v1 = fr(p10 + fr(fx * (p11 - p10)))
            v0 = fr(v0 + fr(fy * fr(v1 - v0)))
          }
          dst[row + xf] = sat8(v0)
        }
      }
    }

    // ---- scalar tail
    for (; x < dstW; x++) {
      let sx: number
      let sy: number
      const t = variant.tailCoord
      if (t === 0) {
        sx = fr(fr(fr(x * M0) + fr(y * M1)) + M2)
        sy = fr(fr(fr(x * M3) + fr(y * M4)) + M5)
      } else if (t === 1) {
        sx = fr(fma32(x, M0, fr(y * M1)) + M2)
        sy = fr(fma32(x, M3, fr(y * M4)) + M5)
      } else {
        sx = fr(fma32(y, M1, fr(x * M0)) + M2)
        sy = fr(fma32(y, M4, fr(x * M3)) + M5)
      }
      const ix = floorI32(sx)
      const iy = floorI32(sy)
      const fx = fr(sx - fr(ix))
      const fy = fr(sy - fr(iy))
      // entirely outside: constant border, no interpolation
      if (((ix + 1) >>> 0) >= ((srcCols + 1) >>> 0) || ((iy + 1) >>> 0) >= ((srcRows + 1) >>> 0)) {
        dst[row + x] = bval
        continue
      }
      const p00 = pixel(ix, iy)
      const p01 = pixel(ix + 1, iy)
      const p10 = pixel(ix, iy + 1)
      const p11 = pixel(ix + 1, iy + 1)
      let v0: number
      let v1: number
      if (variant.tailInterpFma) {
        v0 = fma32(fx, p01 - p00, p00)
        v1 = fma32(fx, p11 - p10, p10)
        v0 = fma32(fy, fr(v1 - v0), v0)
      } else {
        v0 = fr(p00 + fr(fx * (p01 - p00)))
        v1 = fr(p10 + fr(fx * (p11 - p10)))
        v0 = fr(v0 + fr(fy * fr(v1 - v0)))
      }
      dst[row + x] = sat8(v0)
    }
  }
  return { data: dst, width: dstW, height: dstH }
}

/** saturate_cast<uint8_t>(float): cvRound (half-even) then clamp. */
function sat8(v: number): number {
  const r = roundHalfEven(v)
  return r < 0 ? 0 : r > 255 ? 255 : r
}
