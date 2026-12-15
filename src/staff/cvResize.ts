/**
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/staff_parsing.py (prepare_staff_image,
 * center_image_on_canvas — the `cv2.resize(img, (w, h))` calls).
 *
 * Port of OpenCV 5.0.0 modules/imgproc/src/resize.cpp (Apache-2.0):
 * cv::resize / cv::hal::resize, INTER_LINEAR (the default), CV_8UC1.
 *
 * Code path taken on this build (opencv-python 5.0.0, x86-64):
 *  - dsize == ssize                 -> plain copy.
 *  - CALL_HAL / IPP: no override for 8-bit linear (ipp_resize returns false
 *    unless useIPP_NotExact()), so the generic OpenCV code runs.
 *  - exact 2x down on both axes     -> INTER_AREA fast path:
 *    (a+b+c+d+2)>>2 per 2x2 block.
 *  - otherwise resizeGeneric_<HResizeLinear<uchar,int,short,2048>,
 *    VResizeLinear<..., FixedPtCast<int,uchar,22>>>: float32 source-position
 *    maths, 11-bit fixed-point coefficients (saturate_cast<short>(c*2048)),
 *    horizontal pass in int32, vertical pass
 *    ((b0*(S0>>4))>>16 + (b1*(S1>>4))>>16 + 2)>>2.
 *    SIMD (HResizeLinearVecU8_X4 / VResizeLinearVec_32s8u) and the scalar
 *    tails compute the same integers; the only difference is the final
 *    narrowing: SIMD saturates to 0..255, the scalar tail wraps (uchar()).
 *    The 128-bit baseline build processes 16-wide, then 8-wide chunks with
 *    saturation; the remainder wraps. Row stripes (parallel_for_) never
 *    affect values.
 */
import { roundHalfEven, type GrayImage } from '../pre/types'

const COEF_BITS = 11
const COEF_SCALE = 1 << COEF_BITS // 2048
const f32 = Math.fround

/** cv::saturate_cast<short>(float) */
function satShort(v: number): number {
  const r = roundHalfEven(v)
  return r < -32768 ? -32768 : r > 32767 ? 32767 : r
}

/** cv2.resize(src, (dstW, dstH)) — default interpolation INTER_LINEAR — for single-channel uint8, bit-exact with opencv-python 5.0.0 on this machine. */
export function cvResizeLinear(src: GrayImage, dstW: number, dstH: number): GrayImage {
  const sw = src.width
  const sh = src.height
  if (!(sw > 0 && sh > 0 && dstW > 0 && dstH > 0)) throw new Error('cvResizeLinear: empty size')
  if (sw === dstW && sh === dstH) {
    return { data: src.data.slice(0, sw * sh), width: sw, height: sh }
  }
  const invX = dstW / sw
  const invY = dstH / sh
  const scaleX = 1 / invX
  const scaleY = 1 / invY
  const iscaleX = roundHalfEven(scaleX)
  const iscaleY = roundHalfEven(scaleY)
  const isAreaFast = Math.abs(scaleX - iscaleX) < Number.EPSILON && Math.abs(scaleY - iscaleY) < Number.EPSILON
  const out = new Uint8Array(dstW * dstH)
  const s = src.data

  if (isAreaFast && iscaleX === 2 && iscaleY === 2) {
    // resizeAreaFast_<uchar,int>, scale 2x2, cn=1. dst dims are exactly src/2.
    for (let dy = 0; dy < dstH; dy++) {
      const r0 = dy * 2 * sw
      const r1 = r0 + sw
      const o = dy * dstW
      for (let dx = 0; dx < dstW; dx++) {
        const i = dx * 2
        out[o + dx] = (s[r0 + i] + s[r0 + i + 1] + s[r1 + i] + s[r1 + i + 1] + 2) >> 2
      }
    }
    return { data: out, width: dstW, height: dstH }
  }

  // ---- coefficient tables (resize.cpp hal::resize) ----
  let xmax = dstW
  const xofs = new Int32Array(dstW)
  const ialpha = new Int16Array(dstW * 2)
  for (let dx = 0; dx < dstW; dx++) {
    let fx = f32((dx + 0.5) * scaleX - 0.5)
    let sx = Math.floor(fx)
    fx = f32(fx - sx)
    if (sx < 0) {
      fx = 0
      sx = 0
    }
    if (sx + 1 >= sw) {
      xmax = Math.min(xmax, dx)
      if (sx >= sw - 1) {
        fx = 0
        sx = sw - 1
      }
    }
    xofs[dx] = sx
    ialpha[dx * 2] = satShort(f32(f32(1 - fx) * COEF_SCALE))
    ialpha[dx * 2 + 1] = satShort(f32(fx * COEF_SCALE))
  }
  const yofs = new Int32Array(dstH)
  const ibeta = new Int16Array(dstH * 2)
  for (let dy = 0; dy < dstH; dy++) {
    let fy = f32((dy + 0.5) * scaleY - 0.5)
    const sy = Math.floor(fy)
    fy = f32(fy - sy)
    yofs[dy] = sy
    ibeta[dy * 2] = satShort(f32(f32(1 - fy) * COEF_SCALE))
    ibeta[dy * 2 + 1] = satShort(f32(fy * COEF_SCALE))
  }

  // ---- resizeGeneric_: horizontal pass per needed source row (cached), vertical pass ----
  const hcache = new Map<number, Int32Array>()
  const hrow = (sy: number): Int32Array => {
    let r = hcache.get(sy)
    if (r) return r
    r = new Int32Array(dstW)
    const base = sy * sw
    for (let dx = 0; dx < xmax; dx++) {
      const sx = base + xofs[dx]
      r[dx] = s[sx] * ialpha[dx * 2] + s[sx + 1] * ialpha[dx * 2 + 1]
    }
    for (let dx = xmax; dx < dstW; dx++) r[dx] = s[base + xofs[dx]] * COEF_SCALE
    hcache.set(sy, r)
    if (hcache.size > 4) hcache.delete(hcache.keys().next().value as number)
    return r
  }
  // SIMD part saturates, scalar tail wraps (uchar() of an int); 128-bit build: 16-wide then 8-wide.
  const vecEnd16 = dstW - (dstW % 16)
  const vecEnd = vecEnd16 + (dstW - vecEnd16 >= 8 ? 8 : 0)
  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = yofs[dy]
    const ra = hrow(Math.min(Math.max(sy0, 0), sh - 1))
    const rb = hrow(Math.min(Math.max(sy0 + 1, 0), sh - 1))
    const b0 = ibeta[dy * 2]
    const b1 = ibeta[dy * 2 + 1]
    const o = dy * dstW
    for (let x = 0; x < dstW; x++) {
      const v = (((b0 * (ra[x] >> 4)) >> 16) + ((b1 * (rb[x] >> 4)) >> 16) + 2) >> 2
      out[o + x] = x < vecEnd ? (v < 0 ? 0 : v > 255 ? 255 : v) : v & 255
    }
  }
  return { data: out, width: dstW, height: dstH }
}
