/**
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/resize.py (calc_target_image_size, resize_image).
 * Reproduces Pillow 12.3.0 Image.resize(..., BICUBIC) on 3-channel 8-bit
 * images bit-exactly (two-pass separable convolution, 22-bit fixed point).
 */
import { roundHalfEven, type BgrImage } from './types'

const TARGET_WIDTH = 1920
const PRECISION_BITS = 22
const ONE = 1 << PRECISION_BITS // 4194304
const HALF = 1 << (PRECISION_BITS - 1)

/** Python 3 round() (half to even). */
export function pyRound(x: number): number {
  return roundHalfEven(x)
}

/** homr calc_target_image_size. */
export function calcTargetImageSize(width: number, height: number): [number, number] {
  if (width === TARGET_WIDTH) return [width, height]
  const ratio = TARGET_WIDTH / width
  return [TARGET_WIDTH, pyRound(height * ratio)]
}

function bicubic(x: number): number {
  const a = -0.5
  x = Math.abs(x)
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a
  return 0
}

interface Coeffs {
  /** per output index: first source index */
  xmin: Int32Array
  /** per output index: tap count */
  n: Int32Array
  /** per output index: offset into `fixed` */
  off: Int32Array
  fixed: Int32Array
}

function precomputeCoeffs(inSize: number, outSize: number): Coeffs {
  const scale = inSize / outSize
  const fs = Math.max(scale, 1)
  const support = 2.0 * fs
  const ss = 1 / fs
  const xminA = new Int32Array(outSize)
  const nA = new Int32Array(outSize)
  const offA = new Int32Array(outSize)
  const maxTaps = Math.ceil(support) * 2 + 1
  const fixed = new Int32Array(outSize * maxTaps)
  const k = new Float64Array(maxTaps)
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale
    let xmin = Math.trunc(center - support + 0.5)
    if (xmin < 0) xmin = 0
    let xmax = Math.trunc(center + support + 0.5)
    if (xmax > inSize) xmax = inSize
    const n = xmax - xmin
    let ww = 0
    for (let x = 0; x < n; x++) {
      const v = bicubic((x + xmin - center + 0.5) * ss)
      k[x] = v
      ww += v
    }
    if (ww !== 0) for (let x = 0; x < n; x++) k[x] = k[x] / ww
    const base = xx * maxTaps
    for (let x = 0; x < n; x++) {
      const v = k[x]
      fixed[base + x] = v < 0 ? Math.trunc(-0.5 + v * ONE) : Math.trunc(0.5 + v * ONE)
    }
    xminA[xx] = xmin
    nA[xx] = n
    offA[xx] = base
  }
  return { xmin: xminA, n: nA, off: offA, fixed }
}

function clip8(s: number): number {
  return s >= 1073741824 ? 255 : s <= 0 ? 0 : s >> PRECISION_BITS
}

/** Pillow Image.resize(size, BICUBIC) for 3-channel uint8. */
export function pilResizeBicubic(img: BgrImage, outW: number, outH: number): BgrImage {
  const { width: inW, height: inH, data: src } = img
  if (outW === inW && outH === inH) return { data: src.slice(), width: inW, height: inH }

  let cur: Uint8Array = src
  let curW = inW

  if (outW !== inW) {
    const c = precomputeCoeffs(inW, outW)
    const tmp = new Uint8Array(inH * outW * 3)
    for (let y = 0; y < inH; y++) {
      const rowIn = y * inW * 3
      let o = y * outW * 3
      for (let x = 0; x < outW; x++) {
        const n = c.n[x]
        const off = c.off[x]
        let p = rowIn + c.xmin[x] * 3
        let s0 = HALF
        let s1 = HALF
        let s2 = HALF
        for (let t = 0; t < n; t++, p += 3) {
          const w = c.fixed[off + t]
          s0 += src[p] * w
          s1 += src[p + 1] * w
          s2 += src[p + 2] * w
        }
        tmp[o++] = clip8(s0)
        tmp[o++] = clip8(s1)
        tmp[o++] = clip8(s2)
      }
    }
    cur = tmp
    curW = outW
  }

  if (outH === inH) return { data: cur === src ? src.slice() : cur, width: outW, height: outH }

  const c = precomputeCoeffs(inH, outH)
  const out = new Uint8Array(outH * curW * 3)
  const stride = curW * 3
  const acc = new Float64Array(stride)
  for (let y = 0; y < outH; y++) {
    const n = c.n[y]
    const off = c.off[y]
    const ymin = c.xmin[y]
    acc.fill(HALF)
    for (let t = 0; t < n; t++) {
      const w = c.fixed[off + t]
      let p = (ymin + t) * stride
      for (let i = 0; i < stride; i++) acc[i] += cur[p++] * w
    }
    const o = y * stride
    for (let i = 0; i < stride; i++) out[o + i] = clip8(acc[i])
  }
  return { data: out, width: curW, height: outH }
}

/** homr resize_image. */
export function resizeImage(img: BgrImage): BgrImage {
  const [tw, th] = calcTargetImageSize(img.width, img.height)
  if (tw === img.width && th === img.height) return img
  return pilResizeBicubic(img, tw, th)
}
