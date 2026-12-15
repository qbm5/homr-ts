/**
 * Morphology primitives (getStructuringElement, dilate, erode, subtract) for the homr stage (b) port.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Port of OpenCV 5.0.0 modules/imgproc/src/morph.dispatch.cpp getStructuringElement and the semantics of
 * morph.simd.hpp / arithm.cpp (Apache-2.0).
 * Python source: homr/brace_dot_detection.py (prepare_brace_dot_image), homr/bar_line_detection.py,
 * homr/staff_detection.py (cv2.getStructuringElement / cv2.dilate / cv2.erode / cv2.subtract).
 *
 * Parity-relevant behaviours reproduced:
 *  - MORPH_ELLIPSE element: r = kh/2, c = kw/2 (integer division), dx = cvRound(c*sqrt((r*r-dy*dy)/(r*r)))
 *    (r*r - dy*dy is computed in int, multiplied by the double 1/(r*r) as OpenCV does; cvRound = half to even),
 *    row ones from max(c-dx,0) to min(c+dx+1,kw); (1,1) falls back to a single 1.
 *  - dilate/erode: default anchor (kw/2, kh/2), NO kernel flip, iterations = 1, BORDER_CONSTANT with
 *    morphologyDefaultBorderValue (-inf for dilate, +inf for erode, i.e. 0 / 255 for uint8), so out-of-image
 *    pixels never win.
 *  - subtract: uint8 saturating (cv2.subtract of two uint8 images).
 * Implementation: each kernel row is a single run of ones; rows are grouped by run, the horizontal window
 * extremum of that run is computed once per image and then combined per kernel row (exact for any 0/1 kernel).
 */
import type { GrayImage } from '../../pre/types'

/** Structuring element: kw x kh, row-major 0/1 values; anchor (kw>>1, kh>>1). */
export interface Kernel {
  data: Uint8Array
  width: number
  height: number
}

/** cvRound for non-negative doubles: round half to even (lrint under the default rounding mode). */
function cvRound(x: number): number {
  const f = Math.floor(x)
  const d = x - f
  if (d > 0.5) return f + 1
  if (d < 0.5) return f
  return f % 2 === 0 ? f : f + 1
}

/** cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh)). */
export function ellipseKernel(kw: number, kh: number): Kernel {
  const data = new Uint8Array(kw * kh)
  if (kw === 1 && kh === 1) {
    data[0] = 1
    return { data, width: kw, height: kh }
  }
  const r = Math.trunc(kh / 2)
  const c = Math.trunc(kw / 2)
  const invR2 = r ? 1 / (r * r) : 0
  for (let i = 0; i < kh; i++) {
    let j1 = 0
    let j2 = 0
    const dy = i - r
    if (Math.abs(dy) <= r) {
      const dx = cvRound(c * Math.sqrt((r * r - dy * dy) * invR2))
      j1 = Math.max(c - dx, 0)
      j2 = Math.min(c + dx + 1, kw)
    }
    for (let j = j1; j < j2; j++) data[i * kw + j] = 1
  }
  return { data, width: kw, height: kh }
}

/** np.ones((kh, kw), np.uint8) */
export function rectKernel(kw: number, kh: number): Kernel {
  return { data: new Uint8Array(kw * kh).fill(1), width: kw, height: kh }
}

/**
 * Per-row window extremum: out[y][x] = op over src[y][x+start .. x+start+len-1] (out-of-image ignored).
 * Uses doubling (M_2k[j] = op(M_k[j], M_k[j+k])) on a row padded with the identity, so windows that hang over
 * the image edges are handled exactly.
 */
function horizontalExtremum(
  src: Uint8Array,
  w: number,
  h: number,
  start: number,
  len: number,
  isMax: boolean,
): Uint8Array {
  if (len === 1 && start === 0) return src
  const ident = isMax ? 0 : 255
  const P = Math.max(len, Math.abs(start)) + 1
  const L = w + 2 * P
  let p = 1
  while (p * 2 <= len) p *= 2
  let a = new Uint8Array(L)
  let b = new Uint8Array(L)
  const out = new Uint8Array(w * h)
  const s2 = start + len - p
  for (let y = 0; y < h; y++) {
    a.fill(ident)
    const row = y * w
    for (let x = 0; x < w; x++) a[P + x] = src[row + x]
    for (let k = 1; k < p; k *= 2) {
      // b[j] = op(a[j], a[j+k])
      if (isMax) for (let j = 0; j < L; j++) { const u = a[j]; const v = j + k < L ? a[j + k] : 0; b[j] = u > v ? u : v }
      else for (let j = 0; j < L; j++) { const u = a[j]; const v = j + k < L ? a[j + k] : 255; b[j] = u < v ? u : v }
      const t = a
      a = b
      b = t
    }
    for (let x = 0; x < w; x++) {
      const u = a[P + x + start]
      const v = a[P + x + s2]
      out[row + x] = isMax ? (u > v ? u : v) : u < v ? u : v
    }
  }
  return out
}

function morph(img: GrayImage, k: Kernel, isMax: boolean): GrayImage {
  const { width: w, height: h } = img
  const kw = k.width
  const kh = k.height
  const ax = kw >> 1
  const ay = kh >> 1
  const ident = isMax ? 0 : 255
  const out = new Uint8Array(w * h).fill(ident)
  if (kw * kh === 1 && k.data[0] === 1) return { data: img.data.slice(), width: w, height: h }

  // group kernel rows by their runs of ones (a row may contain several runs: split them)
  const byRun = new Map<string, { start: number; len: number; ys: number[] }>()
  for (let ky = 0; ky < kh; ky++) {
    let kx = 0
    while (kx < kw) {
      if (k.data[ky * kw + kx]) {
        let e = kx
        while (e < kw && k.data[ky * kw + e]) e++
        const key = `${kx},${e - kx}`
        let g = byRun.get(key)
        if (!g) byRun.set(key, (g = { start: kx - ax, len: e - kx, ys: [] }))
        g.ys.push(ky)
        kx = e
      } else kx++
    }
  }

  for (const g of byRun.values()) {
    const H = horizontalExtremum(img.data, w, h, g.start, g.len, isMax)
    // rows that cannot change anything (all identity) are skipped
    const skip = new Uint8Array(h)
    for (let y = 0; y < h; y++) {
      const row = y * w
      let allIdent = true
      for (let x = 0; x < w; x++) {
        if (H[row + x] !== ident) {
          allIdent = false
          break
        }
      }
      skip[y] = allIdent ? 1 : 0
    }
    for (const ky of g.ys) {
      const dy = ky - ay
      const y0 = Math.max(0, -dy)
      const y1 = Math.min(h, h - dy)
      for (let y = y0; y < y1; y++) {
        const ys = y + dy
        if (skip[ys]) continue
        const o = y * w
        const s = ys * w
        if (isMax) {
          for (let x = 0; x < w; x++) {
            const v = H[s + x]
            if (v > out[o + x]) out[o + x] = v
          }
        } else {
          for (let x = 0; x < w; x++) {
            const v = H[s + x]
            if (v < out[o + x]) out[o + x] = v
          }
        }
      }
    }
  }
  return { data: out, width: w, height: h }
}

/** cv2.dilate(img, kernel) (default anchor, iterations=1, default border). */
export function dilate(img: GrayImage, k: Kernel): GrayImage {
  return morph(img, k, true)
}

/** cv2.erode(img, kernel) (default anchor, iterations=1, default border). */
export function erode(img: GrayImage, k: Kernel): GrayImage {
  return morph(img, k, false)
}

/** cv2.subtract(a, b) for uint8 (saturating). */
export function subtractSat(a: GrayImage, b: GrayImage): GrayImage {
  const n = a.data.length
  const out = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    const d = a.data[i] - b.data[i]
    out[i] = d < 0 ? 0 : d
  }
  return { data: out, width: a.width, height: a.height }
}
