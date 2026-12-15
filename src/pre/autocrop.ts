/**
 * Port of homr's autocrop (find the sheet of paper in a photo and crop to it).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/autocrop.py
 *
 * OpenCV 5.0.0 behaviours reproduced:
 *  - cv2.threshold(THRESH_BINARY, 8U): it = floor(t); it < 0 -> all 255,
 *    it >= 255 -> all 0, else src > it ? 255 : 0.
 *  - dilate/erode with an all-ones rectangular kernel, anchor (kw/2, kh/2),
 *    out-of-image pixels ignored (identity border). CLOSE = dilate then erode.
 *  - findContours(RETR_EXTERNAL): Suzuki-Abe outer-border following with 8-connected
 *    foreground, one contour per component not nested in a hole of another; list in
 *    REVERSE raster discovery order. contourArea = |shoelace| over the traced pixel
 *    centres (CHAIN_APPROX_SIMPLE does not change area or bounding rect).
 *  - cv2.calcHist on channel 0 (the B channel, not the gray image) with np.argmax
 *    (first maximum).
 */
import { bgrToGray, type BgrImage, type GrayImage } from './types'

/** cv2.threshold(src, thresh, 255, THRESH_BINARY) for 8-bit input. */
export function thresholdBinary(src: GrayImage, thresh: number): GrayImage {
  const n = src.width * src.height
  const out = new Uint8Array(n)
  const it = Math.floor(thresh)
  if (it < 0) out.fill(255)
  else if (it < 255) {
    const s = src.data
    for (let i = 0; i < n; i++) out[i] = s[i] > it ? 255 : 0
  }
  return { data: out, width: src.width, height: src.height }
}

function morphRect(src: GrayImage, kw: number, kh: number, isMax: boolean): GrayImage {
  const { width: w, height: h } = src
  const ax = kw >> 1
  const ay = kh >> 1
  const tmp = new Uint8Array(w * h)
  const s = src.data
  // horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - ax)
      const x1 = Math.min(w - 1, x - ax + kw - 1)
      let v = s[row + x0]
      if (isMax) {
        for (let i = x0 + 1; i <= x1 && v !== 255; i++) if (s[row + i] > v) v = s[row + i]
      } else {
        for (let i = x0 + 1; i <= x1 && v !== 0; i++) if (s[row + i] < v) v = s[row + i]
      }
      tmp[row + x] = v
    }
  }
  const out = new Uint8Array(w * h)
  // vertical pass
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - ay)
    const y1 = Math.min(h - 1, y - ay + kh - 1)
    const orow = y * w
    for (let x = 0; x < w; x++) {
      let v = tmp[y0 * w + x]
      if (isMax) {
        for (let j = y0 + 1; j <= y1 && v !== 255; j++) if (tmp[j * w + x] > v) v = tmp[j * w + x]
      } else {
        for (let j = y0 + 1; j <= y1 && v !== 0; j++) if (tmp[j * w + x] < v) v = tmp[j * w + x]
      }
      out[orow + x] = v
    }
  }
  return { data: out, width: w, height: h }
}

/** cv2.dilate with np.ones((kh, kw)) kernel, default anchor/border. */
export function dilateRect(src: GrayImage, kw: number, kh: number): GrayImage {
  return morphRect(src, kw, kh, true)
}

/** cv2.erode with np.ones((kh, kw)) kernel, default anchor/border. */
export function erodeRect(src: GrayImage, kw: number, kh: number): GrayImage {
  return morphRect(src, kw, kh, false)
}

export interface ContourInfo {
  area: number
  rect: [number, number, number, number]
}

// Clockwise-on-screen (y down) neighbour offsets: E, SE, S, SW, W, NW, N, NE.
const DX = [1, 1, 0, -1, -1, -1, 0, 1]
const DY = [0, 1, 1, 1, 0, -1, -1, -1]

/**
 * cv2.findContours(mask, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE) reduced to
 * {contourArea, boundingRect}, in OpenCV's list order. Nonzero = foreground.
 */
export function findExternalContours(mask: GrayImage): ContourInfo[] {
  const { width: w, height: h } = mask
  const m = mask.data
  const n = w * h
  // flags: 1 = outside-background visited, 2 = foreground component visited
  const flag = new Uint8Array(n)
  const stack = new Int32Array(n + 1)

  // Flood the background (4-connected) reachable from the image border.
  const seedBg = (i: number): void => {
    if (m[i] !== 0 || (flag[i] & 1)) return
    flag[i] |= 1
    stack[sp++] = i
  }
  let sp = 0
  for (let x = 0; x < w; x++) {
    seedBg(x)
    seedBg((h - 1) * w + x)
  }
  for (let y = 0; y < h; y++) {
    seedBg(y * w)
    seedBg(y * w + w - 1)
  }
  while (sp > 0) {
    const i = stack[--sp]
    const x = i % w
    const y = (i - x) / w
    if (x > 0) seedBg(i - 1)
    if (x < w - 1) seedBg(i + 1)
    if (y > 0) seedBg(i - w)
    if (y < h - 1) seedBg(i + w)
  }

  const found: ContourInfo[] = []
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      if (m[i] === 0 || (flag[i] & 2)) continue
      // First raster pixel of an unseen component: flood it (8-connected).
      flag[i] |= 2
      sp = 0
      stack[sp++] = i
      while (sp > 0) {
        const c = stack[--sp]
        const cx = c % w
        const cy = (c - cx) / w
        for (let d = 0; d < 8; d++) {
          const nx = cx + DX[d]
          const ny = cy + DY[d]
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue
          const ni = ny * w + nx
          if (m[ni] !== 0 && !(flag[ni] & 2)) {
            flag[ni] |= 2
            stack[sp++] = ni
          }
        }
      }
      // External iff the pixel to the left is off-image or outside background.
      if (x > 0 && !(flag[i - 1] & 1)) continue
      found.push(traceOuter(m, w, h, x, y))
    }
  }
  return found.reverse()
}

/** Suzuki-Abe outer border following from raster-first pixel (sx, sy). */
function traceOuter(m: Uint8Array, w: number, h: number, sx: number, sy: number): ContourInfo {
  const fg = (x: number, y: number): boolean => x >= 0 && y >= 0 && x < w && y < h && m[y * w + x] !== 0
  // p1: first foreground neighbour clockwise starting from the left neighbour (dir 4).
  let d1 = -1
  for (let k = 0; k < 8; k++) {
    const d = (4 + k) & 7
    if (fg(sx + DX[d], sy + DY[d])) {
      d1 = d
      break
    }
  }
  if (d1 < 0) return { area: 0, rect: [sx, sy, 1, 1] }
  const p1x = sx + DX[d1]
  const p1y = sy + DY[d1]
  let minx = sx
  let maxx = sx
  let miny = sy
  let maxy = sy
  let sum = 0
  let prevx = sx
  let prevy = sy
  let p2x = p1x
  let p2y = p1y
  let p3x = sx
  let p3y = sy
  let first = true
  let f4x = 0
  let f4y = 0
  for (;;) {
    // direction index of p2 as seen from p3
    const ddx = p2x - p3x
    const ddy = p2y - p3y
    let d = 0
    for (let k = 0; k < 8; k++) if (DX[k] === ddx && DY[k] === ddy) d = k
    // first foreground neighbour counterclockwise, starting after p2
    let p4x = p3x
    let p4y = p3y
    for (let k = 1; k <= 8; k++) {
      const dd = (d - k) & 7
      if (fg(p3x + DX[dd], p3y + DY[dd])) {
        p4x = p3x + DX[dd]
        p4y = p3y + DY[dd]
        break
      }
    }
    if (first) {
      f4x = p4x
      f4y = p4y
    } else if (p3x === sx && p3y === sy && p4x === f4x && p4y === f4y) break
    if (!first) sum += prevx * p3y - p3x * prevy
    first = false
    prevx = p3x
    prevy = p3y
    if (p3x < minx) minx = p3x
    if (p3x > maxx) maxx = p3x
    if (p3y < miny) miny = p3y
    if (p3y > maxy) maxy = p3y
    p2x = p3x
    p2y = p3y
    p3x = p4x
    p3y = p4y
  }
  // close polygon: last point -> start
  sum += prevx * sy - sx * prevy
  return { area: Math.abs(sum) / 2, rect: [minx, miny, maxx - minx + 1, maxy - miny + 1] }
}

/** homr.autocrop.autocrop. Returns the input object when no crop applies. */
export function autocrop(img: BgrImage): BgrImage {
  const { width: W, height: H, data } = img
  const gray = bgrToGray(img)
  const hist = new Int32Array(256)
  for (let i = 0, n = W * H; i < n; i++) hist[data[i * 3]]++
  let dom = 0
  for (let i = 1; i < 256; i++) if (hist[i] > hist[dom]) dom = i

  const thresh = thresholdBinary(gray, dom - 30)
  let morph = erodeRect(dilateRect(thresh, 7, 7), 7, 7)
  morph = erodeRect(morph, 9, 9)

  const contours = findExternalContours(morph)
  let best: ContourInfo | null = null
  let areaThresh = 0
  for (const c of contours) {
    if (c.area > areaThresh) {
      areaThresh = c.area
      best = c
    }
  }
  if (!best) return img
  const [x, y, w, h] = best.rect
  if (x < W * 0.25 || y < H * 0.25) return img

  const out = new Uint8Array(w * h * 3)
  for (let r = 0; r < h; r++) {
    const s = ((y + r) * W + x) * 3
    out.set(data.subarray(s, s + w * 3), r * w * 3)
  }
  return { data: out, width: w, height: h }
}
