/**
 * cv2.fillConvexPoly for single-channel uint8 images (LINE_8, shift = 0).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission:
 * homr/staff_dewarping.py (PiecewiseAffineTransform.warp_image triangle mask).
 * Port of OpenCV 5.0.0 modules/imgproc/src/drawing.cpp (Apache-2.0):
 * FillConvexPoly, Line, LineIterator::init, clipLine, ICV_HLINE.
 */
import type { GrayImage } from '../pre/types'

const XY_SHIFT = 16
const XY_ONE = 1 << XY_SHIFT

/** C `(int)(double)` truncation. */
const trunc = Math.trunc

/** clipLine(Size, Point&, Point&) on a 4-int array [x1,y1,x2,y2]; returns inside. */
function clipLine(w: number, h: number, p: number[]): boolean {
  const right = w - 1
  const bottom = h - 1
  if (w <= 0 || h <= 0) return false
  let [x1, y1, x2, y2] = p
  let c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0) + (y1 < 0 ? 4 : 0) + (y1 > bottom ? 8 : 0)
  let c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0) + (y2 < 0 ? 4 : 0) + (y2 > bottom ? 8 : 0)
  if ((c1 & c2) === 0 && (c1 | c2) !== 0) {
    let a: number
    if (c1 & 12) {
      a = c1 < 8 ? 0 : bottom
      x1 += trunc(((a - y1) * (x2 - x1)) / (y2 - y1))
      y1 = a
      c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0)
    }
    if (c2 & 12) {
      a = c2 < 8 ? 0 : bottom
      x2 += trunc(((a - y2) * (x2 - x1)) / (y2 - y1))
      y2 = a
      c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0)
    }
    if ((c1 & c2) === 0 && (c1 | c2) !== 0) {
      if (c1) {
        a = c1 === 1 ? 0 : right
        y1 += trunc(((a - x1) * (y2 - y1)) / (x2 - x1))
        x1 = a
        c1 = 0
      }
      if (c2) {
        a = c2 === 1 ? 0 : right
        y2 += trunc(((a - x2) * (y2 - y1)) / (x2 - x1))
        x2 = a
        c2 = 0
      }
    }
  }
  p[0] = x1
  p[1] = y1
  p[2] = x2
  p[3] = y2
  return (c1 | c2) === 0
}

/** cv::Line with connectivity 8 (LineIterator, leftToRight = true). */
function line8(img: GrayImage, x1: number, y1: number, x2: number, y2: number, value: number): void {
  const w = img.width
  const h = img.height
  const p = [x1, y1, x2, y2]
  if (x1 >= w || x2 >= w || y1 >= h || y2 >= h || x1 < 0 || x2 < 0 || y1 < 0 || y2 < 0) {
    if (!clipLine(w, h, p)) return // count = 0
  }
  let [ax, ay, bx, by] = p
  let dx = bx - ax
  let dy = by - ay
  let deltaX = 1
  let deltaY = 1
  if (dx < 0) {
    dx = -dx
    dy = -dy
    ax = bx
    ay = by
  }
  if (dy < 0) {
    dy = -dy
    deltaY = -1
  }
  const vert = dy > dx
  if (vert) {
    let t = dx
    dx = dy
    dy = t
    t = deltaX
    deltaX = deltaY
    deltaY = t
  }
  let err = dx - (dy + dy)
  const plusDelta = dx + dx
  const minusDelta = -(dy + dy)
  let minusShift = deltaX
  let plusShift = 0
  let minusStep = 0
  let plusStep = deltaY
  const count = dx + 1
  if (vert) {
    let t = plusStep
    plusStep = plusShift
    plusShift = t
    t = minusStep
    minusStep = minusShift
    minusShift = t
  }
  let x = ax
  let y = ay
  for (let i = 0; i < count; i++) {
    img.data[y * w + x] = value
    const m = err < 0
    err += minusDelta + (m ? plusDelta : 0)
    x += minusShift + (m ? plusShift : 0)
    y += minusStep + (m ? plusStep : 0)
  }
}

/** Arithmetic shift right by XY_SHIFT for values beyond int32 (int64 in C). */
const sh16 = (v: number): number => Math.floor(v / XY_ONE)

/**
 * cv2.fillConvexPoly(img, pts (int32 Nx2), value) with default lineType=LINE_8 and shift=0;
 * in place; single-channel uint8. `pts` is flat [x0,y0,x1,y1,...] integers.
 */
export function cvFillConvexPoly(img: GrayImage, pts: ArrayLike<number>, value: number): void {
  const npts = pts.length >> 1
  if (npts <= 0) return
  const vx = new Array<number>(npts)
  const vy = new Array<number>(npts)
  for (let i = 0; i < npts; i++) {
    vx[i] = pts[2 * i]
    vy[i] = pts[2 * i + 1]
  }
  const val = value & 255
  const width = img.width
  const height = img.height
  const delta = 0 // (1 << 0) >> 1
  const delta1 = XY_ONE >> 1
  const delta2 = XY_ONE >> 1

  let imin = 0
  let edges = npts
  let px0 = vx[npts - 1]
  let py0 = vy[npts - 1]
  let xmin = vx[0]
  let xmax = vx[0]
  let ymin = vy[0]
  let ymax = vy[0]
  for (let i = 0; i < npts; i++) {
    const px = vx[i]
    const py = vy[i]
    if (py < ymin) {
      ymin = py
      imin = i
    }
    if (py > ymax) ymax = py
    if (px > xmax) xmax = px
    if (px < xmin) xmin = px
    line8(img, px0, py0, px, py, val)
    px0 = px
    py0 = py
  }
  xmin += delta
  xmax += delta
  ymin += delta
  ymax += delta
  if (npts < 3 || xmax < 0 || ymax < 0 || xmin >= width || ymin >= height) return

  ymax = Math.min(ymax, height - 1)
  const eIdx = [imin, imin]
  const eDi = [1, npts - 1]
  const eX = [-XY_ONE, -XY_ONE]
  const eDx = [0, 0]
  let y = ymin
  const eYe = [y, y]

  do {
    if (y < ymax || y === ymin) {
      for (let i = 0; i < 2; i++) {
        if (y >= eYe[i]) {
          let idx0 = eIdx[i]
          const di = eDi[i]
          let idx = idx0 + di
          if (idx >= npts) idx -= npts
          for (; edges-- > 0; ) {
            const ty = vy[idx] + delta
            if (ty > y) {
              const xs = vx[idx0] * XY_ONE
              const xe = vx[idx] * XY_ONE
              eYe[i] = ty
              eDx[i] = trunc(((xe - xs) * 2 + (ty - y)) / (2 * (ty - y)))
              eX[i] = xs
              eIdx[i] = idx
              break
            }
            idx0 = idx
            idx += di
            if (idx >= npts) idx -= npts
          }
        }
      }
    }
    if (edges < 0) break
    if (y >= 0) {
      let left = 0
      let right = 1
      if (eX[0] > eX[1]) {
        left = 1
        right = 0
      }
      let xx1 = sh16(eX[left] + delta1)
      let xx2 = sh16(eX[right] + delta2)
      if (xx2 >= 0 && xx1 < width) {
        if (xx1 < 0) xx1 = 0
        if (xx2 >= width) xx2 = width - 1
        if (xx2 >= xx1) img.data.fill(val, y * width + xx1, y * width + xx2 + 1)
      }
    }
    eX[0] += eDx[0]
    eX[1] += eDx[1]
  } while (++y <= ymax)
}
