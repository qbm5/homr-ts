/**
 * Staff dewarping: span/optimal point lines from the staff grid, a Delaunay
 * based piecewise affine transform, and the triangle-wise image warp.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/staff_dewarping.py (calculate_span_and_optimal_points,
 * calculate_dewarp_transformation, PiecewiseAffineTransform, DelaunayTriangulation,
 * dewarp_staff_image).
 *
 * float32 semantics: numpy float32 scalars/arrays are emulated with Math.fround
 * after every operation. Python `x < 1e-6` against a float32 scalar is a
 * float32 comparison (NEP 50 weak python float), hence fround on the constants.
 */
import type { GrayImage } from '../pre/types'
import { cvDelaunayTriangleList } from './cvSubdiv2D'
import { cvFillConvexPoly } from './cvFillConvexPoly'
import { cvGetAffineTransform, cvWarpAffineLinear } from './cvWarpAffine'
import { getAt } from './staffModel'
import type { CvRect, StaffData } from './types'

const f32 = Math.fround

export interface PiecewiseAffine {
  src: Float32Array
  dst: Float32Array
  rect: CvRect
  triangleList: Float32Array
  simplices: [number, number, number][]
  affine: (Float64Array | null)[]
}

export interface WarpTraceEntry {
  skip: string | null
  srcRect: number[]
  dstRect: number[]
  warpMat: number[] | null
}

function isPointOnImage(x: number, y: number, width: number, height: number): boolean {
  const margin = 10
  return !(x < margin || x > width - margin || y < margin || y > height - margin)
}

export function calculateSpanAndOptimalPoints(
  staff: StaffData,
  imageWidth: number,
  imageHeight: number,
): { span: [number, number][][]; optimal: [number, number][][] } {
  const span: [number, number][][] = []
  const optimal: [number, number][][] = []
  let firstYOffset: number | null = null
  const step = Math.trunc(imageHeight / 6)
  if (step === 0) return { span, optimal }

  for (let y = 2; y < imageHeight - 2; y += step) {
    const line: [number, number][] = []
    for (let x = 2; x < imageWidth; x += 80) {
      const yValues = getAt(staff, x)
      if (yValues !== null) {
        const yOffset = yValues.y[2]
        let yDelta: number
        // `if not first_y_offset`: None and 0.0 both count as unset (kept)
        if (firstYOffset === null || firstYOffset === 0) {
          firstYOffset = yOffset
          yDelta = 0
        } else {
          yDelta = Math.trunc(yOffset - firstYOffset)
        }
        const py = y + yDelta
        if (isPointOnImage(x, py, imageWidth, imageHeight)) line.push([x, py])
      }
    }
    if (line.length > 2) {
      let s = 0
      for (const p of line) s += p[1]
      const averageY = s / line.length
      span.push(line)
      optimal.push(line.map((p) => [p[0], Math.trunc(averageY)] as [number, number]))
    }
  }
  return { span, optimal }
}

/** cv2.boundingRect of float32 points (flat x,y pairs). */
function boundingRectF32(pts: ArrayLike<number>): CvRect {
  const n = pts.length / 2
  let xmin = Math.floor(pts[0])
  let xmax = xmin
  let ymin = Math.floor(pts[1])
  let ymax = ymin
  for (let i = 1; i < n; i++) {
    const px = Math.floor(pts[2 * i])
    const py = Math.floor(pts[2 * i + 1])
    if (px < xmin) xmin = px
    if (px > xmax) xmax = px
    if (py < ymin) ymin = py
    if (py > ymax) ymax = py
  }
  return { x: xmin, y: ymin, width: xmax - xmin + 1, height: ymax - ymin + 1 }
}

/** PiecewiseAffineTransform._is_degenerate_triangle on a float32 (3,2) triangle (flat). */
function isDegenerate(t: ArrayLike<number>): boolean {
  const v1x = f32(t[2] - t[0])
  const v1y = f32(t[3] - t[1])
  const v2x = f32(t[4] - t[0])
  const v2y = f32(t[5] - t[1])
  const area = f32(Math.abs(f32(f32(v1x * v2y) - f32(v1y * v2x))) / 2.0)
  return area < f32(1e-6)
}

function triangleOf(pts: Float32Array, s: readonly [number, number, number]): Float32Array {
  return new Float32Array([
    pts[2 * s[0]], pts[2 * s[0] + 1],
    pts[2 * s[1]], pts[2 * s[1] + 1],
    pts[2 * s[2]], pts[2 * s[2] + 1],
  ])
}

/** DelaunayTriangulation._find_point_index (float32 np.linalg.norm, first argmin, tol 1e-3). */
function findPointIndex(px: number, py: number, pts: Float32Array): number | null {
  const n = pts.length / 2
  let best = -1
  let bestD = Infinity
  for (let i = 0; i < n; i++) {
    const dx = f32(pts[2 * i] - px)
    const dy = f32(pts[2 * i + 1] - py)
    const d = f32(Math.sqrt(f32(f32(dx * dx) + f32(dy * dy))))
    if (best < 0 || d < bestD) {
      best = i
      bestD = d
    }
  }
  return best >= 0 && bestD < f32(1e-3) ? best : null
}

export function calculateDewarpTransformation(
  imageWidth: number,
  imageHeight: number,
  span: [number, number][][],
  optimal: [number, number][][],
): PiecewiseAffine {
  const build = (lines: [number, number][][]): [number, number][] => {
    const ls = lines.map((l) => l.map((p) => [p[0], p[1]] as [number, number]))
    for (const line of ls) {
      line.unshift([0, line[0][1]])
      line.push([imageWidth, line[line.length - 1][1]])
    }
    ls.unshift([[0, 0], [imageWidth, 0]])
    ls.push([[0, imageHeight], [imageWidth, imageHeight]])
    return ls.flat()
  }
  const srcPts = build(span)
  const dstPts = build(optimal)
  const src = new Float32Array(srcPts.length * 2)
  const dst = new Float32Array(dstPts.length * 2)
  srcPts.forEach((p, i) => { src[2 * i] = p[0]; src[2 * i + 1] = p[1] })
  dstPts.forEach((p, i) => { dst[2 * i] = p[0]; dst[2 * i + 1] = p[1] })

  const n = srcPts.length
  if (n < 3) throw new Error('Need at least 3 points for triangulation')
  const bb = boundingRectF32(src)
  const rect: CvRect = { x: bb.x - 10, y: bb.y - 10, width: bb.width + 20, height: bb.height + 20 }
  const triangleList = cvDelaunayTriangleList(rect, src)

  const simplices: [number, number, number][] = []
  for (let t = 0; t + 5 < triangleList.length; t += 6) {
    const i1 = findPointIndex(triangleList[t], triangleList[t + 1], src)
    const i2 = findPointIndex(triangleList[t + 2], triangleList[t + 3], src)
    const i3 = findPointIndex(triangleList[t + 4], triangleList[t + 5], src)
    if (i1 !== null && i2 !== null && i3 !== null) simplices.push([i1, i2, i3])
  }

  const affine: (Float64Array | null)[] = []
  for (const s of simplices) {
    const st = triangleOf(src, s)
    const dt = triangleOf(dst, s)
    if (isDegenerate(st) || isDegenerate(dt)) {
      affine.push(null)
      continue
    }
    try {
      affine.push(cvGetAffineTransform(st, dt))
    } catch {
      affine.push(null)
    }
  }
  return { src, dst, rect, triangleList, simplices, affine }
}

/** numpy a[start:stop] bounds (step 1) for one axis of the given length. */
function sliceBounds(start: number, stop: number, len: number): [number, number] {
  const norm = (v: number): number => {
    if (v < 0) {
      v += len
      return v < 0 ? 0 : v
    }
    return v > len ? len : v
  }
  const a = norm(start)
  const b = norm(stop)
  return [a, Math.max(a, b)]
}

export function warpImage(
  pa: PiecewiseAffine,
  image: GrayImage,
  fillColor = 1,
  trace?: WarpTraceEntry[],
): GrayImage {
  const { width, height } = image
  const output = new Uint8Array(width * height).fill(fillColor)
  const rec = (e: WarpTraceEntry): void => {
    if (trace) trace.push(e)
  }

  for (let idx = 0; idx < pa.simplices.length; idx++) {
    const simplex = pa.simplices[idx]
    const M = pa.affine[idx]
    if (M === null) {
      rec({ skip: 'noMatrix', srcRect: [], dstRect: [], warpMat: null })
      continue
    }
    const srcTri = triangleOf(pa.src, simplex)
    const dstTri = triangleOf(pa.dst, simplex)
    if (isDegenerate(srcTri) || isDegenerate(dstTri)) {
      rec({ skip: 'degenerate', srcRect: [], dstRect: [], warpMat: null })
      continue
    }
    const sr = boundingRectF32(srcTri)
    const dr = boundingRectF32(dstTri)
    const srcRect = [sr.x, sr.y, sr.width, sr.height]
    const dstRect = [dr.x, dr.y, dr.width, dr.height]
    if (sr.width <= 0 || sr.height <= 0 || dr.width <= 0 || dr.height <= 0) {
      rec({ skip: 'emptyRect', srcRect, dstRect, warpMat: null })
      continue
    }
    const srcC = new Float32Array(6)
    const dstC = new Float32Array(6)
    for (let k = 0; k < 3; k++) {
      srcC[2 * k] = f32(srcTri[2 * k] - sr.x)
      srcC[2 * k + 1] = f32(srcTri[2 * k + 1] - sr.y)
      dstC[2 * k] = f32(dstTri[2 * k] - dr.x)
      dstC[2 * k + 1] = f32(dstTri[2 * k + 1] - dr.y)
    }
    if (isDegenerate(srcC) || isDegenerate(dstC)) {
      rec({ skip: 'croppedDegenerate', srcRect, dstRect, warpMat: null })
      continue
    }
    let warpMat: Float64Array
    try {
      warpMat = cvGetAffineTransform(srcC, dstC)
    } catch {
      rec({ skip: 'croppedDegenerate', srcRect, dstRect, warpMat: null })
      continue
    }
    const wm = Array.from(warpMat)

    // src_cropped = image[sy:sy+sh, sx:sx+sw] with numpy slicing semantics
    const [ya, yb] = sliceBounds(sr.y, sr.y + sr.height, height)
    const [xa, xb] = sliceBounds(sr.x, sr.x + sr.width, width)
    const cw = xb - xa
    const ch = yb - ya
    if (cw <= 0 || ch <= 0) {
      rec({ skip: 'emptySrc', srcRect, dstRect, warpMat: wm })
      continue
    }
    const cdata = new Uint8Array(cw * ch)
    for (let y = 0; y < ch; y++) {
      const s = (ya + y) * width + xa
      cdata.set(image.data.subarray(s, s + cw), y * cw)
    }
    const dstCropped = cvWarpAffineLinear({ data: cdata, width: cw, height: ch }, warpMat, dr.width, dr.height, fillColor)

    const mask: GrayImage = { data: new Uint8Array(dr.width * dr.height), width: dr.width, height: dr.height }
    const poly = new Int32Array(6)
    for (let k = 0; k < 6; k++) poly[k] = Math.trunc(dstC[k])
    cvFillConvexPoly(mask, poly, 255)

    const y1 = dr.y
    const y2 = dr.y + dr.height
    const x1 = dr.x
    const x2 = dr.x + dr.width
    const y1c = Math.max(0, y1)
    const y2c = Math.min(height, y2)
    const x1c = Math.max(0, x1)
    const x2c = Math.min(width, x2)
    if (y2c <= y1c || x2c <= x1c) {
      rec({ skip: 'clipped', srcRect, dstRect, warpMat: wm })
      continue
    }
    const dy1 = y1c - y1
    const dx1 = x1c - x1
    for (let y = y1c; y < y2c; y++) {
      for (let x = x1c; x < x2c; x++) {
        const mi = (dy1 + y - y1c) * dr.width + dx1 + x - x1c
        if (mask.data[mi] > 0) output[y * width + x] = dstCropped.data[mi]
      }
    }
    rec({ skip: null, srcRect, dstRect, warpMat: wm })
  }
  return { data: output, width, height }
}

export function dewarpStaffImage(
  image: GrayImage,
  staff: StaffData,
): {
  pa: PiecewiseAffine | null
  span: [number, number][][]
  optimal: [number, number][][]
  error: string | null
} {
  let span: [number, number][][] = []
  let optimal: [number, number][][] = []
  try {
    const r = calculateSpanAndOptimalPoints(staff, image.width, image.height)
    span = r.span
    optimal = r.optimal
    const pa = calculateDewarpTransformation(image.width, image.height, span, optimal)
    return { pa, span, optimal, error: null }
  } catch (e) {
    return { pa: null, span, optimal, error: e instanceof Error ? e.message : String(e) }
  }
}
