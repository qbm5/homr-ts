/**
 * Rotated-rectangle primitives: minAreaRect, boxPoints, pointPolygonTest,
 * rotatedRectangleIntersection (flag only).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Port of OpenCV 5.0.0 modules/geometry rotcalipers.cpp, convhull.cpp (integer
 * Sklansky path), geometry.cpp (pointPolygonTest), intersection.cpp and
 * core/src/types.cpp (RotatedRect::points) (Apache-2.0).
 *
 * Python source: homr/bounding_boxes.py (cv2.minAreaRect, cv2.boxPoints,
 * cv2.pointPolygonTest, cv2.rotatedRectangleIntersection).
 *
 * Parity-relevant behaviour reproduced:
 *  - every C++ `float` store is a Math.fround; `double` temporaries stay double;
 *  - convexHull sorts by (x, y, original index) and applies OpenCV's cyclic
 *    index shift of the hull, which decides the start vertex fed to the calipers;
 *  - minAreaRect 1/2-point and collinear hulls, default angle -90;
 *  - RotatedRect inputs are rounded to float32 first (binding tuple -> RotatedRect);
 *  - the cv2 binding converts an int64 polygon to CV_32S (verified empirically:
 *    int64 values >= 2^31 wrap, int64 16777217 stays exact, i.e. not CV_32F), and
 *    the query point to float32; the "purely integer" branch is taken only when
 *    the float32 point is integral;
 *  - rotatedRectangleIntersection: only the flag is computed; the dedup /
 *    ordering of intersection points cannot change it (it depends on the "same
 *    rectangle" test, whether any edge pair crosses, and whether any vertex lies
 *    inside the other rectangle), so that code is omitted.
 */
import type { IntersectType, Points, RotatedRect } from './types'

const f = Math.fround
const CV_PI = Math.PI
const FLT_MAX = 3.4028234663852886e38

// ---------------------------------------------------------------- convexHull

/** CV_SIGN */
function sgn(v: number): number {
  return v > 0 ? 1 : v < 0 ? -1 : 0
}

/**
 * Sklansky_<int,int64> on points sorted by (x, y, index): `sx`/`sy` are the
 * sorted coordinates. `stack` is written from offset `so`. Returns the count.
 */
function sklansky(
  sx: Int32Array,
  sy: Int32Array,
  start: number,
  end: number,
  stack: Int32Array,
  so: number,
  nsign: number,
  sign2: number,
): number {
  const incr = end > start ? 1 : -1
  let pprev = start
  let pcur = pprev + incr
  let pnext = pcur + incr
  let stacksize = 3

  if (start === end || (sx[start] === sx[end] && sy[start] === sy[end])) {
    stack[so] = start
    return 1
  }

  stack[so] = pprev
  stack[so + 1] = pcur
  stack[so + 2] = pnext

  end += incr

  while (pnext !== end) {
    const cury = sy[pcur]
    const nexty = sy[pnext]
    const by = nexty - cury

    if (sgn(by) !== nsign) {
      const a0 = sx[pcur] - sx[pprev]
      const a1 = cury - sy[pprev]
      const b0 = sx[pnext] - sx[pcur]
      const b1 = by
      const convexity = a1 * b0 - a0 * b1

      if (sgn(convexity) === sign2 && (a0 !== 0 || a1 !== 0)) {
        pprev = pcur
        pcur = pnext
        pnext += incr
        stack[so + stacksize] = pnext
        stacksize++
      } else if (pprev === start) {
        pcur = pnext
        stack[so + 1] = pcur
        pnext += incr
        stack[so + 2] = pnext
      } else {
        stack[so + stacksize - 2] = pnext
        pcur = pprev
        pprev = stack[so + stacksize - 4]
        stacksize--
      }
    } else {
      pnext += incr
      stack[so + stacksize - 1] = pnext
    }
  }
  return --stacksize
}

/**
 * cv::convexHull(points, hull, clockwise=false, returnPoints=true) for CV_32S
 * points. Returns the hull as original point indices in OpenCV's output order.
 */
function convexHullIdx(points: Points): number[] {
  const total = points.length >> 1
  if (total === 0) return []
  const order = new Array<number>(total)
  for (let i = 0; i < total; i++) order[i] = i
  order.sort((p, q) => {
    const px = points[2 * p]
    const qx = points[2 * q]
    if (px !== qx) return px < qx ? -1 : 1
    const py = points[2 * p + 1]
    const qy = points[2 * q + 1]
    if (py !== qy) return py < qy ? -1 : 1
    return p - q
  })
  const sx = new Int32Array(total)
  const sy = new Int32Array(total)
  for (let i = 0; i < total; i++) {
    sx[i] = points[2 * order[i]]
    sy[i] = points[2 * order[i] + 1]
  }
  let minyInd = 0
  let maxyInd = 0
  for (let i = 1; i < total; i++) {
    const y = sy[i]
    if (sy[minyInd] > y) minyInd = i
    if (sy[maxyInd] < y) maxyInd = i
  }

  const stack = new Int32Array(total + 2)
  const hullbuf = new Int32Array(total)
  let nout = 0

  if (sx[0] === sx[total - 1] && sy[0] === sy[total - 1]) {
    return [0]
  }

  // upper half
  let tlOff = 0
  let tlCount = sklansky(sx, sy, 0, maxyInd, stack, tlOff, -1, 1)
  let trOff = tlCount
  let trCount = sklansky(sx, sy, total - 1, maxyInd, stack, trOff, -1, -1)
  // !clockwise: swap
  ;[tlOff, trOff] = [trOff, tlOff]
  ;[tlCount, trCount] = [trCount, tlCount]
  for (let i = 0; i < tlCount - 1; i++) hullbuf[nout++] = stack[tlOff + i]
  for (let i = trCount - 1; i > 0; i--) hullbuf[nout++] = stack[trOff + i]
  const stopIdx = trCount > 2 ? stack[trOff + 1] : tlCount > 2 ? stack[tlOff + tlCount - 2] : -1

  // lower half
  const blOff = 0
  let blCount = sklansky(sx, sy, 0, minyInd, stack, blOff, 1, -1)
  const brOff = blCount
  let brCount = sklansky(sx, sy, total - 1, minyInd, stack, brOff, 1, 1)

  if (stopIdx >= 0) {
    const checkIdx = blCount > 2 ? stack[blOff + 1] : blCount + brCount > 2 ? stack[brOff + 2 - blCount] : -1
    if (checkIdx === stopIdx || (checkIdx >= 0 && sx[checkIdx] === sx[stopIdx] && sy[checkIdx] === sy[stopIdx])) {
      blCount = Math.min(blCount, 2)
      brCount = Math.min(brCount, 2)
    }
  }

  for (let i = 0; i < blCount - 1; i++) hullbuf[nout++] = stack[blOff + i]
  for (let i = brCount - 1; i > 0; i--) hullbuf[nout++] = stack[brOff + i]

  for (let i = 0; i < nout; i++) hullbuf[i] = order[hullbuf[i]]

  // cyclic shift to make the index sequence ascending/descending
  if (nout >= 3) {
    let minIdx = 0
    let maxIdx = 0
    let lt = 0
    for (let i = 1; i < nout; i++) {
      const idx = hullbuf[i]
      lt += hullbuf[i - 1] < idx ? 1 : 0
      if (lt > 1 && lt <= i - 2) break
      if (idx < hullbuf[minIdx]) minIdx = i
      if (idx > hullbuf[maxIdx]) maxIdx = i
    }
    const mmdist = Math.abs(maxIdx - minIdx)
    if ((mmdist === 1 || mmdist === nout - 1) && (lt <= 1 || lt >= nout - 2)) {
      const ascending = (maxIdx + 1) % nout === minIdx ? 1 : 0
      const i0 = ascending ? minIdx : maxIdx
      let j = i0
      if (i0 > 0) {
        let i = 0
        for (; i < nout; i++) {
          const curr = (stack[i] = hullbuf[j])
          const nextJ = j + 1 < nout ? j + 1 : 0
          const next = hullbuf[nextJ]
          if (i < nout - 1 && ascending !== (curr < next ? 1 : 0)) break
          j = nextJ
        }
        if (i === nout) for (let k = 0; k < nout; k++) hullbuf[k] = stack[k]
      }
    }
  }
  return Array.from(hullbuf.subarray(0, nout))
}

// ------------------------------------------------------------ rotatingCalipers

/** Returns [px, py, v1x, v1y, v2x, v2y] (all float32 values). */
function rotatingCalipersMinArea(pts: Float32Array, n: number): number[] {
  let minarea = FLT_MAX
  const invLen = new Float32Array(n)
  const vx = new Float32Array(n)
  const vy = new Float32Array(n)
  let left = 0
  let bottom = 0
  let right = 0
  let top = 0
  const seq = [-1, -1, -1, -1]
  let baseA: number
  let baseB = 0

  let pt0x = pts[0]
  let pt0y = pts[1]
  let leftX = pt0x
  let rightX = pt0x
  let topY = pt0y
  let bottomY = pt0y

  for (let i = 0; i < n; i++) {
    if (pt0x < leftX) {
      leftX = pt0x
      left = i
    }
    if (pt0x > rightX) {
      rightX = pt0x
      right = i
    }
    if (pt0y > topY) {
      topY = pt0y
      top = i
    }
    if (pt0y < bottomY) {
      bottomY = pt0y
      bottom = i
    }
    const k = i + 1 < n ? i + 1 : 0
    const ptx = pts[2 * k]
    const pty = pts[2 * k + 1]
    const dx = ptx - pt0x
    const dy = pty - pt0y
    vx[i] = dx
    vy[i] = dy
    invLen[i] = 1 / Math.sqrt(dx * dx + dy * dy)
    pt0x = ptx
    pt0y = pty
  }

  // orientation: callers pass 1 (counter-clockwise) -> no autodetect needed
  baseA = 1

  seq[0] = bottom
  seq[1] = right
  seq[2] = top
  seq[3] = left

  const rotX = [0, 0, 0, 0]
  const rotY = [0, 0, 0, 0]
  // buffer: [leftIdx, base_a, width, base_b, height, bottomIdx, area]
  const buf = [0, 0, 0, 0, 0, 0, 0]

  const firstVecIsRight = (ax: number, ay: number, bx: number, by: number): boolean => {
    // rotate90CW(a) = (a.y, -a.x)
    const tx = ay
    const ty = -ax
    return f(f(tx * bx) + f(ty * by)) < 0
  }

  for (let k = 0; k < n; k++) {
    let main = 0
    rotX[0] = vx[seq[0]]
    rotY[0] = vy[seq[0]]
    // rotate90CW
    rotX[1] = vy[seq[1]]
    rotY[1] = -vx[seq[1]]
    // rotate180
    rotX[2] = -vx[seq[2]]
    rotY[2] = -vy[seq[2]]
    // rotate90CCW
    rotX[3] = -vy[seq[3]]
    rotY[3] = vx[seq[3]]
    for (let i = 1; i < 4; i++) {
      if (firstVecIsRight(rotX[i], rotY[i], rotX[main], rotY[main])) main = i
    }

    {
      const p = seq[main]
      const leadX = f(vx[p] * invLen[p])
      const leadY = f(vy[p] * invLen[p])
      switch (main) {
        case 0:
          baseA = leadX
          baseB = leadY
          break
        case 1:
          baseA = leadY
          baseB = -leadX
          break
        case 2:
          baseA = -leadX
          baseB = -leadY
          break
        default:
          baseA = -leadY
          baseB = leadX
          break
      }
    }
    seq[main] += 1
    seq[main] = seq[main] === n ? 0 : seq[main]

    let dx = f(pts[2 * seq[1]] - pts[2 * seq[3]])
    let dy = f(pts[2 * seq[1] + 1] - pts[2 * seq[3] + 1])
    const width = f(f(dx * baseA) + f(dy * baseB))
    dx = f(pts[2 * seq[2]] - pts[2 * seq[0]])
    dy = f(pts[2 * seq[2] + 1] - pts[2 * seq[0] + 1])
    const height = f(f(-dx * baseB) + f(dy * baseA))
    const area = f(width * height)
    if (area <= minarea) {
      minarea = area
      buf[0] = seq[3]
      buf[1] = baseA
      buf[2] = width
      buf[3] = baseB
      buf[4] = height
      buf[5] = seq[0]
      buf[6] = area
    }
  }

  const A1 = buf[1]
  const B1 = buf[3]
  const A2 = -buf[3]
  const B2 = buf[1]
  const C1 = f(f(A1 * pts[2 * buf[0]]) + f(pts[2 * buf[0] + 1] * B1))
  const C2 = f(f(A2 * pts[2 * buf[5]]) + f(pts[2 * buf[5] + 1] * B2))
  const idet = f(1 / f(f(A1 * B2) - f(A2 * B1)))
  const px = f(f(f(C1 * B2) - f(C2 * B1)) * idet)
  const py = f(f(f(A1 * C2) - f(A2 * C1)) * idet)
  return [px, py, f(A1 * buf[2]), f(B1 * buf[2]), f(A2 * buf[4]), f(B2 * buf[4])]
}

/** cv2.minAreaRect(points) for an int32 point list. Components are float32 values. */
export function minAreaRect(points: Points): RotatedRect {
  const hull = convexHullIdx(points)
  const n = hull.length
  const hp = new Float32Array(2 * n)
  for (let i = 0; i < n; i++) {
    hp[2 * i] = points[2 * hull[i]]
    hp[2 * i + 1] = points[2 * hull[i] + 1]
  }
  let angle = -CV_PI / 2
  let cx = 0
  let cy = 0
  let w = 0
  let h = 0

  if (n > 2) {
    const out = rotatingCalipersMinArea(hp, n)
    const [o0x, o0y, o1x, o1y, o2x, o2y] = out
    cx = f(o0x + f(f(o1x + o2x) * 0.5))
    cy = f(o0y + f(f(o1y + o2y) * 0.5))
    w = f(Math.sqrt(o2x * o2x + o2y * o2y))
    h = f(Math.sqrt(o1x * o1x + o1y * o1y))
    if (o1x === 0 && o1y > 0) {
      const t = w
      w = h
      h = t
    } else {
      angle = -Math.atan2(o1x, o1y)
    }
  } else if (n === 2) {
    cx = f(f(hp[0] + hp[2]) * 0.5)
    cy = f(f(hp[1] + hp[3]) * 0.5)
    const dx = hp[0] - hp[2]
    const dy = hp[1] - hp[3]
    w = 0
    h = f(Math.sqrt(dx * dx + dy * dy))
    if (dx === 0) {
      const t = w
      w = h
      h = t
    } else if (dy < 0) {
      angle = Math.atan2(dy, dx)
      const t = w
      w = h
      h = t
    } else if (dy > 0) {
      angle = -Math.atan2(dx, dy)
    }
  } else if (n === 1) {
    cx = hp[0]
    cy = hp[1]
  }
  return [[cx, cy], [w, h], f((angle * 180) / CV_PI)]
}

// ------------------------------------------------------------------ boxPoints

/** cv::RotatedRect::points on float32 inputs; returns a float32 array of 8. */
function rectPoints(cx: number, cy: number, w: number, h: number, angle: number): Float32Array {
  const a_ = (angle * CV_PI) / 180
  const b = f(f(Math.cos(a_)) * 0.5)
  const a = f(f(Math.sin(a_)) * 0.5)
  const ah = f(a * h)
  const aw = f(a * w)
  const bh = f(b * h)
  const bw = f(b * w)
  const out = new Float32Array(8)
  out[0] = f(f(cx - ah) - bw)
  out[1] = f(f(cy + bh) - aw)
  out[2] = f(f(cx + ah) - bw)
  out[3] = f(f(cy - bh) - aw)
  out[4] = f(f(cx + ah) + bw)
  out[5] = f(f(cy - bh) + aw)
  out[6] = f(f(cx - ah) + bw)
  out[7] = f(f(cy + bh) + aw)
  return out
}

/** cv2.boxPoints(rect): 4 corners, float32 values, flat [x0,y0,...,x3,y3]. */
export function boxPoints(r: RotatedRect): Float32Array {
  return rectPoints(f(r[0][0]), f(r[0][1]), f(r[1][0]), f(r[1][1]), f(r[2]))
}

/**
 * homr's `cv2.boxPoints(box).astype(np.int64)`: truncation toward zero of the
 * float32 corners. Flat [x0,y0,...].
 */
export function boxPointsInt(r: RotatedRect): Int32Array {
  const p = boxPoints(r)
  const o = new Int32Array(8)
  for (let i = 0; i < 8; i++) o[i] = Math.trunc(p[i])
  return o
}

// ------------------------------------------------------------ pointPolygonTest

/** cvRound: round half to even. */
function cvRound(v: number): number {
  const r = Math.round(v)
  if (Math.abs(v % 1) === 0.5) return 2 * Math.round(v / 2)
  return r
}

/**
 * cv2.pointPolygonTest(contour, (x, y), False) where `contour` is the integer
 * polygon homr passes (int64 from boxPoints().astype(np.int64), or int32 from
 * ellipse2Poly) and (x, y) are Python floats. Returns +1 inside, 0 on edge, -1 outside.
 */
export function pointPolygonTest(contour: Int32Array, x: number, y: number): number {
  const total = contour.length >> 1
  if (total === 0) return -1
  const ptx = f(x)
  const pty = f(y)
  const ipx = cvRound(ptx)
  const ipy = cvRound(pty)
  let counter = 0

  if (ipx === ptx && ipy === pty) {
    // purely integer branch
    let v0x: number
    let v0y: number
    let vx = contour[2 * (total - 1)]
    let vy = contour[2 * (total - 1) + 1]
    for (let i = 0; i < total; i++) {
      v0x = vx
      v0y = vy
      vx = contour[2 * i]
      vy = contour[2 * i + 1]
      if ((v0y <= ipy && vy <= ipy) || (v0y > ipy && vy > ipy) || (v0x < ipx && vx < ipx)) {
        if (
          ipy === vy &&
          (ipx === vx || (ipy === v0y && ((v0x <= ipx && ipx <= vx) || (vx <= ipx && ipx <= v0x))))
        )
          return 0
        continue
      }
      let dist = (ipy - v0y) * (vx - v0x) - (ipx - v0x) * (vy - v0y)
      if (dist === 0) return 0
      if (vy < v0y) dist = -dist
      counter += dist > 0 ? 1 : 0
    }
    return counter % 2 === 0 ? -1 : 1
  }

  let vx = f(contour[2 * (total - 1)])
  let vy = f(contour[2 * (total - 1) + 1])
  for (let i = 0; i < total; i++) {
    const v0x = vx
    const v0y = vy
    vx = f(contour[2 * i])
    vy = f(contour[2 * i + 1])
    if ((v0y <= pty && vy <= pty) || (v0y > pty && vy > pty) || (v0x < ptx && vx < ptx)) {
      if (pty === vy && (ptx === vx || (pty === v0y && ((v0x <= ptx && ptx <= vx) || (vx <= ptx && ptx <= v0x)))))
        return 0
      continue
    }
    let dist = f(pty - v0y) * f(vx - v0x) - f(ptx - v0x) * f(vy - v0y)
    if (dist === 0) return 0
    if (vy < v0y) dist = -dist
    counter += dist > 0 ? 1 : 0
  }
  return counter % 2 === 0 ? -1 : 1
}

// ------------------------------------------- rotatedRectangleIntersection (flag)

function isOnPositiveSide(lvx: number, lvy: number, lpx: number, lpy: number, px: number, py: number): boolean {
  return f(lvy * f(lpx - px)) >= f(lvx * f(lpy - py))
}

/** cv2.rotatedRectangleIntersection(a, b)[0] (the int flag only). */
export function rotatedRectangleIntersectionType(a: RotatedRect, b: RotatedRect): IntersectType {
  const c1x = f(a[0][0])
  const c1y = f(a[0][1])
  const w1 = f(a[1][0])
  const h1 = f(a[1][1])
  const an1 = f(a[2])
  const c2x = f(b[0][0])
  const c2y = f(b[0][1])
  const w2 = f(b[1][0])
  const h2 = f(b[1][1])
  const an2 = f(b[2])

  // Size2f::empty
  if (w1 <= 0 || h1 <= 0 || w2 <= 0 || h2 <= 0) return 0

  const avx = f(f(c1x + c2x) / 2)
  const avy = f(f(c1y + c2y) / 2)
  const p1 = rectPoints(f(c1x - avx), f(c1y - avy), w1, h1, an1)
  const p2 = rectPoints(f(c2x - avx), f(c2y - avy), w2, h2, an2)

  // 1e-6f literal is a float32
  const eps = f(f(1e-6) * f(Math.max(f(w1 * h1), f(w2 * h2))))

  let same = true
  for (let i = 0; i < 4; i++) {
    if (Math.abs(f(p1[2 * i] - p2[2 * i])) > eps || Math.abs(f(p1[2 * i + 1] - p2[2 * i + 1])) > eps) {
      same = false
      break
    }
  }
  if (same) return 2

  const v1 = new Float32Array(8)
  const v2 = new Float32Array(8)
  for (let i = 0; i < 4; i++) {
    const k = (i + 1) % 4
    v1[2 * i] = p1[2 * k] - p1[2 * i]
    v1[2 * i + 1] = p1[2 * k + 1] - p1[2 * i + 1]
    v2[2 * i] = p2[2 * k] - p2[2 * i]
    v2[2 * i + 1] = p2[2 * k + 1] - p2[2 * i + 1]
  }

  let ret: IntersectType = 2
  let count = 0
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      const x21 = f(p2[2 * j] - p1[2 * i])
      const y21 = f(p2[2 * j + 1] - p1[2 * i + 1])
      const vx1 = v1[2 * i]
      const vy1 = v1[2 * i + 1]
      const vx2 = v2[2 * j]
      const vy2 = v2[2 * j + 1]
      const det = f(f(vx2 * vy1) - f(vx1 * vy2))
      if (Math.abs(det) < 1e-12) continue
      const detInv = f(1 / det)
      const t1 = f(f(f(vx2 * y21) - f(vy2 * x21)) * detInv)
      const t2 = f(f(f(vx1 * y21) - f(vy1 * x21)) * detInv)
      if (!Number.isFinite(t1) || !Number.isFinite(t2)) continue
      if (t1 >= 0 && t1 <= 1 && t2 >= 0 && t2 <= 1) count++
    }
  }
  if (count > 0) ret = 1

  const inside = (pa: Float32Array, pb: Float32Array, vb: Float32Array): boolean => {
    for (let i = 0; i < 4; i++) {
      let pos = 0
      let neg = 0
      for (let j = 0; j < 4; j++) {
        if (isOnPositiveSide(vb[2 * j], vb[2 * j + 1], pb[2 * j], pb[2 * j + 1], pa[2 * i], pa[2 * i + 1])) pos++
        else neg++
      }
      if (pos === 4 || neg === 4) return true
    }
    return false
  }
  if (count > 0 || inside(p1, p2, v2) || inside(p2, p1, v1)) return ret
  return 0
}
