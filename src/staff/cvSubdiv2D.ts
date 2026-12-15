/**
 * cv2.Subdiv2D Delaunay triangulation (insert + getTriangleList), bit-exact.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/staff_dewarping.py (DelaunayTriangulation._triangulate).
 * Port of OpenCV 5.0.0 modules/geometry/src/subdivision2d.cpp (Apache-2.0).
 *
 * All vertex coordinates are stored as float32 (Point2f); the predicates
 * (triangleArea, isPtInCircle3, locate's distances) run in float64 on the
 * float32 values exactly like the C++ (no FMA contraction in the baseline build).
 */
import type { CvRect } from './types'

const FLT_EPSILON = 1.1920928955078125e-7
const fr = Math.fround

// getEdge() nextEdgeType values
const NEXT_AROUND_LEFT = 0x13
const PREV_AROUND_ORG = 0x11
const PREV_AROUND_DST = 0x33
const PREV_AROUND_LEFT = 0x20

const PTLOC_ERROR = -2
const PTLOC_OUTSIDE_RECT = -1
const PTLOC_INSIDE = 0
const PTLOC_VERTEX = 1
const PTLOC_ON_EDGE = 2

class Subdiv {
  // quad edges: next[4] and pt[4] per quad edge, flat
  qNext: number[] = []
  qPt: number[] = []
  // vertices
  vx: number[] = []
  vy: number[] = []
  vFirst: number[] = []
  vType: number[] = []
  freeQEdge = 0
  freePoint = 0
  recentEdge = 0
  tlx = 0
  tly = 0
  brx = 0
  bry = 0

  private nextEdge(edge: number): number {
    return this.qNext[(edge >> 2) * 4 + (edge & 3)]
  }
  private rotateEdge(edge: number, rotate: number): number {
    return (edge & ~3) + ((edge + rotate) & 3)
  }
  private symEdge(edge: number): number {
    return edge ^ 2
  }
  private getEdge(edge: number, type: number): number {
    edge = this.qNext[(edge >> 2) * 4 + ((edge + type) & 3)]
    return (edge & ~3) + ((edge + (type >> 4)) & 3)
  }
  private edgeOrg(edge: number): number {
    return this.qPt[(edge >> 2) * 4 + (edge & 3)]
  }
  private edgeDst(edge: number): number {
    return this.qPt[(edge >> 2) * 4 + ((edge + 2) & 3)]
  }

  private splice(edgeA: number, edgeB: number): void {
    const ia = (edgeA >> 2) * 4 + (edgeA & 3)
    const ib = (edgeB >> 2) * 4 + (edgeB & 3)
    const aRot = this.rotateEdge(this.qNext[ia], 1)
    const bRot = this.rotateEdge(this.qNext[ib], 1)
    const ira = (aRot >> 2) * 4 + (aRot & 3)
    const irb = (bRot >> 2) * 4 + (bRot & 3)
    const q = this.qNext
    let t = q[ia]
    q[ia] = q[ib]
    q[ib] = t
    t = q[ira]
    q[ira] = q[irb]
    q[irb] = t
  }

  private setEdgePoints(edge: number, orgPt: number, dstPt: number): void {
    this.qPt[(edge >> 2) * 4 + (edge & 3)] = orgPt
    this.qPt[(edge >> 2) * 4 + ((edge + 2) & 3)] = dstPt
    this.vFirst[orgPt] = edge
    this.vFirst[dstPt] = edge ^ 2
  }

  private pushQEdge(): void {
    this.qNext.push(0, 0, 0, 0)
    this.qPt.push(0, 0, 0, 0)
  }

  private newEdge(): number {
    if (this.freeQEdge <= 0) {
      this.pushQEdge()
      this.freeQEdge = this.qNext.length / 4 - 1
    }
    const edge = this.freeQEdge * 4
    this.freeQEdge = this.qNext[(edge >> 2) * 4 + 1]
    const b = (edge >> 2) * 4
    this.qNext[b] = edge
    this.qNext[b + 1] = edge + 3
    this.qNext[b + 2] = edge + 2
    this.qNext[b + 3] = edge + 1
    this.qPt[b] = this.qPt[b + 1] = this.qPt[b + 2] = this.qPt[b + 3] = 0
    return edge
  }

  private deleteEdge(edge: number): void {
    this.splice(edge, this.getEdge(edge, PREV_AROUND_ORG))
    const sedge = this.symEdge(edge)
    this.splice(sedge, this.getEdge(sedge, PREV_AROUND_ORG))
    edge >>= 2
    this.qNext[edge * 4] = 0
    this.qNext[edge * 4 + 1] = this.freeQEdge
    this.freeQEdge = edge
  }

  private newPoint(x: number, y: number, isVirtual: boolean, firstEdge = 0): number {
    if (this.freePoint === 0) {
      this.vx.push(0)
      this.vy.push(0)
      this.vFirst.push(0)
      this.vType.push(-1)
      this.freePoint = this.vx.length - 1
    }
    const vidx = this.freePoint
    this.freePoint = this.vFirst[vidx]
    this.vx[vidx] = fr(x)
    this.vy[vidx] = fr(y)
    this.vFirst[vidx] = firstEdge
    this.vType[vidx] = isVirtual ? 1 : 0
    return vidx
  }

  /** triangleArea(a, b, c) in float64 on float32 inputs. */
  private area(
    ax: number,
    ay: number,
    bx: number,
    by: number,
    cx: number,
    cy: number,
  ): number {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
  }

  private isRightOf(px: number, py: number, edge: number): number {
    const org = this.edgeOrg(edge)
    const dst = this.edgeDst(edge)
    const cw = this.area(px, py, this.vx[dst], this.vy[dst], this.vx[org], this.vy[org])
    return (cw > 0 ? 1 : 0) - (cw < 0 ? 1 : 0)
  }

  initDelaunay(rect: CvRect): void {
    const bigCoord = fr(6 * Math.max(rect.width, rect.height))
    const rx = fr(rect.x)
    const ry = fr(rect.y)
    this.vx = []
    this.vy = []
    this.vFirst = []
    this.vType = []
    this.qNext = []
    this.qPt = []
    this.recentEdge = 0
    this.tlx = rx
    this.tly = ry
    this.brx = fr(rx + rect.width)
    this.bry = fr(ry + rect.height)

    // vtx.emplace_back(); qedges.emplace_back();
    this.vx.push(0)
    this.vy.push(0)
    this.vFirst.push(0)
    this.vType.push(-1)
    this.pushQEdge()
    this.freeQEdge = 0
    this.freePoint = 0

    const pA = this.newPoint(fr(rx + bigCoord), ry, false)
    const pB = this.newPoint(rx, fr(ry + bigCoord), false)
    const pC = this.newPoint(fr(rx - bigCoord), fr(ry - bigCoord), false)

    const eAB = this.newEdge()
    const eBC = this.newEdge()
    const eCA = this.newEdge()
    this.setEdgePoints(eAB, pA, pB)
    this.setEdgePoints(eBC, pB, pC)
    this.setEdgePoints(eCA, pC, pA)
    this.splice(eAB, this.symEdge(eCA))
    this.splice(eBC, this.symEdge(eAB))
    this.splice(eCA, this.symEdge(eBC))
    this.recentEdge = eAB
  }

  private connectEdges(edgeA: number, edgeB: number): number {
    const edge = this.newEdge()
    this.splice(edge, this.getEdge(edgeA, NEXT_AROUND_LEFT))
    this.splice(this.symEdge(edge), edgeB)
    this.setEdgePoints(edge, this.edgeDst(edgeA), this.edgeOrg(edgeB))
    return edge
  }

  private swapEdges(edge: number): void {
    const sedge = this.symEdge(edge)
    const a = this.getEdge(edge, PREV_AROUND_ORG)
    const b = this.getEdge(sedge, PREV_AROUND_ORG)
    this.splice(edge, a)
    this.splice(sedge, b)
    this.setEdgePoints(edge, this.edgeDst(a), this.edgeDst(b))
    this.splice(edge, this.getEdge(a, NEXT_AROUND_LEFT))
    this.splice(sedge, this.getEdge(b, NEXT_AROUND_LEFT))
  }

  /** Returns [location, edge, vertex]. */
  private locate(px: number, py: number): [number, number, number] {
    let vertex = 0
    const maxEdges = (this.qNext.length / 4) * 4
    if (this.qNext.length / 4 < 4) throw new Error('Subdivision is empty')
    if (px < this.tlx || py < this.tly || px >= this.brx || py >= this.bry) {
      throw new Error('Subdiv2D: point out of range')
    }
    let edge = this.recentEdge
    if (!(edge > 0)) throw new Error('Subdiv2D: recentEdge <= 0')
    let location = PTLOC_ERROR

    let rightOfCurr = this.isRightOf(px, py, edge)
    if (rightOfCurr > 0) {
      edge = this.symEdge(edge)
      rightOfCurr = -rightOfCurr
    }

    for (let i = 0; i < maxEdges; i++) {
      const onextEdge = this.nextEdge(edge)
      const dprevEdge = this.getEdge(edge, PREV_AROUND_DST)
      const rightOfOnext = this.isRightOf(px, py, onextEdge)
      const rightOfDprev = this.isRightOf(px, py, dprevEdge)

      if (rightOfDprev > 0) {
        if (rightOfOnext > 0 || (rightOfOnext === 0 && rightOfCurr === 0)) {
          location = PTLOC_INSIDE
          break
        } else {
          rightOfCurr = rightOfOnext
          edge = onextEdge
        }
      } else {
        if (rightOfOnext > 0) {
          if (rightOfDprev === 0 && rightOfCurr === 0) {
            location = PTLOC_INSIDE
            break
          } else {
            rightOfCurr = rightOfDprev
            edge = dprevEdge
          }
        } else if (
          rightOfCurr === 0 &&
          (() => {
            const d = this.edgeDst(onextEdge)
            return this.isRightOf(this.vx[d], this.vy[d], edge) >= 0
          })()
        ) {
          edge = this.symEdge(edge)
        } else {
          rightOfCurr = rightOfOnext
          edge = onextEdge
        }
      }
    }

    this.recentEdge = edge

    if (location === PTLOC_INSIDE) {
      const org = this.edgeOrg(edge)
      const dst = this.edgeDst(edge)
      const ox = this.vx[org]
      const oy = this.vy[org]
      const dx = this.vx[dst]
      const dy = this.vy[dst]
      // float subtraction first (float - float = float in C++), then fabs to double
      let t1 = Math.abs(fr(px - ox))
      t1 += Math.abs(fr(py - oy))
      let t2 = Math.abs(fr(px - dx))
      t2 += Math.abs(fr(py - dy))
      let t3 = Math.abs(fr(ox - dx))
      t3 += Math.abs(fr(oy - dy))

      if (t1 < FLT_EPSILON) {
        location = PTLOC_VERTEX
        vertex = org
        edge = 0
      } else if (t2 < FLT_EPSILON) {
        location = PTLOC_VERTEX
        vertex = dst
        edge = 0
      } else if (
        (t1 < t3 || t2 < t3) &&
        Math.abs(this.area(px, py, ox, oy, dx, dy)) < FLT_EPSILON
      ) {
        location = PTLOC_ON_EDGE
        vertex = 0
      }
    }

    if (location === PTLOC_ERROR) {
      edge = 0
      vertex = 0
    }
    return [location, edge, vertex]
  }

  private isPtInCircle3(pt: number, a: number, b: number, c: number): number {
    // pt, a, b, c are vertex indices
    const eps = FLT_EPSILON * 0.125
    const { vx, vy } = this
    const px = vx[pt]
    const py = vy[pt]
    const ax = vx[a]
    const ay = vy[a]
    const bx = vx[b]
    const by = vy[b]
    const cx = vx[c]
    const cy = vy[c]
    let val = (ax * ax + ay * ay) * this.area(bx, by, cx, cy, px, py)
    val -= (bx * bx + by * by) * this.area(ax, ay, cx, cy, px, py)
    val += (cx * cx + cy * cy) * this.area(ax, ay, bx, by, px, py)
    val -= (px * px + py * py) * this.area(ax, ay, bx, by, cx, cy)
    return val > eps ? 1 : val < -eps ? -1 : 0
  }

  insert(xIn: number, yIn: number): number {
    const x = fr(xIn)
    const y = fr(yIn)
    let [location, currEdge, currPoint] = this.locate(x, y)
    if (location === PTLOC_ERROR) throw new Error('Subdiv2D.insert: bad size')
    if (location === PTLOC_OUTSIDE_RECT) throw new Error('Subdiv2D.insert: out of range')
    if (location === PTLOC_VERTEX) return currPoint

    if (location === PTLOC_ON_EDGE) {
      const deleted = currEdge
      currEdge = this.getEdge(currEdge, PREV_AROUND_ORG)
      this.recentEdge = currEdge
      this.deleteEdge(deleted)
    } else if (location !== PTLOC_INSIDE) {
      throw new Error('Subdiv2D::locate returned invalid location')
    }
    if (currEdge === 0) throw new Error('Subdiv2D.insert: curr_edge == 0')

    currPoint = this.newPoint(x, y, false)
    let baseEdge = this.newEdge()
    const firstPoint = this.edgeOrg(currEdge)
    this.setEdgePoints(baseEdge, firstPoint, currPoint)
    this.splice(baseEdge, currEdge)

    do {
      baseEdge = this.connectEdges(currEdge, this.symEdge(baseEdge))
      currEdge = this.getEdge(baseEdge, PREV_AROUND_ORG)
    } while (this.edgeDst(currEdge) !== firstPoint)

    currEdge = this.getEdge(baseEdge, PREV_AROUND_ORG)

    const maxEdges = (this.qNext.length / 4) * 4
    for (let i = 0; i < maxEdges; i++) {
      const tempEdge = this.getEdge(currEdge, PREV_AROUND_ORG)
      const tempDst = this.edgeDst(tempEdge)
      const currOrg = this.edgeOrg(currEdge)
      const currDst = this.edgeDst(currEdge)

      if (
        this.isRightOf(this.vx[tempDst], this.vy[tempDst], currEdge) > 0 &&
        this.isPtInCircle3(currOrg, tempDst, currDst, currPoint) < 0
      ) {
        this.swapEdges(currEdge)
        currEdge = this.getEdge(currEdge, PREV_AROUND_ORG)
      } else if (currOrg === firstPoint) {
        break
      } else {
        currEdge = this.getEdge(this.nextEdge(currEdge), PREV_AROUND_LEFT)
      }
    }
    return currPoint
  }

  getTriangleList(): Float32Array {
    const total = (this.qNext.length / 4) * 4
    const mask = new Uint8Array(total)
    // Rect2f(topLeft, bottomRight - topLeft); contains(): x <= p < x + width (float32)
    const rx = this.tlx
    const ry = this.tly
    const rxe = fr(rx + fr(this.brx - this.tlx))
    const rye = fr(ry + fr(this.bry - this.tly))
    const contains = (v: number): boolean =>
      rx <= this.vx[v] && this.vx[v] < rxe && ry <= this.vy[v] && this.vy[v] < rye
    const out: number[] = []
    for (let i = 4; i < total; i += 2) {
      if (mask[i]) continue
      const a = this.edgeOrg(i)
      if (!contains(a)) continue
      const eb = this.getEdge(i, NEXT_AROUND_LEFT)
      const b = this.edgeOrg(eb)
      if (!contains(b)) continue
      const ec = this.getEdge(eb, NEXT_AROUND_LEFT)
      const c = this.edgeOrg(ec)
      if (!contains(c)) continue
      mask[i] = 1
      mask[eb] = 1
      mask[ec] = 1
      out.push(this.vx[a], this.vy[a], this.vx[b], this.vy[b], this.vx[c], this.vy[c])
    }
    return Float32Array.from(out)
  }
}

/** subdiv = cv2.Subdiv2D(rect); for each (x, y): subdiv.insert((float(x), float(y))); return subdiv.getTriangleList() —
 *  exactly the float32 values and order cv2 returns (6 values per triangle, flat). points: flat [x0,y0,x1,y1,...] (float32-representable). */
export function cvDelaunayTriangleList(rect: CvRect, points: ArrayLike<number>): Float32Array {
  const s = new Subdiv()
  s.initDelaunay(rect)
  for (let i = 0; i + 1 < points.length; i += 2) s.insert(points[i], points[i + 1])
  return s.getTriangleList()
}
