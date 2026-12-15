/**
 * cv2.findContours(RETR_TREE, CHAIN_APPROX_SIMPLE) for 8-bit single-channel masks.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Port of OpenCV 5.0.0 modules/imgproc/src/contours_new.cpp + contours_common.{hpp,cpp} (Apache-2.0).
 * Python source: homr/main.py, bar_line_detection.py, ... (every cv2.findContours(img, RETR_TREE, CHAIN_APPROX_SIMPLE)[0])
 *
 * Behaviours reproduced:
 *  - the image is copied into a zero-padded (1 px all round) buffer and binarised (nonzero -> 1), so
 *    foreground touching the image edge is traced normally and only zero/nonzero matters;
 *  - Suzuki-Abe border following on a signed 8-bit buffer (labels 2..127 cycling, bit 0x80 = "right"
 *    flag), including OpenCV's quirks (single-pixel test `s == s_end`, `prev < 1` on signed bytes,
 *    parent search through the per-label ctable + icvTraceContour);
 *  - CHAIN_APPROX_SIMPLE (not NONE): a point is emitted only where the chain direction changes
 *    (`s != prev_s`), the first emitted point being the raster-first start pixel (holes: x-1);
 *  - list order = pre-order DFS of the contour tree with the NEWEST child first (addChild inserts at
 *    the head and CIterator pushes from the last sibling), root skipped. Holes sit directly after
 *    their parent, before the parent's later siblings' subtrees.
 */
import type { GrayImage } from '../../pre/types'
import type { Points } from './types'

// chainCodeDeltas
const CDX = [1, 1, 0, -1, -1, -1, 0, 1]
const CDY = [0, -1, -1, -1, 0, 1, 1, 1]

/**
 * cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0] for an 8-bit
 * single-channel image (nonzero = foreground), OpenCV 5.0.0. Returns the
 * contours in exactly OpenCV's list order, each with exactly OpenCV's points in
 * OpenCV's order. The hierarchy is not returned (homr discards it).
 */
export function findContoursTree(img: GrayImage): Points[] {
  const W = img.width
  const H = img.height
  const step = W + 2
  const Hp = H + 2
  const im = new Int8Array(step * Hp)
  const src = img.data
  for (let y = 0; y < H; y++) {
    const so = y * W
    const d = (y + 1) * step + 1
    for (let x = 0; x < W; x++) if (src[so + x] !== 0) im[d + x] = 1
  }
  const delta = new Int32Array(8)
  for (let k = 0; k < 8; k++) delta[k] = CDX[k] + CDY[k] * step

  // ---- tree (node 0 = root) ----
  const parent: number[] = [-1]
  const firstChild: number[] = [-1]
  const prevSib: number[] = [-1]
  const nextSib: number[] = [-1]
  const ctableNext: number[] = [-1]
  const isHoleA: boolean[] = [true]
  const bx: number[] = [0]
  const by: number[] = [0]
  const bw: number[] = [W + 2]
  const bh: number[] = [Hp]
  const originX: number[] = [0] // padded coords (after makeContour)
  const originY: number[] = [0]
  const ptStart: number[] = [0]
  const ptLen: number[] = [0]
  const ctable = new Int32Array(128).fill(-1)

  let pool = new Int32Array(1 << 16)
  let poolLen = 0 // in ints
  const addPoint = (x: number, y: number): void => {
    if (poolLen + 2 > pool.length) {
      const n = new Int32Array(pool.length * 2)
      n.set(pool)
      pool = n
    }
    pool[poolLen++] = x
    pool[poolLen++] = y
  }

  const addChild = (p: number, c: number): void => {
    const fc = firstChild[p]
    if (fc !== -1) {
      prevSib[fc] = c
      nextSib[c] = fc
    }
    firstChild[p] = c
    parent[c] = p
    prevSib[c] = -1
  }

  // icvTraceContour<schar>
  const traceContour = (startIdx: number, stopPtr: number, isHole: boolean): boolean => {
    const i0 = startIdx
    const sEnd = isHole ? 0 : 4
    let s = sEnd
    let i1 = 0
    do {
      s = (s - 1) & 7
      i1 = i0 + delta[s]
    } while (im[i1] === 0 && s !== sEnd)
    let i3 = i0
    let i4 = 0
    if (s !== sEnd) {
      for (;;) {
        if (s > 15) s = 15
        while (s < 15) {
          ++s
          i4 = i3 + delta[s & 7]
          if (im[i4] !== 0) break
        }
        if (i3 === stopPtr) {
          if ((im[i3] & 0x80) === 0) return true
          let t = s
          for (;;) {
            t = (t - 1) & 7
            const i5 = i3 + delta[t]
            if (im[i5] !== 0) break
            if (t === 0) return true
          }
        }
        if (i4 === i0 && i3 === i1) break
        i3 = i4
        s = (s + 4) & 7
      }
    } else {
      return i3 === stopPtr
    }
    return false
  }

  // icvFetchContourEx<schar>; returns new contour id fields via the arrays
  const fetchContour = (node: number, startIdx: number, nbd: number, isHole: boolean, ptx: number, pty: number): void => {
    const i0 = startIdx
    let px = ptx
    let py = pty
    let rx = px
    let ry = py
    let rw = px
    let rh = py
    let sEnd = isHole ? 0 : 4
    let s = sEnd
    let i1 = 0
    do {
      s = (s - 1) & 7
      i1 = i0 + delta[s]
    } while (im[i1] === 0 && s !== sEnd)
    ptStart[node] = poolLen >> 1
    if (s === sEnd) {
      im[i0] = nbd | 0x80
      addPoint(px, py)
    } else {
      let i3 = i0
      let i4 = 0
      let prevS = s ^ 4
      for (;;) {
        sEnd = s
        if (s > 15) s = 15
        while (s < 15) {
          ++s
          i4 = i3 + delta[s & 7]
          if (im[i4] !== 0) break
        }
        s &= 7
        if (s - 1 >= 0 && s - 1 < sEnd) {
          im[i3] = nbd | 0x80
        } else if (im[i3] === 1) {
          im[i3] = nbd
        }
        if (s !== prevS) addPoint(px, py)
        if (s !== prevS) {
          if (px < rx) rx = px
          else if (px > rw) rw = px
          if (py < ry) ry = py
          else if (py > rh) rh = py
        }
        prevS = s
        px += CDX[s]
        py += CDY[s]
        if (i4 === i0 && i3 === i1) break
        i3 = i4
        s = (s + 4) & 7
      }
    }
    ptLen[node] = (poolLen >> 1) - ptStart[node]
    rw -= rx - 1
    rh -= ry - 1
    // brect.x -= offset.x with offset = (-1,-1): back to padded coordinates
    bx[node] = rx + 1
    by[node] = ry + 1
    bw[node] = rw
    bh[node] = rh
  }

  const findFirstBoundingContour = (lastX: number, lastY: number, y: number, lval: number): number => {
    const endIdx = y * step + lastX
    let res = -1
    let cur = ctable[lval]
    while (cur !== -1) {
      if (lastX - bx[cur] < bw[cur] && lastY - by[cur] < bh[cur]) {
        if (res !== -1) {
          if (traceContour(originY[res] * step + originX[res], endIdx, isHoleA[res])) break
        }
        res = cur
      }
      cur = ctableNext[cur]
    }
    return res
  }

  let nbdCur = 2

  const width = step - 1
  const height = Hp - 1
  let x = 1
  let y = 1
  let lastX = 0
  let lastY = 1
  let prev = im[y * step + x - 1]

  for (; y < height; y++) {
    let p = 0
    const row = y * step
    for (; x < width; x++) {
      // findNextX (scalar semantics)
      for (; x < width && (p = im[row + x]) === prev; x++);
      if (x >= width) break

      // contourScan
      let isHole = false
      let ok = true
      if (!(prev === 0 && p === 1)) {
        if (p !== 0 || prev < 1) ok = false
        else {
          if ((prev & -2) !== 0) lastX = x - 1
          isHole = true
        }
      }
      if (ok) {
        let mainParent = -1
        if (lastX <= 0) {
          mainParent = 0
        } else {
          const lval = im[lastY * step + lastX] & 0x7f
          mainParent = findFirstBoundingContour(lastX, lastY, y, lval)
          if (isHoleA[mainParent] === isHole) {
            mainParent = parent[mainParent] !== -1 ? parent[mainParent] : 0
          }
        }
        lastX = x - (isHole ? 1 : 0)

        // makeContour
        const node = parent.length
        parent.push(-1)
        firstChild.push(-1)
        prevSib.push(-1)
        nextSib.push(-1)
        isHoleA.push(isHole)
        const startX = x - (isHole ? 1 : 0)
        const lval = nbdCur
        nbdCur = (nbdCur + 1) & 0x7f
        if (nbdCur === 0) nbdCur = 3
        originX.push(startX)
        originY.push(y)
        bx.push(0)
        by.push(0)
        bw.push(0)
        bh.push(0)
        ptStart.push(0)
        ptLen.push(0)
        fetchContour(node, y * step + startX, lval, isHole, startX - 1, y - 1)
        ctableNext.push(ctable[lval])
        ctable[lval] = node
        addChild(mainParent, node)

        // findNext() returns and is re-entered at pt = (x + 1, y) with prev re-read from the
        // (now marked) pixel at x and last_pos = lnbd (= lastX/lastY, kept as is).
        prev = im[row + x]
        continue // the loop's x++ gives x + 1
      }
      prev = p
      if ((prev & -2) !== 0) lastX = x
    }
    lastX = 0
    lastY = y + 1
    x = 1
    prev = 0
  }

  if (parent.length === 1) return []

  // contourTreeToResults: pre-order DFS, newest child first, root skipped
  const out: Points[] = []
  const stack: number[] = [0]
  const tmp: number[] = []
  while (stack.length > 0) {
    const idx = stack.pop() as number
    if (idx !== 0) {
      out.push(pool.slice(ptStart[idx] * 2, (ptStart[idx] + ptLen[idx]) * 2))
    }
    // push children from the last sibling back to the first, so the first child pops first
    tmp.length = 0
    let c = firstChild[idx]
    while (c !== -1) {
      tmp.push(c)
      c = nextSib[c]
    }
    for (let i = tmp.length - 1; i >= 0; i--) stack.push(tmp[i])
  }
  return out
}
