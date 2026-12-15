/**
 * Bounding boxes / ellipses of detected symbols and the box-merging used by homr.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/bounding_boxes.py (calculate_edges_of_rotated_rectangle,
 * do_polygons_overlap, AnyPolygon, BoundingBox, AngledBoundingBox, RotatedBoundingBox,
 * BoundingEllipse, _has_box_valid_size, create_rotated_bounding_boxes,
 * create_rotated_bounding_box, create_bounding_ellipses, _do_groups_overlap,
 * _merge_groups_recursive, _get_ellipse_for_whole_group, _get_box_for_whole_group,
 * UnionFind, _merge_groups_optimized, merge_overlaying_bounding_boxes).
 * Not ported: draw_onto_image (debug), create_lines (HoughLinesP, unused),
 * BoundingBox.extract / blank_everything_outside_of_box (image crops, unused by stage (b)).
 *
 * Parity-relevant behaviours reproduced:
 *  - AngledBoundingBox angle normalisation: >135 / <-135 shift by 180 WITHOUT swapping the size;
 *    >45 / <-45 shift by 90 AND swap the size. The polygon is built from the ORIGINAL
 *    (un-normalised) box, like Python.
 *  - __eq__ of AngledBoundingBox = value equality of `box` (tuple equality: -0 == 0, int == float);
 *    exposed as `equals()` and `boxKey()`. BoundingBox has no __eq__ (identity).
 *  - `left.size[0] // 2` is float floor division (pyFloorDiv); the two tan() expressions keep their
 *    exact operation order (`a / 180 * pi` vs `a * pi / 180.0`).
 *  - `d ** 0.5` in _can_shapes_possibly_touch: CPython calls libm pow(d, 0.5), which differs from
 *    sqrt in the last bit for ~0.05% of inputs; we use Math.sqrt (effect: only a >-comparison against
 *    the sum of two axis lengths can flip, when they agree to 1 ulp).
 *  - Float32 rounding of RotatedRect tuples happens inside the cv primitives, not here.
 *  - Merging: union-find with union-by-rank, groups emitted in insertion order of their roots
 *    (Python dict order), contours concatenated in group order.
 *  - Contour enumeration index `i` (debug_id) counts ALL contours, including the skipped ones.
 */
import type { GrayImage } from '../pre/types'
import { findContoursTree } from './cv/contours'
import { CvRng, ellipse2Poly, fitEllipse } from './cv/ellipse'
import { boxPointsInt, minAreaRect, pointPolygonTest, rotatedRectangleIntersectionType } from './cv/rotated'
import { INTERSECT_NONE, type RotatedRect } from './cv/types'
import * as constants from './constants'
import { pyFloorDiv } from './np'

/** Python int(x): truncation toward zero, never -0. */
function pyInt(x: number): number {
  return Math.trunc(x) + 0
}

export type Pt = [number, number]

/** Python tuple/list value equality for numeric (nested) sequences: -0 == 0, int == float. */
function seqEquals(a: unknown, b: unknown): boolean {
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false
    for (let i = 0; i < a.length; i++) if (!seqEquals(a[i], b[i])) return false
    return true
  }
  return a === b
}

/**
 * A string that is equal for two boxes iff Python `box_a == box_b` (tuples of numbers) holds
 * (-0.0 and 0.0 give the same key; 3 and 3.0 are the same JS number). NaN components are never
 * equal in Python; here they compare equal by key (not reachable for valid boxes).
 */
export function boxKey(box: RotatedRect | number[]): string {
  const parts: string[] = []
  const walk = (v: unknown): void => {
    if (Array.isArray(v)) {
      parts.push('[')
      for (const e of v) walk(e)
      parts.push(']')
    } else {
      parts.push(String((v as number) + 0)) // +0 turns -0 into 0
      parts.push(',')
    }
  }
  walk(box)
  return parts.join('')
}

export function calculateEdgesOfRotatedRectangle(box: RotatedRect): [Pt, Pt, Pt, Pt] {
  const halfW = box[1][0] / 2
  const halfH = box[1][1] / 2
  const center = box[0]
  const topLeft: Pt = [center[0] - halfW, center[1] - halfH]
  const bottomLeft: Pt = [center[0] + -halfW, center[1] + halfH]
  const topRight: Pt = [center[0] + halfW, center[1] + -halfH]
  const bottomRight: Pt = [center[0] + halfW, center[1] + halfH]
  return [topLeft, bottomLeft, topRight, bottomRight]
}

/** polygons are flat [x0,y0,x1,y1,...] */
export function doPolygonsOverlap(poly1: Int32Array, poly2: Int32Array): boolean {
  // Check if any point of one ellipse is inside the other ellipse
  for (let i = 0; i + 1 < poly1.length; i += 2) {
    if (pointPolygonTest(poly2, poly1[i], poly1[i + 1]) >= 0) return true
  }
  for (let i = 0; i + 1 < poly2.length; i += 2) {
    if (pointPolygonTest(poly1, poly2[i], poly2[i + 1]) >= 0) return true
  }
  return false
}

export class AnyPolygon {
  polygon: Int32Array
  constructor(polygon: Int32Array) {
    this.polygon = polygon
  }
}

/** A bounding box in the format of (x1, y1, x2, y2). No value equality (identity), like Python. */
export class BoundingBox extends AnyPolygon {
  debugId: number
  contours: Int32Array
  box: number[]
  center: Pt
  size: Pt
  rotatedBox: RotatedRect

  /** `polygon` is an optional precomputed value (used by fromParts). */
  constructor(box: number[], contours: Int32Array, debugId = 0, polygon?: Int32Array) {
    const center: Pt = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
    const size: Pt = [box[2] - box[0], box[3] - box[1]]
    const rotatedBox: RotatedRect = [center, size, 0]
    super(polygon ?? boxPointsInt(rotatedBox))
    this.debugId = debugId
    this.contours = contours
    this.box = box
    this.center = center
    this.size = size
    this.rotatedBox = rotatedBox
  }

  static fromParts(p: { box: number[]; polygon: Int32Array; contours?: Int32Array; debugId?: number }): BoundingBox {
    return new BoundingBox(p.box, p.contours ?? new Int32Array(0), p.debugId ?? 0, p.polygon)
  }

  increaseSizeInEachDimension(increase: number, imageSize: ArrayLike<number>): BoundingBox {
    return new BoundingBox(
      [
        Math.max(this.box[0] - increase, 0),
        Math.max(this.box[1] - increase, 0),
        Math.min(this.box[2] + increase, imageSize[1]),
        Math.min(this.box[3] + increase, imageSize[0]),
      ],
      this.contours,
      this.debugId,
    )
  }
}

export abstract class AngledBoundingBox extends AnyPolygon {
  debugId: number
  contours: Int32Array
  box: RotatedRect
  center: Pt
  size: Pt
  angle: number
  topLeft: Pt
  bottomLeft: Pt
  topRight: Pt
  bottomRight: Pt

  constructor(box: RotatedRect, contours: Int32Array, polygon: Int32Array, debugId = 0) {
    super(polygon)
    this.debugId = debugId
    this.contours = contours
    let angle = box[2]
    if (angle > 135) {
      angle = angle - 180
      this.box = [[box[0][0], box[0][1]], [box[1][0], box[1][1]], angle]
    } else if (angle < -135) {
      angle = angle + 180
      this.box = [[box[0][0], box[0][1]], [box[1][0], box[1][1]], angle]
    } else if (angle > 45) {
      angle = angle - 90
      this.box = [[box[0][0], box[0][1]], [box[1][1], box[1][0]], angle]
    } else if (angle < -45) {
      angle = angle + 90
      this.box = [[box[0][0], box[0][1]], [box[1][1], box[1][0]], angle]
    } else {
      this.box = [[box[0][0], box[0][1]], [box[1][0], box[1][1]], angle]
    }
    this.center = this.box[0]
    this.size = this.box[1]
    this.angle = this.box[2]
    ;[this.topLeft, this.bottomLeft, this.topRight, this.bottomRight] = calculateEdgesOfRotatedRectangle(this.box)
  }

  isOverlapping(other: AnyPolygon): boolean {
    if (!this.canShapesPossiblyTouch(other)) return false
    return doPolygonsOverlap(this.polygon, other.polygon)
  }

  isOverlappingWithAny(others: readonly AngledBoundingBox[]): boolean {
    for (const other of others) {
      if (this.isOverlapping(other)) return true
    }
    return false
  }

  /**
   * A fast check if the two shapes can possibly touch. If this returns false,
   * the two shapes do not touch.
   */
  canShapesPossiblyTouch(other: AnyPolygon): boolean {
    const [center1, axes1] = this.box
    let center2: readonly number[]
    let axes2: readonly number[]
    if (other instanceof BoundingBox) {
      ;[center2, axes2] = other.rotatedBox
    } else if (other instanceof AngledBoundingBox) {
      ;[center2, axes2] = other.box
    } else {
      throw new Error(`Unknown type ${(other as object).constructor?.name}`)
    }
    const majorAxis1 = Math.max(axes1[0], axes1[1])
    const majorAxis2 = Math.max(axes2[0], axes2[1])

    // Calculate the distance between the centers
    const dx = center1[0] - center2[0]
    const dy = center1[1] - center2[1]
    const distance = Math.sqrt(dx * dx + dy * dy)

    // If the distance is greater than the sum of the major axes, the rectangles do not overlap
    if (distance > majorAxis1 + majorAxis2) return false
    return true
  }

  /** Python __eq__: value equality of `box` (against any AngledBoundingBox). */
  equals(other: unknown): boolean {
    if (other instanceof AngledBoundingBox) return seqEquals(this.box, other.box)
    return false
  }

  /** Python hash(self.box) stand-in: equal for boxes that compare equal. */
  hashKey(): string {
    return boxKey(this.box)
  }

  toString(): string {
    return `${JSON.stringify(this.box)}`
  }
}

export class RotatedBoundingBox extends AngledBoundingBox {
  /** `polygon` is an optional precomputed value (used by fromParts). */
  constructor(box: RotatedRect, contours: Int32Array, debugId = 0, polygon?: Int32Array) {
    super(box, contours, polygon ?? boxPointsInt(box), debugId)
  }

  /** Rebuild from already-computed fields (box = the normalised self.box of the Python object). */
  static fromParts(p: {
    box: RotatedRect
    polygon: Int32Array
    contours?: Int32Array
    debugId?: number
  }): RotatedBoundingBox {
    return new RotatedBoundingBox(p.box, p.contours ?? new Int32Array(0), p.debugId ?? 0, p.polygon)
  }

  isIntersecting(other: RotatedBoundingBox): boolean {
    if (!this.canShapesPossiblyTouch(other)) return false
    // TODO(homr): How is this different from is_overlapping?
    return rotatedRectangleIntersectionType(this.box, other.box) !== INTERSECT_NONE
  }

  ensureMinDimension(minWidth: number, minHeight: number): RotatedBoundingBox {
    return new RotatedBoundingBox(
      [
        [this.box[0][0], this.box[0][1]],
        [Math.max(this.box[1][0], minWidth), Math.max(this.box[1][1], minHeight)],
        this.box[2],
      ],
      this.contours,
      this.debugId,
    )
  }

  makeBoxThicker(thickness: number): RotatedBoundingBox {
    if (thickness <= 0) return this
    // We tried to move the center by int(thickness / 2), however this gave much worse results
    // for some examples. Downstream code depends on the behavior which we have today.
    return new RotatedBoundingBox(
      [
        [this.box[0][0], this.box[0][1]],
        [this.box[1][0] + thickness, this.box[1][1] + thickness],
        this.box[2],
      ],
      this.contours,
      this.debugId,
    )
  }

  moveToXHorizontalBy(xDelta: number): RotatedBoundingBox {
    const newX = this.center[0] + xDelta
    return new RotatedBoundingBox([[newX, this.center[1]], this.box[1], this.box[2]], this.contours, this.debugId)
  }

  makeBoxTaller(thickness: number): RotatedBoundingBox {
    return new RotatedBoundingBox(
      [
        [this.box[0][0], this.box[0][1]],
        [this.box[1][0], this.box[1][1] + thickness],
        this.box[2],
      ],
      this.contours,
      this.debugId,
    )
  }

  makeBoxTallerKeepCenter(thickness: number): RotatedBoundingBox {
    return new RotatedBoundingBox(
      [
        [this.box[0][0], this.box[0][1] - Math.floor(thickness / 2)], // python int // 2
        [this.box[1][0], this.box[1][1] + thickness],
        this.box[2],
      ],
      this.contours,
      this.debugId,
    )
  }

  getCenterExtrapolated(x: number): number {
    return (x - this.box[0][0]) * Math.tan((this.box[2] / 180) * Math.PI) + this.box[0][1]
  }

  isOverlappingExtrapolated(other: RotatedBoundingBox, unitSize: number): boolean {
    // Pick left and right by x-coordinate of the first box corner
    let left: RotatedBoundingBox
    let right: RotatedBoundingBox
    if (this.box[0][0] > other.box[0][0]) {
      left = other
      right = this
    } else {
      left = this
      right = other
    }

    const centerX = (left.center[0] + right.center[0]) * 0.5

    const tolerance = constants.toleranceForStaffLineDetection(unitSize)
    const maxGap = constants.maxLineGapSize(unitSize)

    if (
      centerX - left.center[0] - pyFloorDiv(left.size[0], 2) > maxGap ||
      right.center[0] - centerX - pyFloorDiv(right.size[0], 2) > maxGap
    ) {
      return false
    }

    // Compute extrapolated y-values, same as get_center_extrapolated but inlined
    const leftAngle = Math.tan((left.box[2] * Math.PI) / 180.0)
    const rightAngle = Math.tan((right.box[2] * Math.PI) / 180.0)

    const leftY = (centerX - left.box[0][0]) * leftAngle + left.box[0][1]
    const rightY = (centerX - right.box[0][0]) * rightAngle + right.box[0][1]

    return Math.abs(leftY - rightY) <= tolerance
  }

  toBoundingBox(): BoundingBox {
    return new BoundingBox(
      [
        pyInt(this.topLeft[0]),
        pyInt(this.topLeft[1]),
        pyInt(this.bottomRight[0]),
        pyInt(this.bottomRight[1]),
      ],
      this.contours,
      this.debugId,
    )
  }
}

export class BoundingEllipse extends AngledBoundingBox {
  /** `polygon` is an optional precomputed value (used by fromParts). */
  constructor(box: RotatedRect, contours: Int32Array, debugId = 0, polygon?: Int32Array) {
    super(
      box,
      contours,
      polygon ??
        ellipse2Poly(
          pyInt(box[0][0]),
          pyInt(box[0][1]),
          pyInt(box[1][0] / 2),
          pyInt(box[1][1] / 2),
          pyInt(box[2]),
          0,
          360,
          1,
        ),
      debugId,
    )
  }

  static fromParts(p: {
    box: RotatedRect
    polygon: Int32Array
    contours?: Int32Array
    debugId?: number
  }): BoundingEllipse {
    return new BoundingEllipse(p.box, p.contours ?? new Int32Array(0), p.debugId ?? 0, p.polygon)
  }

  makeBoxThicker(thickness: number): BoundingEllipse {
    return new BoundingEllipse(
      [
        [this.box[0][0], this.box[0][1]],
        [this.box[1][0] + thickness, this.box[1][1] + thickness],
        this.box[2],
      ],
      this.contours,
      this.debugId,
    )
  }

  makeBoxTaller(thickness: number): RotatedBoundingBox {
    return new RotatedBoundingBox(
      [
        [this.box[0][0], this.box[0][1]],
        [this.box[1][0], this.box[1][1] + thickness],
        this.box[2],
      ],
      this.contours,
      this.debugId,
    )
  }
}

export function hasBoxValidSize(box: RotatedRect): boolean {
  return !Number.isNaN(box[1][0]) && !Number.isNaN(box[1][1]) && box[1][0] > 0 && box[1][1] > 0
}

export interface BoxCreationOptions {
  skipMerging?: boolean
  minSize?: [number, number] | null
  maxSize?: [number, number] | null
  thickenBoxes?: number | null
}

export function createRotatedBoundingBoxes(img: GrayImage, opts: BoxCreationOptions = {}): RotatedBoundingBox[] {
  const skipMerging = opts.skipMerging ?? false
  const minSize = opts.minSize ?? null
  const maxSize = opts.maxSize ?? null
  const thickenBoxes = opts.thickenBoxes ?? null
  const contours = findContoursTree(img)
  let boxes: RotatedBoundingBox[] = []
  for (let i = 0; i < contours.length; i++) {
    const countour = contours[i]
    const fitBox = minAreaRect(countour)
    if (!hasBoxValidSize(fitBox)) continue
    const box = new RotatedBoundingBox(fitBox, countour, i)
    if (minSize !== null && (box.size[0] < minSize[0] || box.size[1] < minSize[1])) continue
    if (maxSize !== null) {
      if (maxSize[0] > 0 && box.size[0] > maxSize[0]) continue
      if (maxSize[1] > 0 && box.size[1] > maxSize[1]) continue
    }
    boxes.push(box)
  }
  if (skipMerging) return boxes
  if (thickenBoxes !== null) {
    boxes = boxes.map((b) => b.makeBoxThicker(thickenBoxes))
  }
  return getBoxForWholeGroup(mergeOverlayingBoundingBoxes(boxes))
}

export function createRotatedBoundingBox(contour: Int32Array, debugId: number): RotatedBoundingBox {
  const box = minAreaRect(contour)
  return new RotatedBoundingBox(box, contour, debugId)
}

/** `rng` is the shared cv::theRNG() state consumed by fitEllipse (in Python call order). */
export function createBoundingEllipses(img: GrayImage, opts: BoxCreationOptions, rng: CvRng): BoundingEllipse[] {
  const skipMerging = opts.skipMerging ?? false
  const minSize = opts.minSize ?? null
  const maxSize = opts.maxSize ?? null
  const contours = findContoursTree(img)
  const boxes: BoundingEllipse[] = []
  for (let i = 0; i < contours.length; i++) {
    const countour = contours[i]
    const minLengthToFitEllipse = 5 // this is a requirement by opencv
    if (countour.length / 2 < minLengthToFitEllipse) continue
    const fitBox = fitEllipse(countour, rng)
    if (!hasBoxValidSize(fitBox)) continue
    const box = new BoundingEllipse(fitBox, countour, i)
    if (minSize !== null && (box.size[0] < minSize[0] || box.size[1] < minSize[1])) continue
    if (maxSize !== null && (box.size[0] > maxSize[0] || box.size[1] > maxSize[1])) continue
    boxes.push(box)
  }
  if (skipMerging) return boxes
  return getEllipseForWholeGroup(mergeOverlayingBoundingBoxes(boxes))
}

export type GroupOverlapFn = (g1: AngledBoundingBox[], g2: AngledBoundingBox[]) => boolean

export function doGroupsOverlap(group1: AngledBoundingBox[], group2: AngledBoundingBox[]): boolean {
  for (const box1 of group1) {
    for (const box2 of group2) {
      if (box1.isOverlapping(box2)) return true
    }
  }
  return false
}

/** `overlap` defaults to doGroupsOverlap (injectable for tests). */
export function mergeGroupsRecursive(
  groups: AngledBoundingBox[][],
  step: number,
  overlap: GroupOverlapFn = doGroupsOverlap,
): AngledBoundingBox[][] {
  const stepLimit = 10
  if (step > stepLimit) {
    // Python: eprint("Too many steps in _merge_groups_recursive, giving back current results")
    return groups
  }
  let numberOfChanges = 0
  const merged: AngledBoundingBox[][] = []
  const usedGroups = new Set<number>()
  for (let i = 0; i < groups.length; i++) {
    const group = groups[i]
    let matchFound = false
    if (usedGroups.has(i)) continue
    for (let j = i + 1; j < groups.length; j++) {
      if (usedGroups.has(j)) continue
      const otherGroup = groups[j]
      if (overlap(group, otherGroup)) {
        merged.push(group.concat(otherGroup))
        numberOfChanges += 1
        usedGroups.add(j)
        matchFound = true
        break
      }
    }
    if (!matchFound) merged.push(group)
  }

  if (numberOfChanges === 0) return merged
  return mergeGroupsRecursive(merged, step + 1, overlap)
}

function concatContours(group: AngledBoundingBox[]): Int32Array {
  let total = 0
  for (const b of group) total += b.contours.length
  const out = new Int32Array(total)
  let o = 0
  for (const b of group) {
    out.set(b.contours, o)
    o += b.contours.length
  }
  return out
}

export function getEllipseForWholeGroup(groups: AngledBoundingBox[][]): BoundingEllipse[] {
  const result: BoundingEllipse[] = []
  for (const group of groups) {
    const completeContour = concatContours(group)
    const box = minAreaRect(completeContour)
    result.push(new BoundingEllipse(box, completeContour))
  }
  return result
}

export function getBoxForWholeGroup(groups: AngledBoundingBox[][]): RotatedBoundingBox[] {
  const result: RotatedBoundingBox[] = []
  for (const group of groups) {
    const completeContour = concatContours(group)
    const box = minAreaRect(completeContour)
    result.push(new RotatedBoundingBox(box, completeContour))
  }
  return result
}

export class UnionFind {
  parent: number[]
  rank: number[]

  constructor(n: number) {
    this.parent = Array.from({ length: n }, (_, i) => i)
    this.rank = new Array<number>(n).fill(0)
  }

  find(x: number): number {
    if (this.parent[x] !== x) {
      this.parent[x] = this.find(this.parent[x])
    }
    return this.parent[x]
  }

  union(x: number, y: number): void {
    const rootX = this.find(x)
    const rootY = this.find(y)

    if (rootX !== rootY) {
      // Union by rank to keep the tree flat
      if (this.rank[rootX] > this.rank[rootY]) {
        this.parent[rootY] = rootX
      } else if (this.rank[rootX] < this.rank[rootY]) {
        this.parent[rootX] = rootY
      } else {
        this.parent[rootY] = rootX
        this.rank[rootX] += 1
      }
    }
  }
}

/** `overlap` defaults to doGroupsOverlap (injectable for tests). */
export function mergeGroupsOptimized(
  groups: AngledBoundingBox[][],
  overlap: GroupOverlapFn = doGroupsOverlap,
): AngledBoundingBox[][] {
  const n = groups.length
  const uf = new UnionFind(n)

  // Try to find overlaps and union groups that overlap
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (overlap(groups[i], groups[j])) uf.union(i, j)
    }
  }

  // Create merged groups based on the union-find results (Map keeps insertion order like dict)
  const mergedGroups = new Map<number, AngledBoundingBox[]>()
  for (let i = 0; i < n; i++) {
    const root = uf.find(i)
    let g = mergedGroups.get(root)
    if (g === undefined) {
      g = []
      mergedGroups.set(root, g)
    }
    for (const b of groups[i]) g.push(b)
  }

  return Array.from(mergedGroups.values())
}

export function mergeOverlayingBoundingBoxes(
  boxes: readonly AngledBoundingBox[],
  overlap: GroupOverlapFn = doGroupsOverlap,
): AngledBoundingBox[][] {
  const initialGroups: AngledBoundingBox[][] = []
  for (const box of boxes) initialGroups.push([box])
  return mergeGroupsOptimized(initialGroups, overlap)
}
