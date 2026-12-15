/**
 * Domain model of detected staffs and the symbols on them.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/model.py (InputPredictions, SymbolOnStaff, Accidental, Rest, StemDirection,
 * NoteHeadType, note_names, Note, BarLine, Clef, StaffPoint, Staff, MultiStaff).
 * Not ported: draw_onto_image (debug).
 *
 * Parity-relevant behaviours reproduced:
 *  - Staff, StaffPoint, MultiStaff, Note have NO value equality: identity (=== / Map / Set keys).
 *  - copy() of symbols rebuilds from the constructor args only (Note.copy drops hasDot, beams,
 *    flags, circleOfFifth; Rest.copy drops hasDot) exactly like Python.
 *  - StaffPoint.averageUnitSize = np.mean(np.diff(y)); findPositionInUnitSizes uses np.argmin
 *    (FIRST minimum) and Python round() (half to even).
 *  - Staff.merge: dicts keyed by int(round(x)) (later points overwrite), keys intersected and sorted.
 *  - Staff.getAt: Python min() keeps the FIRST minimum.
 *  - MultiStaff sorts staffs by minY (stable); merge uses identity for staffs and box VALUE
 *    equality for connections (RotatedBoundingBox.__eq__).
 */
import { BoundingBox, BoundingEllipse, RotatedBoundingBox } from './boxes'
import * as constants from './constants'
import { npDiff, npMean, npMedian, pyRound } from './np'

export type { InputPredictions } from '../pre/types'

export type Pt = [number, number]
export type CoordinateTransformation = (p: Pt) => Pt

export abstract class SymbolOnStaff {
  center: Pt

  constructor(center: Pt) {
    this.center = center
  }

  abstract copy(): SymbolOnStaff

  transformCoordinates(transformation: CoordinateTransformation): this {
    const copy = this.copy() as this
    copy.center = transformation(this.center)
    return copy
  }
}

export class Accidental extends SymbolOnStaff {
  box: BoundingBox
  position: number

  constructor(box: BoundingBox, position: number) {
    super(box.center)
    this.box = box
    this.position = position
  }

  toString(): string {
    return 'Accidental(' + String(this.center) + ')'
  }

  copy(): Accidental {
    return new Accidental(this.box, this.position)
  }
}

export class Rest extends SymbolOnStaff {
  box: BoundingBox
  hasDot = false

  constructor(box: BoundingBox) {
    super(box.center)
    this.box = box
  }

  toString(): string {
    return 'Rest(' + String(this.center) + ')'
  }

  copy(): Rest {
    return new Rest(this.box)
  }
}

export const StemDirection = { UP: 1, DOWN: 2 } as const
export type StemDirection = (typeof StemDirection)[keyof typeof StemDirection]

export const NoteHeadType = { HOLLOW: 1, SOLID: 2 } as const
export type NoteHeadType = (typeof NoteHeadType)[keyof typeof NoteHeadType]

/** Python NoteHeadType.__str__ */
export function noteHeadTypeToString(t: NoteHeadType): string {
  if (t === NoteHeadType.HOLLOW) return 'O'
  if (t === NoteHeadType.SOLID) return '*'
  throw new Error('Unknown NoteHeadType')
}

export const noteNames = ['C', 'D', 'E', 'F', 'G', 'A', 'B']

export class Note extends SymbolOnStaff {
  box: BoundingEllipse
  position: number
  hasDot = false
  stem: RotatedBoundingBox | null
  circleOfFifth = 0
  stemDirection: StemDirection | null
  beams: RotatedBoundingBox[] = []
  flags: RotatedBoundingBox[] = []

  constructor(
    box: BoundingEllipse,
    position: number,
    stem: RotatedBoundingBox | null,
    stemDirection: StemDirection | null,
  ) {
    super(box.center)
    this.box = box
    this.position = position
    this.stem = stem
    this.stemDirection = stemDirection
  }

  /** Rebuild an instance from already-computed fields (center defaults to box.center). */
  static fromParts(p: {
    box: BoundingEllipse
    position: number
    stem: RotatedBoundingBox | null
    stemDirection: StemDirection | null
    hasDot?: boolean
    center?: Pt
  }): Note {
    const n = new Note(p.box, p.position, p.stem, p.stemDirection)
    if (p.hasDot !== undefined) n.hasDot = p.hasDot
    if (p.center !== undefined) n.center = p.center
    return n
  }

  toString(): string {
    return 'Note(' + String(this.center) + ', ' + String(this.position) + ')'
  }

  copy(): Note {
    return new Note(this.box, this.position, this.stem, this.stemDirection)
  }
}

export class BarLine extends SymbolOnStaff {
  box: RotatedBoundingBox

  constructor(box: RotatedBoundingBox) {
    super(box.center)
    this.box = box
  }

  toString(): string {
    return 'BarLine(' + String(this.center) + ')'
  }

  copy(): BarLine {
    return new BarLine(this.box)
  }
}

export class Clef extends SymbolOnStaff {
  box: BoundingBox

  constructor(box: BoundingBox) {
    super(box.center)
    this.box = box
  }

  toString(): string {
    return 'Clef(' + String(this.center) + ')'
  }

  copy(): Clef {
    return new Clef(this.box)
  }
}

export class StaffPoint {
  x: number
  y: number[]
  angle: number
  averageUnitSize: number

  constructor(x: number, y: number[], angle: number) {
    if (y.length % constants.numberOfLinesOnAStaff !== 0) {
      throw new Error('A staff must consist of 5, 10, ... lines')
    }
    this.x = x
    this.y = y
    this.angle = angle
    this.averageUnitSize = npMean(npDiff(y))
  }

  /** Rebuild from already-computed fields (averageUnitSize recomputed like the constructor). */
  static fromParts(p: { x: number; y: number[]; angle: number; averageUnitSize?: number }): StaffPoint {
    const sp = new StaffPoint(p.x, p.y, p.angle)
    if (p.averageUnitSize !== undefined) sp.averageUnitSize = p.averageUnitSize
    return sp
  }

  merge(other: StaffPoint): StaffPoint {
    if (Math.abs(this.x - other.x) > 1e-3) {
      throw new Error("Can't merge points at different positions")
    }
    const y: number[] = []
    y.push(...this.y)
    y.push(...other.y)
    const angle = (this.angle + other.angle) / 2
    return new StaffPoint(this.x, y.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)), angle)
  }

  findPositionInUnitSizes(box: { center: readonly number[] }): number {
    const center = box.center
    // np.argmin of |y - center_y|: first minimum
    let idxOfClosestY = 0
    let best = Math.abs(this.y[0] - center[1])
    for (let i = 1; i < this.y.length; i++) {
      const d = Math.abs(this.y[i] - center[1])
      if (d < best) {
        best = d
        idxOfClosestY = i
      }
    }
    const distance = this.y[idxOfClosestY] - center[1]
    const distanceInUnitSizes = pyRound((2 * distance) / this.averageUnitSize)
    const position = 2 * (this.y.length - idxOfClosestY) + distanceInUnitSizes - 1
    return position
  }

  transformCoordinates(transformation: CoordinateTransformation): StaffPoint {
    const xy = this.y.map((yValue) => transformation([this.x, yValue]))
    const averageX = npMean(xy.map(([x]) => x))
    return new StaffPoint(averageX, xy.map(([, y]) => y), this.angle)
  }

  toBoundingBox(): BoundingBox {
    return new BoundingBox(
      [Math.trunc(this.x) + 0, Math.trunc(this.y[0]) + 0, Math.trunc(this.x) + 0, Math.trunc(this.y[this.y.length - 1]) + 0],
      new Int32Array(0),
      -2,
    )
  }

  toString(): string {
    return 'P(' + String(this.x) + ',' + String(this.y[2]) + ')'
  }
}

export class Staff {
  grid: StaffPoint[]
  minX: number
  maxX: number
  minY: number
  maxY: number
  averageUnitSize: number
  symbols: SymbolOnStaff[] = []
  isGrandstaff = false
  yTolerance: number

  constructor(grid: StaffPoint[]) {
    this.grid = grid
    this.minX = grid[0].x
    this.maxX = grid[grid.length - 1].x
    let minY = Infinity
    let maxY = -Infinity
    let first = true
    for (const p of grid) {
      for (const v of p.y) {
        if (first || v < minY) minY = v
        if (first || v > maxY) maxY = v
        first = false
      }
    }
    this.minY = minY
    this.maxY = maxY
    this.averageUnitSize = npMedian(grid.map((p) => p.averageUnitSize))
    this.yTolerance = constants.maxNumberOfLedgerLines * this.averageUnitSize
  }

  isOnStaffZone(item: { center: readonly number[] }): boolean {
    const point = this.getAt(item.center[0])
    if (point === null) return false
    if (item.center[1] > point.y[point.y.length - 1] + this.yTolerance || item.center[1] < point.y[0] - this.yTolerance) {
      return false
    }
    return true
  }

  merge(other: Staff): Staff {
    const gridA = new Map<number, StaffPoint>()
    for (const p of this.grid) gridA.set(pyRound(p.x), p)
    const gridB = new Map<number, StaffPoint>()
    for (const p of other.grid) gridB.set(pyRound(p.x), p)
    const xPositions: number[] = []
    for (const k of gridA.keys()) if (gridB.has(k)) xPositions.push(k)
    xPositions.sort((a, b) => a - b)

    const grid = xPositions.map((x) => gridA.get(x)!.merge(gridB.get(x)!))
    const result = new Staff(grid)
    result.symbols.push(...this.symbols)
    result.symbols.push(...other.symbols)
    result.isGrandstaff = true
    return result
  }

  addSymbol(symbol: SymbolOnStaff): void {
    this.symbols.push(symbol)
  }

  getAt(x: number): StaffPoint | null {
    // Python min(): first minimum wins
    let closest = this.grid[0]
    let best = Math.abs(closest.x - x)
    for (let i = 1; i < this.grid.length; i++) {
      const d = Math.abs(this.grid[i].x - x)
      if (d < best) {
        best = d
        closest = this.grid[i]
      }
    }
    if (Math.abs(closest.x - x) > constants.staffPositionTolerance) return null
    return closest
  }

  yDistanceTo(point: readonly number[]): number {
    const staffPoint = this.getAt(point[0])
    if (staffPoint === null) return 1e10 // Something large to mimic infinity
    let m = Infinity
    for (const y of staffPoint.y) {
      const d = Math.abs(y - point[1])
      if (d < m) m = d
    }
    return m
  }

  getBarLines(): BarLine[] {
    return this.symbols.filter((s): s is BarLine => s instanceof BarLine)
  }

  getClefs(): Clef[] {
    return this.symbols.filter((s): s is Clef => s instanceof Clef)
  }

  getNotes(): Note[] {
    return this.symbols.filter((s): s is Note => s instanceof Note)
  }

  extendToXRange(minX: number, maxX: number): Staff {
    const grid = this.grid.slice()

    if (minX >= 0 && minX < grid[0].x) {
      grid.unshift(new StaffPoint(minX, grid[0].y, grid[0].angle))
    }
    if (maxX >= 0 && maxX > grid[grid.length - 1].x) {
      grid.push(new StaffPoint(maxX, grid[grid.length - 1].y, grid[grid.length - 1].angle))
    }

    return new Staff(grid)
  }

  getNumberOfNotes(): number {
    let result = 0
    for (const symbol of this.symbols) {
      if (symbol instanceof Note) result += 1
    }
    return result
  }

  getAllExceptNotes(): SymbolOnStaff[] {
    return this.symbols.filter((s) => !(s instanceof Note))
  }

  toString(): string {
    return 'Staff(' + this.symbols.map((s) => s.toString()).join(', ') + ')'
  }

  /** Python: Staff(self.grid) (shares the grid list; symbols / is_grandstaff are NOT copied). */
  copy(): Staff {
    return new Staff(this.grid)
  }

  transformCoordinates(transformation: CoordinateTransformation): Staff {
    const copy = new Staff(this.grid.map((point) => point.transformCoordinates(transformation)))
    copy.symbols = this.symbols.map((symbol) => symbol.transformCoordinates(transformation))
    copy.isGrandstaff = this.isGrandstaff
    return copy
  }
}

/** A grand staff or a staff with multiple voices. */
export class MultiStaff {
  staffs: Staff[]
  connections: RotatedBoundingBox[]

  constructor(staffs: Staff[], connections: RotatedBoundingBox[]) {
    // sorted() is stable; so is Array.prototype.sort
    this.staffs = staffs.slice().sort((a, b) => (a.minY < b.minY ? -1 : a.minY > b.minY ? 1 : 0))
    this.connections = connections
  }

  merge(other: MultiStaff): MultiStaff {
    const uniqueStaffs: Staff[] = []
    const uniqueConnections: RotatedBoundingBox[] = []
    for (const staff of this.staffs.concat(other.staffs)) {
      if (!uniqueStaffs.includes(staff)) uniqueStaffs.push(staff)
    }
    for (const connection of this.connections.concat(other.connections)) {
      // Python `in`: identity first, then __eq__ (box value equality)
      if (!uniqueConnections.some((c) => c === connection || c.equals(connection))) {
        uniqueConnections.push(connection)
      }
    }
    return new MultiStaff(uniqueStaffs, uniqueConnections)
  }

  /**
   * Blindly creates grandstaffs, by combining staff 0&1, 2&3, ...
   * for odd numbers of staffs the first staff will be a single staff
   */
  createGrandstaffs(): MultiStaff {
    const n = this.staffs.length
    if (n === 0) return this

    const result: Staff[] = []
    let i = 0

    if (n % 2 === 1) {
      result.push(this.staffs[0])
      i = 1
    }

    while (i + 1 < n) {
      result.push(this.staffs[i].merge(this.staffs[i + 1]))
      i += 2
    }

    if (i < n) result.push(this.staffs[i])

    return new MultiStaff(result, this.connections)
  }

  breakApart(): MultiStaff[] {
    return this.staffs.map((staff) => new MultiStaff([staff], []))
  }
}
