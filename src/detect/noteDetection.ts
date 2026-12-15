/**
 * Combines noteheads with stems, splits clumped noteheads and adds notes to staffs.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/note_detection.py (NoteheadWithStem, adjust_bbox, get_center, check_bbox_size,
 * split_clumps_of_noteheads, combine_noteheads_with_stems, add_notes_to_staffs).
 * Not ported: draw_onto_image (debug), eprint logging.
 *
 * Parity-relevant behaviours reproduced:
 *  - adjust_bbox slices `noteheads[y1:y2, x1:x2]` with Python/numpy semantics (negative indices count
 *    from the end, then clamp to [0, n]; stop <= start gives an empty region), but the top/bottom
 *    offsets use the RAW bbox[1] (not the normalised start), as Python does.
 *  - get_center uses int(round(x)) = round half to even.
 *  - check_bbox_size: `h // num_notes` is floor division on ints, sub boxes use round(bbox[1] + i*sub_h).
 *  - split_clumps_of_noteheads: bbox from int() (truncation) of the corners; new ellipses are
 *    BoundingEllipse((center, size, 0), contours, debug_id) with the polygon from ellipse2Poly.
 *  - combine_noteheads_with_stems: stable sort by box[0][1]; the first overlapping stem wins; a stem whose
 *    center y is smaller than the notehead's is UP, otherwise DOWN. (`used_stems` is write-only in Python.)
 *  - add_notes_to_staffs re-evaluates `staff.get_at(center[0])` inside the split loop with the ORIGINAL
 *    chunk's center (not the split notehead's), like Python.
 */
import type { Mask } from '../pre/types'
import { BoundingEllipse, type RotatedBoundingBox } from './boxes'
import * as constants from './constants'
import { Note, StemDirection, type Staff } from './model'
import { pyRound } from './np'

export type Rect = number[] // [x1, y1, x2, y2]

export class NoteheadWithStem {
  notehead: BoundingEllipse
  stem: RotatedBoundingBox | null
  stemDirection: StemDirection | null

  constructor(notehead: BoundingEllipse, stem: RotatedBoundingBox | null, stemDirection: StemDirection | null = null) {
    this.notehead = notehead
    this.stem = stem
    this.stemDirection = stemDirection
  }

  static fromParts(p: {
    notehead: BoundingEllipse
    stem: RotatedBoundingBox | null
    stemDirection: StemDirection | null
  }): NoteheadWithStem {
    return new NoteheadWithStem(p.notehead, p.stem, p.stemDirection)
  }
}

/** Python slice(start, stop) normalisation for a sequence of length n. */
function pySliceBounds(start: number, stop: number, n: number): [number, number] {
  const norm = (v: number): number => {
    if (v < 0) {
      v += n
      return v < 0 ? 0 : v
    }
    return v > n ? n : v
  }
  return [norm(start), norm(stop)]
}

export function adjustBbox(bbox: Rect, noteheads: Mask): Rect {
  const [y0, y1] = pySliceBounds(bbox[1], bbox[3], noteheads.height)
  const [x0, x1] = pySliceBounds(bbox[0], bbox[2], noteheads.width)
  let minY = Infinity
  let maxY = -Infinity
  for (let y = y0; y < y1; y++) {
    const row = y * noteheads.width
    for (let x = x0; x < x1; x++) {
      if (noteheads.data[row + x] > 0) {
        const ry = y - y0
        if (ry < minY) minY = ry
        if (ry > maxY) maxY = ry
        break
      }
    }
  }
  if (minY === Infinity) {
    // Invalid note. Will be eliminated with zero height.
    return bbox
  }
  const top = minY + bbox[1] - 1
  const bottom = maxY + bbox[1] + 1
  return [bbox[0], top, bbox[2], bottom]
}

export function getCenter(bbox: Rect): [number, number] {
  const cenY = pyRound((bbox[1] + bbox[3]) / 2)
  const cenX = pyRound((bbox[0] + bbox[2]) / 2)
  return [cenX, cenY]
}

export function checkBboxSize(bbox: Rect, noteheads: Mask, unitSize: number): Rect[] {
  const w = bbox[2] - bbox[0]
  const h = bbox[3] - bbox[1]
  const [cenX] = getCenter(bbox)
  const noteW = constants.NOTEHEAD_SIZE_RATIO * unitSize
  const noteH = unitSize

  let newBbox: Rect[] = []
  if (Math.abs(w - noteW) > Math.abs(w - noteW * 2)) {
    // Contains at least two notes, one left and one right.
    let leftBox: Rect = [bbox[0], bbox[1], cenX, bbox[3]]
    let rightBox: Rect = [cenX, bbox[1], bbox[2], bbox[3]]

    // Upper and lower bounds could have changed
    leftBox = adjustBbox(leftBox, noteheads)
    rightBox = adjustBbox(rightBox, noteheads)

    // Check recursively
    newBbox.push(...checkBboxSize(leftBox, noteheads, unitSize))
    newBbox.push(...checkBboxSize(rightBox, noteheads, unitSize))
  }

  // Check height
  if (newBbox.length > 0) {
    const tmpNew: Rect[] = []
    for (const box of newBbox) tmpNew.push(...checkBboxSize(box, noteheads, unitSize))
    newBbox = tmpNew
  } else {
    const numNotes = pyRound(h / noteH)
    if (numNotes > 0) {
      const subH = Math.floor(h / numNotes) // Python int // int
      for (let i = 0; i < numNotes; i++) {
        newBbox.push([bbox[0], pyRound(bbox[1] + i * subH), bbox[2], pyRound(bbox[1] + (i + 1) * subH)])
      }
    }
  }
  return newBbox
}

/** Note heads might be clumped together by the notehead detection algorithm. */
export function splitClumpsOfNoteheads(notehead: NoteheadWithStem, noteheads: Mask, staff: Staff): NoteheadWithStem[] {
  const nh = notehead.notehead
  const bbox: Rect = [
    Math.trunc(nh.topLeft[0]) + 0,
    Math.trunc(nh.topLeft[1]) + 0,
    Math.trunc(nh.bottomRight[0]) + 0,
    Math.trunc(nh.bottomRight[1]) + 0,
  ]
  const splitBoxes = checkBboxSize(bbox, noteheads, staff.averageUnitSize)
  if (splitBoxes.length <= 1) return [notehead]
  const result: NoteheadWithStem[] = []
  for (const box of splitBoxes) {
    const center = getCenter(box)
    const size: [number, number] = [box[2] - box[0], box[3] - box[1]]
    result.push(
      new NoteheadWithStem(
        new BoundingEllipse([center, size, 0], nh.contours, nh.debugId),
        notehead.stem,
        notehead.stemDirection,
      ),
    )
  }
  return result
}

/** Combines noteheads with their stems as this tells us what vertical lines are stems and which are bar lines. */
export function combineNoteheadsWithStems(
  noteheads: readonly BoundingEllipse[],
  stems: readonly RotatedBoundingBox[],
): NoteheadWithStem[] {
  const result: NoteheadWithStem[] = []
  const sorted = noteheads.slice().sort((a, b) => (a.box[0][1] < b.box[0][1] ? -1 : a.box[0][1] > b.box[0][1] ? 1 : 0))
  for (const notehead of sorted) {
    const thickened = notehead.makeBoxThicker(15)
    let foundStem = false
    for (const stem of stems) {
      if (stem.isOverlapping(thickened)) {
        const isStemAbove = stem.center[1] < notehead.center[1]
        const direction = isStemAbove ? StemDirection.UP : StemDirection.DOWN
        result.push(new NoteheadWithStem(notehead, stem, direction))
        foundStem = true
        break
      }
    }
    if (!foundStem) result.push(new NoteheadWithStem(notehead, null, null))
  }
  return result
}

export function addNotesToStaffs(
  staffs: readonly Staff[],
  noteheads: readonly NoteheadWithStem[],
  symbols: Mask,
  noteheadPred: Mask,
): Note[] {
  void symbols // unused by homr as well
  const result: Note[] = []
  for (const staff of staffs) {
    for (const noteheadChunk of noteheads) {
      if (!staff.isOnStaffZone(noteheadChunk.notehead)) continue
      const center = noteheadChunk.notehead.center
      let point = staff.getAt(center[0])
      if (point === null) continue
      if (
        noteheadChunk.notehead.size[0] < 0.5 * point.averageUnitSize ||
        noteheadChunk.notehead.size[1] < 0.5 * point.averageUnitSize
      ) {
        continue
      }
      for (const notehead of splitClumpsOfNoteheads(noteheadChunk, noteheadPred, staff)) {
        point = staff.getAt(center[0])
        if (point === null) continue
        if (
          notehead.notehead.size[0] < 0.5 * point.averageUnitSize ||
          notehead.notehead.size[0] > 3 * point.averageUnitSize ||
          notehead.notehead.size[1] < 0.5 * point.averageUnitSize ||
          notehead.notehead.size[1] > 2 * point.averageUnitSize
        ) {
          continue
        }
        const position = point.findPositionInUnitSizes(notehead.notehead)
        const note = new Note(notehead.notehead, position, notehead.stem, notehead.stemDirection)
        result.push(note)
        staff.addSymbol(note)
      }
    }
  }
  return result
}
