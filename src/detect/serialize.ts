/**
 * Dump-format (de)serialisers, trace recorder and comparison helpers for the homr stage-(b) port.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Mirrors sidecar/tools/dump_homr_detect.py (the Python dumper that produced the goldens):
 *  - serializers TS object -> dump JSON (rbox / ell / bbox / segment / anchor / rawstaff / staffpoint /
 *    note / staff / multistaff) with the dumper's index-reference rules (identity maps, first index wins
 *    like `dict.setdefault(id(o), len)`);
 *  - TraceRecorder: `trace(name, value)` (pass as DetectOptions.trace) snapshots every traced value
 *    IMMEDIATELY (later stages mutate staffs) and keeps the identity maps in trace order;
 *  - deserializers dump JSON -> TS objects through the classes' static fromParts, resolving references,
 *    so isolated checks can feed Python's exact inputs into each TS function;
 *  - deepCompare / compareDetect / compareError: structural comparison with exact float semantics.
 *
 * Pure TS (no node imports): the callers read the files.
 */
import type { GrayImage, InputPredictions } from '../pre/types'
import {
  BoundingBox,
  BoundingEllipse,
  RotatedBoundingBox,
  type AngledBoundingBox,
} from './boxes'
import type { RotatedRect } from './cv/types'
import { Note, Staff, StaffPoint, type MultiStaff, type SymbolOnStaff, type StemDirection } from './model'
import { NoteheadWithStem } from './noteDetection'
import { RawStaff, StaffAnchor, StaffLineSegment } from './staffDetection'

export type Trace = (name: string, value: unknown) => void

// ------------------------------------------------------------------ JSON helpers

type Json = unknown

/** numpy/python scalar -> JSON-safe value (NaN/inf as strings, like the dumper's f()). */
export function jf(x: number): number | string {
  if (Number.isNaN(x)) return 'NaN'
  if (x === Infinity) return 'Infinity'
  if (x === -Infinity) return '-Infinity'
  return x
}

function jfl(a: ArrayLike<number>): (number | string)[] {
  const out: (number | string)[] = new Array(a.length)
  for (let i = 0; i < a.length; i++) out[i] = jf(a[i])
  return out
}

/** Inverse of jf for values read back from the dump. */
export function unjf(x: unknown): number {
  if (x === 'NaN') return NaN
  if (x === 'Infinity') return Infinity
  if (x === '-Infinity') return -Infinity
  return x as number
}

/** Identity map keeping insertion order; the FIRST index of an object wins (dict.setdefault). */
export class IdMap<T extends object = object> {
  objs: T[] = []
  idx = new Map<T, number>()

  constructor(objs?: readonly T[]) {
    for (const o of objs ?? []) this.add(o)
  }

  add(o: T): void {
    if (!this.idx.has(o)) this.idx.set(o, this.objs.length)
    this.objs.push(o)
  }

  get(o: T): number | null {
    const i = this.idx.get(o)
    return i === undefined ? null : i
  }

  need(o: T, what: string): number {
    const i = this.idx.get(o)
    if (i === undefined) throw new Error(`object not found in id map: ${what}`)
    return i
  }
}

// ------------------------------------------------------------------ serializer

export class DumpSerializer {
  noteheads = new IdMap<BoundingEllipse>()
  stems = new IdMap<RotatedBoundingBox>()
  barLines = new IdMap<RotatedBoundingBox>()
  frags = new IdMap<RotatedBoundingBox>()
  braceDot = new IdMap<RotatedBoundingBox>()
  anchors = new IdMap<StaffAnchor>()
  rawStaffs = new IdMap<RawStaff>()
  resampled = new IdMap<Staff>()
  sortedStaffs = new IdMap<Staff>()
  notes = new IdMap<Note>()

  /** RotatedBoundingBox / BoundingEllipse -> {box, polygon, contours, id}. */
  rbox(b: AngledBoundingBox): Record<string, Json> {
    return {
      box: [[jf(b.box[0][0]), jf(b.box[0][1])], [jf(b.box[1][0]), jf(b.box[1][1])], jf(b.box[2])],
      polygon: Array.from(b.polygon),
      contours: Array.from(b.contours),
      id: b.debugId,
    }
  }

  ell(b: BoundingEllipse): Record<string, Json> {
    return this.rbox(b)
  }

  bbox(b: BoundingBox): Record<string, Json> {
    return { box: jfl(b.box), polygon: Array.from(b.polygon), id: b.debugId }
  }

  segment(s: StaffLineSegment): Record<string, Json> {
    return {
      id: s.debugId,
      frags: s.staffFragments.map((fr) => this.frags.need(fr, 'segment fragment')),
      min_x: jf(s.minX),
      max_x: jf(s.maxX),
      min_y: jf(s.minY),
      max_y: jf(s.maxY),
    }
  }

  anchor(a: StaffAnchor): Record<string, Json> {
    return {
      symbol: this.rbox(a.symbol),
      staff_lines: a.staffLines.map((s) => this.segment(s)),
      unit_sizes: jfl(a.unitSizes),
      average_unit_size: jf(a.averageUnitSize),
      min_y: jf(a.minY),
      max_y: jf(a.maxY),
      y_range: [a.yRange.start, a.yRange.stop],
      zone: [a.zone.start, a.zone.stop],
    }
  }

  rawstaff(r: RawStaff): Record<string, Json> {
    const d = this.rbox(r)
    d.staff_id = r.staffId
    d.lines = r.lines.map((s) => this.segment(s))
    d.anchors = r.anchors.map((a) => this.anchor(a))
    d.min_x = jf(r.minX)
    d.max_x = jf(r.maxX)
    d.min_y = jf(r.minY)
    d.max_y = jf(r.maxY)
    return d
  }

  staffpoint(p: StaffPoint): Record<string, Json> {
    return { x: jf(p.x), y: jfl(p.y), angle: jf(p.angle), average_unit_size: jf(p.averageUnitSize) }
  }

  note(n: Note): Record<string, Json> {
    return {
      box: this.rbox(n.box),
      notehead_ref: this.noteheads.get(n.box),
      position: n.position,
      stem_ref: n.stem === null ? null : this.stems.get(n.stem),
      stem_direction: n.stemDirection === null ? null : n.stemDirection,
      has_dot: !!n.hasDot,
      center: jfl(n.center),
    }
  }

  staff(s: Staff): Record<string, Json> {
    const symbols = s.symbols.map((sym) => (sym instanceof Note ? this.note(sym) : { type: sym.constructor.name }))
    return {
      grid: s.grid.map((p) => this.staffpoint(p)),
      min_x: jf(s.minX),
      max_x: jf(s.maxX),
      min_y: jf(s.minY),
      max_y: jf(s.maxY),
      average_unit_size: jf(s.averageUnitSize),
      is_grandstaff: !!s.isGrandstaff,
      symbols,
    }
  }
}

export interface PredictedSymbolsLike {
  noteheads: BoundingEllipse[]
  staffFragments: RotatedBoundingBox[]
  clefsKeys: RotatedBoundingBox[]
  stemsRest: RotatedBoundingBox[]
  barLines: RotatedBoundingBox[]
}

export interface DetectDump {
  find_contours?: { label: string; contours: number[][] }[]
  predict_symbols?: Record<string, Json[]>
  staff_fragments_broken?: Json[]
  noteheads_with_stems?: Json[]
  average_note_head_height?: number | string
  bar_lines_or_rests?: number[]
  bar_line_boxes?: number[]
  detect_staff?: Record<string, Json>
  brace_dot?: Json[]
  notes?: Json[]
  staff_notes?: number[][]
  brace_dot_tall?: number[]
  multi_staffs_merged?: Json[]
  multi_staffs?: Json[]
  [k: string]: Json
}

/** Records every traced value as a dump-shaped object at the moment it is traced. */
export class TraceRecorder extends DumpSerializer {
  detect: DetectDump = {}
  /** Images traced as GrayImage (bar_line_img, brace_dot_img): not part of detect.json. */
  images: Record<string, GrayImage> = {}
  /** the Staff[] of the 'sorted' trace (resolved at the 'notes' trace for staff_notes) */
  private sortedList: Staff[] = []
  /** all names seen, in order */
  names: string[] = []

  private ds(): Record<string, Json> {
    if (!this.detect.detect_staff) this.detect.detect_staff = {}
    return this.detect.detect_staff
  }

  /** Bound arrow: pass `recorder.trace` directly as DetectOptions.trace. */
  trace = (name: string, value: unknown): void => {
    this.names.push(name)
    const d = this.detect
    switch (name) {
      case 'find_contours': {
        const v = value as { label: string; contours: ArrayLike<number>[] }
        const list = (d.find_contours ??= [])
        list.push({ label: v.label, contours: v.contours.map((c) => Array.from(c)) })
        break
      }
      case 'predict_symbols': {
        const r = value as PredictedSymbolsLike
        this.noteheads = new IdMap(r.noteheads)
        this.stems = new IdMap(r.stemsRest)
        this.barLines = new IdMap(r.barLines)
        d.predict_symbols = {
          noteheads: r.noteheads.map((b) => this.rbox(b)),
          staff_fragments: r.staffFragments.map((b) => this.rbox(b)),
          clefs_keys: r.clefsKeys.map((b) => this.rbox(b)),
          stems_rest: r.stemsRest.map((b) => this.rbox(b)),
          bar_lines: r.barLines.map((b) => this.rbox(b)),
        }
        break
      }
      case 'bar_line_img':
      case 'brace_dot_img':
        this.images[name] = value as GrayImage
        break
      case 'staff_fragments_broken': {
        const r = value as RotatedBoundingBox[]
        this.frags = new IdMap(r)
        d.staff_fragments_broken = r.map((b) => this.rbox(b))
        break
      }
      case 'noteheads_with_stems': {
        const r = value as NoteheadWithStem[]
        d.noteheads_with_stems = r.map((n) => ({
          notehead: this.noteheads.need(n.notehead, 'notehead'),
          stem: n.stem === null ? null : this.stems.need(n.stem, 'stem'),
          direction: n.stemDirection === null ? null : n.stemDirection,
        }))
        break
      }
      case 'average_note_head_height':
        d.average_note_head_height = jf(value as number)
        break
      case 'bar_lines_or_rests':
        d.bar_lines_or_rests = (value as RotatedBoundingBox[]).map((b) => this.barLines.need(b, 'bar_lines_or_rests'))
        break
      case 'bar_line_boxes':
        d.bar_line_boxes = (value as RotatedBoundingBox[]).map((b) => this.barLines.need(b, 'bar_line_boxes'))
        break
      case 'anchors_clefs':
      case 'anchors_other_clefs':
      case 'anchors_bars': {
        const r = value as StaffAnchor[]
        for (const a of r) this.anchors.add(a)
        this.ds()[name] = r.map((a) => this.anchor(a))
        break
      }
      case 'possible_other_clefs':
        this.ds()[name] = (value as RotatedBoundingBox[]).map((b) => this.rbox(b))
        break
      case 'anchors_filtered':
        this.ds()[name] = (value as StaffAnchor[]).map((a) => this.anchors.need(a, 'filtered anchor'))
        break
      case 'raw_staffs_with_duplicates': {
        const r = value as RawStaff[]
        this.rawStaffs = new IdMap(r)
        this.ds()[name] = r.map((x) => this.rawstaff(x))
        break
      }
      case 'raw_staffs':
        this.ds()[name] = (value as RawStaff[]).map((x) => this.rawStaffs.need(x, 'raw staff'))
        break
      case 'resampled': {
        const r = value as Staff[]
        this.resampled = new IdMap(r)
        this.ds()[name] = r.map((x) => this.staff(x))
        break
      }
      case 'edge_filtered':
        this.ds()[name] = (value as Staff[]).map((x) => this.resampled.need(x, 'edge_filtered'))
        break
      case 'sorted': {
        const r = value as Staff[]
        this.sortedStaffs = new IdMap(r)
        this.sortedList = r
        this.ds()[name] = r.map((x) => this.resampled.need(x, 'sorted'))
        break
      }
      case 'brace_dot': {
        const r = value as RotatedBoundingBox[]
        this.braceDot = new IdMap(r)
        d.brace_dot = r.map((b) => this.rbox(b))
        break
      }
      case 'notes': {
        const r = value as Note[]
        this.notes = new IdMap(r)
        d.notes = r.map((n) => this.note(n))
        d.staff_notes = this.sortedList.map((st) =>
          st.symbols.filter((s): s is Note => s instanceof Note).map((s) => this.notes.need(s, 'staff note')),
        )
        break
      }
      case 'brace_dot_tall':
        d.brace_dot_tall = (value as RotatedBoundingBox[]).map((x) => this.braceDot.need(x, 'brace_dot_tall'))
        break
      case 'multi_staffs_merged':
        d.multi_staffs_merged = (value as MultiStaff[]).map((m) => ({
          staffs: m.staffs.map((s) => this.sortedStaffs.need(s, 'multi staff member')),
          connections: m.connections.map((c) => this.braceDot.need(c, 'multi connection')),
        }))
        break
      case 'multi_staffs':
        d.multi_staffs = (value as MultiStaff[]).map((m) => ({
          staffs: m.staffs.map((s) => this.staff(s)),
          connections: m.connections.map((c) => this.braceDot.need(c, 'final connection')),
        }))
        break
      default:
        // unknown names are ignored (forward compatibility)
        break
    }
  }

  /** detect.json-shaped result (detect_staff omitted when nothing was traced for it). */
  result(): DetectDump {
    return this.detect
  }
}

// ------------------------------------------------------------------ deserializers

type JObj = Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any

function i32(a: unknown): Int32Array {
  return Int32Array.from(a as number[])
}

function rectOf(b: any): RotatedRect {
  const [[cx, cy], [w, h], a] = b.box
  return [[unjf(cx), unjf(cy)], [unjf(w), unjf(h)], unjf(a)]
}

export function desRbox(j: JObj): RotatedBoundingBox {
  return RotatedBoundingBox.fromParts({
    box: rectOf(j),
    polygon: i32(j.polygon),
    contours: i32(j.contours),
    debugId: j.id,
  })
}

export function desEll(j: JObj): BoundingEllipse {
  return BoundingEllipse.fromParts({
    box: rectOf(j),
    polygon: i32(j.polygon),
    contours: i32(j.contours),
    debugId: j.id,
  })
}

export function desBbox(j: JObj): BoundingBox {
  return BoundingBox.fromParts({ box: (j.box as number[]).map(unjf), polygon: i32(j.polygon), debugId: j.id })
}

export function desSegment(j: JObj, frags: readonly RotatedBoundingBox[]): StaffLineSegment {
  return StaffLineSegment.fromParts({
    debugId: j.id,
    staffFragments: (j.frags as number[]).map((i) => frags[i]),
    minX: unjf(j.min_x),
    maxX: unjf(j.max_x),
    minY: unjf(j.min_y),
    maxY: unjf(j.max_y),
  })
}

export function desAnchor(j: JObj, frags: readonly RotatedBoundingBox[]): StaffAnchor {
  return StaffAnchor.fromParts({
    symbol: desRbox(j.symbol),
    staffLines: (j.staff_lines as JObj[]).map((s) => desSegment(s, frags)),
    unitSizes: (j.unit_sizes as unknown[]).map(unjf),
    averageUnitSize: unjf(j.average_unit_size),
    minY: unjf(j.min_y),
    maxY: unjf(j.max_y),
    yRange: { start: j.y_range[0], stop: j.y_range[1] },
    zone: { start: j.zone[0], stop: j.zone[1] },
  })
}

export function desRawStaff(j: JObj, frags: readonly RotatedBoundingBox[]): RawStaff {
  return RawStaff.fromParts({
    box: rectOf(j),
    polygon: i32(j.polygon),
    staffId: j.staff_id,
    lines: (j.lines as JObj[]).map((s) => desSegment(s, frags)),
    anchors: (j.anchors as JObj[]).map((a) => desAnchor(a, frags)),
  })
}

export function desStaffPoint(j: JObj): StaffPoint {
  return StaffPoint.fromParts({
    x: unjf(j.x),
    y: (j.y as unknown[]).map(unjf),
    angle: unjf(j.angle),
    averageUnitSize: unjf(j.average_unit_size),
  })
}

export function desNote(
  j: JObj,
  noteheads: readonly BoundingEllipse[],
  stems: readonly RotatedBoundingBox[],
): Note {
  const box = j.notehead_ref === null ? desEll(j.box) : noteheads[j.notehead_ref]
  return Note.fromParts({
    box,
    position: j.position,
    stem: j.stem_ref === null ? null : stems[j.stem_ref],
    stemDirection: j.stem_direction as StemDirection | null,
    hasDot: j.has_dot,
    center: [unjf(j.center[0]), unjf(j.center[1])],
  })
}

/** Rebuild a Staff; `symbols` come from the dump (Notes only; other types throw). */
export function desStaff(
  j: JObj,
  noteheads: readonly BoundingEllipse[],
  stems: readonly RotatedBoundingBox[],
): Staff {
  const s = new Staff((j.grid as JObj[]).map(desStaffPoint))
  s.isGrandstaff = j.is_grandstaff
  for (const sym of j.symbols as JObj[]) {
    if (sym.type !== undefined) throw new Error(`cannot deserialize symbol type ${sym.type}`)
    s.symbols.push(desNote(sym, noteheads, stems) as SymbolOnStaff)
  }
  return s
}

export function desNoteheadWithStem(
  j: JObj,
  noteheads: readonly BoundingEllipse[],
  stems: readonly RotatedBoundingBox[],
): NoteheadWithStem {
  return NoteheadWithStem.fromParts({
    notehead: noteheads[j.notehead],
    stem: j.stem === null ? null : stems[j.stem],
    stemDirection: j.direction as StemDirection | null,
  })
}

/** Python's objects for every intermediate, rebuilt from detect.json (references resolved). */
export interface PyWorld {
  noteheads: BoundingEllipse[]
  staffFragments: RotatedBoundingBox[]
  clefsKeys: RotatedBoundingBox[]
  stemsRest: RotatedBoundingBox[]
  barLines: RotatedBoundingBox[]
  fragsBroken: RotatedBoundingBox[]
  nws: NoteheadWithStem[]
  averageNoteHeadHeight: number
  barLinesOrRests: RotatedBoundingBox[]
  barLineBoxes: RotatedBoundingBox[]
  anchorsClefs: StaffAnchor[]
  possibleOtherClefs: RotatedBoundingBox[]
  anchorsOtherClefs: StaffAnchor[]
  anchorsBars: StaffAnchor[]
  /** anchors_clefs ++ anchors_other_clefs ++ anchors_bars */
  anchorsConcat: StaffAnchor[]
  anchorsFiltered: StaffAnchor[]
  rawWithDuplicates: RawStaff[]
  rawStaffs: RawStaff[]
  /** resample_staffs output, symbols empty (as at capture time) */
  resampled: Staff[]
  edgeFiltered: Staff[]
  /** detect_staff output order, clean staffs (no symbols) */
  sorted: Staff[]
  braceDot: RotatedBoundingBox[]
  notes: Note[]
  /** a separate copy of `sorted` whose symbols are Python's notes (staff_notes) — input of findBraces... */
  sortedWithNotes: Staff[]
  braceDotTall: RotatedBoundingBox[]
}

export function loadPyWorld(d: DetectDump): PyWorld | null {
  const ps = d.predict_symbols
  const ds = d.detect_staff as JObj | undefined
  if (!ps) return null
  const noteheads = (ps.noteheads as JObj[]).map(desEll)
  const staffFragments = (ps.staff_fragments as JObj[]).map(desRbox)
  const clefsKeys = (ps.clefs_keys as JObj[]).map(desRbox)
  const stemsRest = (ps.stems_rest as JObj[]).map(desRbox)
  const barLines = (ps.bar_lines as JObj[]).map(desRbox)
  const fragsBroken = ((d.staff_fragments_broken ?? []) as JObj[]).map(desRbox)
  const nws = ((d.noteheads_with_stems ?? []) as JObj[]).map((j) => desNoteheadWithStem(j, noteheads, stemsRest))
  const w: PyWorld = {
    noteheads,
    staffFragments,
    clefsKeys,
    stemsRest,
    barLines,
    fragsBroken,
    nws,
    averageNoteHeadHeight: unjf(d.average_note_head_height ?? 0),
    barLinesOrRests: (d.bar_lines_or_rests ?? []).map((i) => barLines[i]),
    barLineBoxes: (d.bar_line_boxes ?? []).map((i) => barLines[i]),
    anchorsClefs: [],
    possibleOtherClefs: [],
    anchorsOtherClefs: [],
    anchorsBars: [],
    anchorsConcat: [],
    anchorsFiltered: [],
    rawWithDuplicates: [],
    rawStaffs: [],
    resampled: [],
    edgeFiltered: [],
    sorted: [],
    braceDot: ((d.brace_dot ?? []) as JObj[]).map(desRbox),
    notes: [],
    sortedWithNotes: [],
    braceDotTall: [],
  }
  if (ds) {
    w.anchorsClefs = ((ds.anchors_clefs ?? []) as JObj[]).map((a) => desAnchor(a, fragsBroken))
    w.possibleOtherClefs = ((ds.possible_other_clefs ?? []) as JObj[]).map(desRbox)
    w.anchorsOtherClefs = ((ds.anchors_other_clefs ?? []) as JObj[]).map((a) => desAnchor(a, fragsBroken))
    w.anchorsBars = ((ds.anchors_bars ?? []) as JObj[]).map((a) => desAnchor(a, fragsBroken))
    w.anchorsConcat = [...w.anchorsClefs, ...w.anchorsOtherClefs, ...w.anchorsBars]
    w.anchorsFiltered = ((ds.anchors_filtered ?? []) as number[]).map((i) => w.anchorsConcat[i])
    w.rawWithDuplicates = ((ds.raw_staffs_with_duplicates ?? []) as JObj[]).map((r) => desRawStaff(r, fragsBroken))
    w.rawStaffs = ((ds.raw_staffs ?? []) as number[]).map((i) => w.rawWithDuplicates[i])
    w.resampled = ((ds.resampled ?? []) as JObj[]).map((s) => desStaff(s, noteheads, stemsRest))
    w.edgeFiltered = ((ds.edge_filtered ?? []) as number[]).map((i) => w.resampled[i])
    w.sorted = ((ds.sorted ?? []) as number[]).map((i) => w.resampled[i])
  }
  w.notes = ((d.notes ?? []) as JObj[]).map((n) => desNote(n, noteheads, stemsRest))
  if (ds && d.staff_notes) {
    w.sortedWithNotes = ((ds.sorted ?? []) as number[]).map((si, k) => {
      const s = desStaff({ ...(ds.resampled as JObj[])[si], symbols: [] }, noteheads, stemsRest)
      for (const ni of d.staff_notes![k]) s.symbols.push(w.notes[ni])
      return s
    })
  }
  w.braceDotTall = ((d.brace_dot_tall ?? []) as number[]).map((i) => w.braceDot[i])
  return w
}

// ------------------------------------------------------------------ input predictions from a dump

export interface DumpMeta {
  image: string
  arrays: Record<string, { file: string; shape: number[]; dtype: string }>
  error: { stage: string; type: string; message: string } | null
  timingsMs?: Record<string, number>
  counts?: Record<string, number>
}

/** Build InputPredictions from meta.json + a byte reader for the in_*.u8 files. */
export function inputPredictionsFrom(meta: DumpMeta, read: (name: string) => Uint8Array): InputPredictions {
  const shapeOf = (n: string) => meta.arrays[n].shape
  const [height, width] = shapeOf('in_preprocessed')
  const gray = (n: string): GrayImage => ({ data: read(n), width, height })
  return {
    width,
    height,
    original: { data: read('in_original'), width, height },
    preprocessed: gray('in_preprocessed'),
    notehead: gray('in_notehead'),
    symbols: gray('in_symbols'),
    staff: gray('in_staff'),
    clefs_keys: gray('in_clefs_keys'),
    stems_rest: gray('in_stems_rest'),
  }
}

// ------------------------------------------------------------------ comparison

export interface Cmp {
  status: 'identical' | 'differs' | 'missing' | 'n/a'
  /** top-level items compared (list elements / pixels / 1 for scalars) */
  total: number
  differing: number
  maxAbs: number
  /** first differing path, e.g. "[3].box[0][1]" */
  firstPath: string | null
  countMismatch: { ts: number; py: number } | null
  /** numbers that differ only in the sign of zero (reported, not counted as differing) */
  zeroSign: number
  text: string
}

interface WalkState {
  maxAbs: number
  firstPath: string | null
  zeroSign: number
}

const isSeq = (x: unknown): x is ArrayLike<unknown> => Array.isArray(x) || ArrayBuffer.isView(x)

/** true if different. Floats exact (Object.is), +0/-0 counted separately. */
function walk(a: unknown, b: unknown, path: string, st: WalkState): boolean {
  if (typeof a === 'number' && typeof b === 'number') {
    if (Object.is(a, b)) return false
    if (a === b) {
      st.zeroSign++ // 0 vs -0
      return false
    }
    const d = Math.abs(a - b)
    if (Number.isNaN(d)) {
      if (st.firstPath === null) st.firstPath = path
      st.maxAbs = Infinity
    } else {
      if (d > st.maxAbs) st.maxAbs = d
      if (st.firstPath === null) st.firstPath = `${path} (ts=${a} py=${b})`
    }
    return true
  }
  if (isSeq(a) && isSeq(b)) {
    let diff = false
    if (a.length !== b.length) {
      if (st.firstPath === null) st.firstPath = `${path}.length (ts=${a.length} py=${b.length})`
      diff = true
    }
    const n = Math.min(a.length, b.length)
    for (let i = 0; i < n; i++) if (walk(a[i], b[i], `${path}[${i}]`, st)) diff = true
    return diff
  }
  if (a !== null && b !== null && typeof a === 'object' && typeof b === 'object' && !isSeq(a) && !isSeq(b)) {
    const ka = Object.keys(a as object)
    const kb = Object.keys(b as object)
    let diff = false
    const all = new Set([...ka, ...kb])
    for (const k of all) {
      const ia = Object.prototype.hasOwnProperty.call(a, k)
      const ib = Object.prototype.hasOwnProperty.call(b, k)
      if (!ia || !ib) {
        if (st.firstPath === null) st.firstPath = `${path}.${k} (${ia ? 'only in ts' : 'only in py'})`
        diff = true
        continue
      }
      if (walk((a as JObj)[k], (b as JObj)[k], `${path}.${k}`, st)) diff = true
    }
    return diff
  }
  if (a === b) return false
  if (st.firstPath === null) st.firstPath = `${path} (ts=${JSON.stringify(a)} py=${JSON.stringify(b)})`
  return true
}

function finishCmp(c: Omit<Cmp, 'text' | 'status'>): Cmp {
  const zs = c.zeroSign ? ` (+${c.zeroSign} zero-sign diffs)` : ''
  if (c.differing === 0 && c.countMismatch === null) return { ...c, status: 'identical', text: 'identical' + zs }
  const parts: string[] = []
  if (c.countMismatch) parts.push(`COUNT ts=${c.countMismatch.ts} py=${c.countMismatch.py}`)
  parts.push(`${c.differing} differing items / ${c.total}, max |d| = ${c.maxAbs}`)
  if (c.firstPath) parts.push(`first: ${c.firstPath}`)
  return { ...c, status: 'differs', text: parts.join('; ') + zs }
}

/** Structural deep compare; "items" are the top-level list elements (or 1 for scalars/objects). */
export function deepCompare(ts: unknown, py: unknown): Cmp {
  if (ts === undefined && py === undefined) {
    return { status: 'n/a', total: 0, differing: 0, maxAbs: 0, firstPath: null, countMismatch: null, zeroSign: 0, text: 'absent in both' }
  }
  if (ts === undefined || py === undefined) {
    return {
      status: 'missing',
      total: 0,
      differing: 1,
      maxAbs: 0,
      firstPath: null,
      countMismatch: null,
      zeroSign: 0,
      text: ts === undefined ? 'missing in TS' : 'missing in Python',
    }
  }
  const st: WalkState = { maxAbs: 0, firstPath: null, zeroSign: 0 }
  if (isSeq(ts) && isSeq(py)) {
    const n = Math.min(ts.length, py.length)
    let differing = 0
    for (let i = 0; i < n; i++) if (walk(ts[i], py[i], `[${i}]`, st)) differing++
    const countMismatch = ts.length !== py.length ? { ts: ts.length, py: py.length } : null
    differing += Math.abs(ts.length - py.length)
    return finishCmp({
      total: Math.max(ts.length, py.length),
      differing,
      maxAbs: st.maxAbs,
      firstPath: st.firstPath,
      countMismatch,
      zeroSign: st.zeroSign,
    })
  }
  const d = walk(ts, py, '', st)
  return finishCmp({
    total: 1,
    differing: d ? 1 : 0,
    maxAbs: st.maxAbs,
    firstPath: st.firstPath,
    countMismatch: null,
    zeroSign: st.zeroSign,
  })
}

/** Pixel compare of two uint8 images (items = pixels). */
export function compareImages(ts: Uint8Array | undefined, py: Uint8Array | undefined): Cmp {
  if (!ts || !py) return deepCompare(ts, py)
  if (ts.length !== py.length) {
    return finishCmp({
      total: Math.max(ts.length, py.length),
      differing: Math.abs(ts.length - py.length),
      maxAbs: 0,
      firstPath: null,
      countMismatch: { ts: ts.length, py: py.length },
      zeroSign: 0,
    })
  }
  let differing = 0
  let maxAbs = 0
  let first: string | null = null
  for (let i = 0; i < ts.length; i++) {
    const d = Math.abs(ts[i] - py[i])
    if (d) {
      differing++
      if (d > maxAbs) maxAbs = d
      if (first === null) first = `pixel ${i} (ts=${ts[i]} py=${py[i]})`
    }
  }
  return finishCmp({ total: ts.length, differing, maxAbs, firstPath: first, countMismatch: null, zeroSign: 0 })
}

/** Row names in report order. Image rows are compared by the caller via compareImages. */
export const ROW_ORDER = [
  'find_contours',
  'predict_symbols.noteheads',
  'predict_symbols.staff_fragments',
  'predict_symbols.clefs_keys',
  'predict_symbols.stems_rest',
  'predict_symbols.bar_lines',
  'bar_line_img',
  'staff_fragments_broken',
  'noteheads_with_stems',
  'average_note_head_height',
  'bar_lines_or_rests',
  'bar_line_boxes',
  'detect_staff.anchors_clefs',
  'detect_staff.possible_other_clefs',
  'detect_staff.anchors_other_clefs',
  'detect_staff.anchors_bars',
  'detect_staff.anchors_filtered',
  'detect_staff.raw_staffs_with_duplicates',
  'detect_staff.raw_staffs',
  'detect_staff.resampled',
  'detect_staff.edge_filtered',
  'detect_staff.sorted',
  'brace_dot_img',
  'brace_dot',
  'notes',
  'staff_notes',
  'brace_dot_tall',
  'multi_staffs_merged',
  'multi_staffs',
] as const

/** Flatten a detect.json-shaped object to {rowName: value}. */
export function flattenDetect(d: DetectDump): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(d)) {
    if ((k === 'predict_symbols' || k === 'detect_staff') && v && typeof v === 'object') {
      for (const [k2, v2] of Object.entries(v as object)) out[`${k}.${k2}`] = v2
    } else out[k] = v
  }
  return out
}

/** Compare two detect.json-shaped objects row by row (rows absent in both are skipped). */
export function compareDetect(ts: DetectDump, py: DetectDump): { name: string; cmp: Cmp }[] {
  const a = flattenDetect(ts)
  const b = flattenDetect(py)
  const names = new Set<string>([...ROW_ORDER, ...Object.keys(a), ...Object.keys(b)])
  const rows: { name: string; cmp: Cmp }[] = []
  for (const name of names) {
    if (name === 'bar_line_img' || name === 'brace_dot_img') continue
    if (a[name] === undefined && b[name] === undefined) continue
    rows.push({ name, cmp: deepCompare(a[name], b[name]) })
  }
  const rank = (n: string) => {
    const i = (ROW_ORDER as readonly string[]).indexOf(n)
    return i < 0 ? 1e6 : i
  }
  rows.sort((x, y) => rank(x.name) - rank(y.name))
  return rows
}

/** Python exception vs TS exception: same stage is not observable; compare message / type name. */
export function compareError(
  py: { stage: string; type: string; message: string },
  thrown: unknown,
): { same: boolean; text: string } {
  const e = thrown as { name?: string; message?: string; constructor?: { name?: string } } | undefined
  const msg = e?.message ?? String(thrown)
  const tsType = e?.constructor?.name ?? e?.name ?? 'Error'
  if (py.type === 'Exception') {
    // homr's `raise Exception("...")` -> HomrDetectError with an identical message
    const same = msg === py.message && (tsType === 'HomrDetectError' || e?.name === 'HomrDetectError')
    return {
      same,
      text: same
        ? `same failure (${tsType}: ${msg})`
        : `DIFFERENT failure: ts ${tsType}: ${msg} / py ${py.type}: ${py.message} (stage ${py.stage})`,
    }
  }
  const same = msg.startsWith(py.type) || msg.includes(py.type) || tsType === py.type
  return {
    same,
    text: same
      ? `same failure (${tsType}: ${msg} ~ py ${py.type})`
      : `DIFFERENT failure: ts ${tsType}: ${msg} / py ${py.type}: ${py.message} (stage ${py.stage})`,
  }
}
