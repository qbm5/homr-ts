/**
 * Stage (b) of the homr pipeline: segmentation predictions -> detected staffs with notes.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/main.py. Stage boundary: from the start of predict_symbols(debug, predictions) to the
 * end of detect_staffs_in_image(...) (i.e. including `return multi_staffs, predictions.preprocessed`),
 * EXCLUDING load_and_preprocess_predictions (stage (a)), detect_title (title OCR) and all Debug output.
 *
 * Parity-relevant behaviours reproduced:
 *  - One CvRng (cv::theRNG(), default seed unless given) serves the whole stage; only fitEllipse inside
 *    create_bounding_ellipses consumes it, and in Python's call order.
 *  - predict_symbols call parameters: noteheads min (4,4) with merging; staff fragments skip_merging
 *    min (5,1) max (10000,100); clefs_keys min (20,40) max (1000,1000); stems_rest defaults; bar lines
 *    from the dilated stems_rest image, skip_merging, min (1,5).
 *  - average_note_head_height = float(np.median(notehead heights)); the bar line candidate filter checks
 *    noteheads first, then the non-null stems; "No noteheads found" / "No staffs found" are raised as
 *    HomrDetectError with identical messages.
 */
import type { GrayImage, InputPredictions } from '../pre/types'
import { detectBarLines, prepareBarLineImage } from './barLines'
import {
  type BoundingEllipse,
  createBoundingEllipses,
  createRotatedBoundingBoxes,
  type RotatedBoundingBox,
} from './boxes'
import { findBracesBracketsAndGrandStaffLines, prepareBraceDotImage, type Trace } from './braceDot'
import { CvRng } from './cv/ellipse'
import { findContoursTree } from './cv/contours'
import type { MultiStaff, Note, Staff } from './model'
import { addNotesToStaffs, combineNoteheadsWithStems } from './noteDetection'
import { npMedian } from './np'
import { breakWideFragments, detectStaff } from './staffDetection'

export type { Trace }

/** Python `raise Exception("No noteheads found")` / `Exception("No staffs found")`. */
export class HomrDetectError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'HomrDetectError'
  }
}

export interface PredictedSymbols {
  noteheads: BoundingEllipse[]
  staffFragments: RotatedBoundingBox[]
  clefsKeys: RotatedBoundingBox[]
  stemsRest: RotatedBoundingBox[]
  barLines: RotatedBoundingBox[]
}

export interface DetectOptions {
  rng?: CvRng
  trace?: Trace
}

export interface DetectResult {
  multiStaffs: MultiStaff[]
  /** predictions.preprocessed, what stage (c) gets */
  image: GrayImage
  /** detect_staff output, for later title detection */
  staffs: Staff[]
  notes: Note[]
}

function traceContours(trace: Trace | undefined, label: string, img: GrayImage): void {
  if (!trace) return
  trace('find_contours', { label, contours: findContoursTree(img) })
}

export function predictSymbols(pred: InputPredictions, rng: CvRng, trace?: Trace): PredictedSymbols {
  traceContours(trace, 'notehead', pred.notehead)
  const noteheads = createBoundingEllipses(pred.notehead, { minSize: [4, 4] }, rng)
  traceContours(trace, 'staff', pred.staff)
  const staffFragments = createRotatedBoundingBoxes(pred.staff, {
    skipMerging: true,
    minSize: [5, 1],
    maxSize: [10000, 100],
  })
  traceContours(trace, 'clefs_keys', pred.clefs_keys)
  const clefsKeys = createRotatedBoundingBoxes(pred.clefs_keys, { minSize: [20, 40], maxSize: [1000, 1000] })
  traceContours(trace, 'stems_rest', pred.stems_rest)
  const stemsRest = createRotatedBoundingBoxes(pred.stems_rest)
  const barLineImg = prepareBarLineImage(pred.stems_rest)
  traceContours(trace, 'bar_line_img', barLineImg)
  const barLines = createRotatedBoundingBoxes(barLineImg, { skipMerging: true, minSize: [1, 5] })
  const result: PredictedSymbols = { noteheads, staffFragments, clefsKeys, stemsRest, barLines }
  trace?.('predict_symbols', result)
  trace?.('bar_line_img', barLineImg)
  return result
}

export function detectStaffs(pred: InputPredictions, opts: DetectOptions = {}): DetectResult {
  const rng = opts.rng ?? new CvRng()
  const trace = opts.trace
  const symbols = predictSymbols(pred, rng, trace)

  symbols.staffFragments = breakWideFragments(symbols.staffFragments)
  trace?.('staff_fragments_broken', symbols.staffFragments)

  const noteheadsWithStems = combineNoteheadsWithStems(symbols.noteheads, symbols.stemsRest)
  trace?.('noteheads_with_stems', noteheadsWithStems)
  if (noteheadsWithStems.length === 0) throw new HomrDetectError('No noteheads found')

  const averageNoteHeadHeight = npMedian(noteheadsWithStems.map((n) => n.notehead.size[1]))
  trace?.('average_note_head_height', averageNoteHeadHeight)

  const allNoteheads = noteheadsWithStems.map((n) => n.notehead)
  const allStems: RotatedBoundingBox[] = []
  for (const n of noteheadsWithStems) if (n.stem !== null) allStems.push(n.stem)
  const barLinesOrRests = symbols.barLines.filter(
    (line) => !line.isOverlappingWithAny(allNoteheads) && !line.isOverlappingWithAny(allStems),
  )
  trace?.('bar_lines_or_rests', barLinesOrRests)
  const barLineBoxes = detectBarLines(barLinesOrRests, averageNoteHeadHeight)
  trace?.('bar_line_boxes', barLineBoxes)

  const staffs = detectStaff(pred.staff, symbols.staffFragments, symbols.clefsKeys, barLineBoxes, trace)
  if (staffs.length === 0) throw new HomrDetectError('No staffs found')

  const braceDotImg = prepareBraceDotImage(pred.symbols, pred.staff)
  trace?.('brace_dot_img', braceDotImg)
  traceContours(trace, 'brace_dot_img', braceDotImg)
  const braceDot = createRotatedBoundingBoxes(braceDotImg, { skipMerging: true, maxSize: [100, -1] })
  trace?.('brace_dot', braceDot)

  const notes = addNotesToStaffs(staffs, noteheadsWithStems, pred.symbols, pred.notehead)
  trace?.('notes', notes)

  const multiStaffs = findBracesBracketsAndGrandStaffLines(staffs, braceDot, trace)
  trace?.('multi_staffs', multiStaffs)

  return { multiStaffs, image: pred.preprocessed, staffs, notes }
}
