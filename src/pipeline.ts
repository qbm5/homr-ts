/**
 * The homr TS port end to end: decoded page image -> MusicXML text.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/main.py (process_image -> detect_staffs_in_image ->
 * parse_staffs -> generate_xml -> write), with title OCR replaced by the
 * caller's `title` (homr's detect_title is not ported; "" = the sidecar run
 * with the title stubbed out).
 *
 * Stages: (a) pre/preprocess.ts, (b) detect/detect.ts, adapter.ts,
 * (c) staff/index.ts + transformer/, (d) score/index.ts.
 *
 * Pure and runtime-agnostic (Node and Web Worker): the caller injects the
 * onnxruntime namespace and three sessions; this module imports only types
 * from onnxruntime-common. A fresh OpenCV RNG is used per page (stage b).
 */
import type * as OrtNs from 'onnxruntime-common'
import { multiStaffsToData } from './adapter'
import { detectStaffs, HomrDetectError } from './detect/detect'
import { loadAndPreprocessPredictions, SEGNET_STEP, SEGNET_WINDOW } from './pre/preprocess'
import { windowOrigins } from './pre/segnet'
import type { BgrImage, DecodedImage, InputPredictions } from './pre/types'
import { scoreToMusicXml } from './score/index'
import { parseStaffsToPage, type StaffPredictor } from './staff/index'
import type { StaffDiagnostics } from './staff/types'
import { createStaff2Score, DECODER } from './transformer/index'

type Ort = typeof OrtNs

export interface HomrSessions {
  segnet: OrtNs.InferenceSession
  encoder: OrtNs.InferenceSession
  decoder: OrtNs.InferenceSession
}

/**
 * Phases in pipeline order. `preprocess` = RGB->BGR, autocrop, resize, CLAHE;
 * `segnet` = the sliding-window segmentation model; `postprocess` = patch
 * merge, class masks, noise filter, line strengthening; `detect` = stage (b);
 * `staff-*` = stage (c) per staff; `musicxml` = stage (d).
 */
export type ScanPhase =
  | 'preprocess'
  | 'segnet'
  | 'postprocess'
  | 'detect'
  | 'staff-prepare'
  | 'staff-encode'
  | 'staff-decode'
  | 'musicxml'
  | 'done'

export interface ScanProgress {
  phase: ScanPhase
  /** Whole-scan fraction, 0..1, never decreasing. */
  fraction: number
  /** 0-based staff being processed (staff-* phases). */
  staff?: number
  staffs?: number
  /** Decoder step within the current staff (staff-decode). */
  step?: number
}

export interface ScanOptions {
  ort: Ort
  sessions: HomrSessions
  /** homr's title OCR result; "" (default) = the sidecar with title OCR stubbed. */
  title?: string
  /** homr on Windows writes CRLF; default "\n". */
  eol?: '\n' | '\r\n'
  onProgress?: (p: ScanProgress) => void
  /** Checked between phases, staffs and decoder steps' callbacks. */
  signal?: AbortSignal
  /** Segnet windows per session.run (default 8, homr's). Does not change the output. */
  segnetBatchSize?: number
  /**
   * Keep the model's slur/tie marks as `<slur>`/`<tied>` notations. Default
   * false = homr's output (it strips them). Raw model output: see
   * XmlGeneratorArguments.keepSlursAndTies.
   */
  keepSlursAndTies?: boolean
}

export interface ScanDiagnostics {
  /** Wall ms per phase (staff-* summed over staffs) and total. */
  ms: Record<Exclude<ScanPhase, 'done'>, number> & { total: number }
  /** Segmentation-size page (what stages b/c work on). */
  pageWidth: number
  pageHeight: number
  segnetWindows: number
  /** Systems (MultiStaffs) found by stage (b). */
  systems: number
  /** Transformer calls (staffs x voices). */
  staffCount: number
  /** Decoder session runs over all staffs (incl. EOS steps). */
  decoderSteps: number
  staffs: StaffDiagnostics[]
}

export interface ScanResult {
  musicxml: string
  diagnostics: ScanDiagnostics
}

export type HomrScanErrorCode = 'no-noteheads' | 'no-staffs'

/** homr's user-facing failures ("No noteheads found" / "No staffs found"). */
export class HomrScanError extends Error {
  readonly code: HomrScanErrorCode
  constructor(code: HomrScanErrorCode, message: string, options?: { cause?: unknown }) {
    super(message)
    this.name = 'HomrScanError'
    this.code = code
    if (options && 'cause' in options) (this as { cause?: unknown }).cause = options.cause
  }
}

/** Map a stage error to HomrScanError when it is one of homr's user-facing failures. */
export function mapHomrError(e: unknown): unknown {
  if (e instanceof HomrDetectError) {
    if (e.message === 'No noteheads found') return new HomrScanError('no-noteheads', e.message, { cause: e })
    if (e.message === 'No staffs found') return new HomrScanError('no-staffs', e.message, { cause: e })
  }
  return e
}

/**
 * Progress budget (fractions of the whole scan). Rough shares of wall time on
 * CPU; only monotonicity is guaranteed. Stage (c) is split equally per staff;
 * inside a staff: prepare, encoder, then decoder steps out of homr's maximum
 * (608), jumping to the staff's end at EOS.
 */
const BUDGET = {
  segnetStart: 0.02,
  segnetEnd: 0.3,
  detectStart: 0.32,
  staffsStart: 0.36,
  staffsEnd: 0.99,
  staffPrepare: 0.05,
  staffEncode: 0.15,
} as const

const now = (): number => (typeof performance !== 'undefined' ? performance.now() : Date.now())

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    const r = signal.reason
    throw r instanceof Error ? r : new DOMException('The scan was aborted', 'AbortError')
  }
}

/** Stage (a)'s own sub-stage names -> pipeline phases. */
function preStageToPhase(stage: string): ScanPhase {
  if (stage === 'segnet') return 'segnet'
  if (stage === 'decode' || stage === 'autocrop' || stage === 'resize' || stage === 'clahe') return 'preprocess'
  return 'postprocess'
}

/**
 * homr process_image for one decoded page: RGB(A) pixels (alpha dropped, like
 * cv2.imread) or already-BGR pixels -> MusicXML text identical to homr's file.
 */
export async function scanPage(input: DecodedImage | { bgr: BgrImage }, opts: ScanOptions): Promise<ScanResult> {
  const { ort, sessions, signal } = opts
  const ms: ScanDiagnostics['ms'] = {
    preprocess: 0,
    segnet: 0,
    postprocess: 0,
    detect: 0,
    'staff-prepare': 0,
    'staff-encode': 0,
    'staff-decode': 0,
    musicxml: 0,
    total: 0,
  }
  const tStart = now()
  let last = 0
  const report = (p: Omit<ScanProgress, 'fraction'>, fraction: number) => {
    if (fraction > last) last = Math.min(1, fraction)
    opts.onProgress?.({ ...p, fraction: last })
  }

  try {
    throwIfAborted(signal)

    // ---- (a) image -> segmentation predictions
    let phase: ScanPhase = 'preprocess'
    let tPhase = now()
    report({ phase }, 0)
    let preds: InputPredictions | null = await loadAndPreprocessPredictions(input, {
      ort,
      session: sessions.segnet,
      batchSize: opts.segnetBatchSize,
      onProgress: (stage, f) => {
        const p = stage === 'done' ? 'postprocess' : preStageToPhase(stage)
        if (p !== phase) {
          const t = now()
          ms[phase as 'preprocess'] += t - tPhase
          tPhase = t
          phase = p
        }
        // stage (a) reports 0.05..0.95 across the segnet windows
        let frac: number
        if (p === 'preprocess') frac = BUDGET.segnetStart * Math.min(1, f / 0.05)
        else if (p === 'segnet') frac = BUDGET.segnetStart + (BUDGET.segnetEnd - BUDGET.segnetStart) * Math.min(1, Math.max(0, (f - 0.05) / 0.9))
        else frac = BUDGET.segnetEnd + (BUDGET.detectStart - BUDGET.segnetEnd) * Math.min(1, Math.max(0, (f - 0.95) / 0.05))
        report({ phase: p }, frac)
      },
    })
    ms[phase as 'preprocess'] += now() - tPhase
    const pageWidth = preds.width
    const pageHeight = preds.height
    const segnetWindows = windowOrigins(pageHeight, pageWidth, SEGNET_WINDOW, SEGNET_STEP).length
    throwIfAborted(signal)

    // ---- (b) predictions -> detected staffs
    report({ phase: 'detect' }, BUDGET.detectStart)
    let t = now()
    const detected = detectStaffs(preds)
    preds = null // only `detected.image` (= predictions.preprocessed) is needed from here on
    ms.detect = now() - t
    const multiStaffs = multiStaffsToData(detected.multiStaffs)
    const image = detected.image
    throwIfAborted(signal)

    // ---- (c) staffs -> token streams
    const s2s = createStaff2Score(ort, { encoder: sessions.encoder, decoder: sessions.decoder })
    let staffTotal = 1
    let staffDone = 0
    const span = BUDGET.staffsEnd - BUDGET.staffsStart
    const staffFrac = (within: number) => BUDGET.staffsStart + (span * (staffDone + within)) / staffTotal
    const predictor: StaffPredictor = async (img) => {
      throwIfAborted(signal)
      report({ phase: 'staff-encode', staff: staffDone, staffs: staffTotal }, staffFrac(BUDGET.staffPrepare))
      const r = await s2s.predict(img, ({ step, maxSteps }) => {
        const w = BUDGET.staffEncode + (1 - BUDGET.staffEncode) * (step / (maxSteps || DECODER.maxSeqLen))
        report({ phase: 'staff-decode', staff: staffDone, staffs: staffTotal, step }, staffFrac(Math.min(1, w)))
      })
      throwIfAborted(signal)
      report({ phase: 'staff-decode', staff: staffDone, staffs: staffTotal, step: r.steps }, staffFrac(1))
      return r
    }
    const staged = await parseStaffsToPage({ multiStaffs, image }, predictor, {
      onProgress: ({ phase: p, index, total }) => {
        staffTotal = Math.max(1, total)
        staffDone = index
        if (p === 'prepare') report({ phase: 'staff-prepare', staff: index, staffs: total }, staffFrac(0))
      },
    })
    let decoderSteps = 0
    for (const s of staged.staffs) {
      ms['staff-prepare'] += s.prepareMs
      ms['staff-encode'] += s.encoderMs
      ms['staff-decode'] += s.decoderMs
      decoderSteps += s.steps
    }
    throwIfAborted(signal)

    // ---- (d) tokens -> MusicXML
    report({ phase: 'musicxml' }, BUDGET.staffsEnd)
    t = now()
    const musicxml = scoreToMusicXml(staged.page, {
      title: opts.title ?? '',
      eol: opts.eol ?? '\n',
      keepSlursAndTies: opts.keepSlursAndTies === true,
    })
    ms.musicxml = now() - t
    ms.total = now() - tStart
    report({ phase: 'done' }, 1)

    return {
      musicxml,
      diagnostics: {
        ms,
        pageWidth,
        pageHeight,
        segnetWindows,
        systems: multiStaffs.length,
        staffCount: staged.staffs.length,
        decoderSteps,
        staffs: staged.staffs,
      },
    }
  } catch (e) {
    throw mapHomrError(e)
  }
}
