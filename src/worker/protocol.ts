/**
 * Message protocol between the main-thread client (`../../homrBrowserClient.ts`)
 * and the homr Web Worker (`homrWorker.ts`).
 *
 * Lifecycle: the client sends ONE `init` (fetch/cache the three models, create
 * the sessions), then any number of `scan` requests (one page each, run one at
 * a time, sessions reused), and finally terminates the worker to free memory.
 */
import type { HomrScanErrorCode, ScanDiagnostics, ScanPhase } from '../pipeline'

export type HomrModelName = 'segnet' | 'encoder' | 'decoder'

/** Decoder file in use: 'loop' = decoder_loop.onnx (derived, ONNX Loop), 'step' = homr's decoder.onnx. */
export type HomrDecoderModel = 'loop' | 'step'

/** Execution provider a session actually runs on. */
export type HomrProvider = 'webgpu' | 'wasm'

export interface HomrInitRequest {
  type: 'init'
  /** Absolute URL of the directory holding segnet.onnx / encoder.onnx / decoder.onnx (trailing slash). */
  modelBaseUrl: string
  /** Absolute URL of onnxruntime-web's wasm files (trailing slash), e.g. `<origin>/ort/`. */
  wasmPaths: string
  /** WASM thread count for this worker's ort instance (the decoder's; 4 per the P1 spike). */
  numThreads: number
  /** Skip WebGPU entirely (debug / e2e "WASM-only" runs). */
  forceWasm: boolean
}

export interface HomrScanRequest {
  type: 'scan'
  id: number
  /** The ORIGINAL image file bytes (PNG/JPEG); decoded in the worker. */
  blob: Blob
  /** Written into <work-title> (homr's title OCR is not ported). */
  title: string
  /**
   * Since 0.2.0. Keep the model's slur/tie marks as `<slur>`/`<tied>`
   * notations (default false = homr's output, which strips them). The marks
   * are raw: starts and stops may be unpaired, and most ties come out as slurs.
   * Older workers ignore the field.
   */
  keepSlursAndTies?: boolean
}

export interface HomrCancelRequest {
  type: 'cancel'
  id: number
}

export type HomrWorkerRequest = HomrInitRequest | HomrScanRequest | HomrCancelRequest

export type HomrInitErrorCode =
  /** A model file is not served (404, or an HTML fallback page instead of ONNX bytes). */
  | 'models-missing'
  /** Download, cache or session creation failed for another reason. */
  | 'load-failed'

/** Interval (ms) of the worker's `alive` heartbeat. */
export const HOMR_HEARTBEAT_MS = 1000

export type HomrWorkerReply =
  /**
   * Heartbeat, posted every HOMR_HEARTBEAT_MS from module evaluation on. The
   * client treats ANY worker message as a sign of life; this one only exists
   * so that an idle-but-working stretch (e.g. a long async fetch) is not
   * mistaken for a dead worker. It cannot be sent while the worker thread is
   * inside a synchronous WASM `session.run` or synchronous JS, so the client's
   * stall timeout must exceed the longest such block.
   */
  | { type: 'alive' }
  /** Model download progress, per model. `fromCache` = served from the Cache API (no network). */
  | { type: 'download'; model: HomrModelName; loaded: number; total: number; fromCache: boolean }
  /** Session creation started for a model (after all three are fetched). */
  | { type: 'session'; model: HomrModelName }
  | {
      type: 'ready'
      /** Human label, e.g. "homr (browser, WebGPU+WASM)" or "homr (browser, WASM)". */
      backend: string
      providers: Record<HomrModelName, HomrProvider>
      /** Wall ms: fetch = all three model fetches (cache or network), sessions = all three creates. */
      ms: { fetch: number; sessions: number }
      numThreads: number
      /** Which decoder file was loaded (absent from older workers). */
      decoderModel?: HomrDecoderModel
    }
  | { type: 'init-error'; code: HomrInitErrorCode; message: string }
  | {
      type: 'progress'
      id: number
      phase: ScanPhase
      /** Whole-page fraction 0..1 (monotonic, from scanPage). */
      fraction: number
      staff?: number
      staffs?: number
      step?: number
    }
  | {
      type: 'result'
      id: number
      /** RAW homr MusicXML (LF line endings); the caller normalizes it. */
      musicxml: string
      diagnostics: ScanDiagnostics
      /** Wall ms for createImageBitmap + getImageData. */
      decodeMs: number
      width: number
      height: number
    }
  | {
      type: 'scan-error'
      id: number
      /** homr's user-facing codes, 'aborted' for a cancelled scan, 'failed' for anything else. */
      code: HomrScanErrorCode | 'aborted' | 'failed'
      message: string
    }
