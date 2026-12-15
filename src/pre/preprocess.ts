/**
 * homr stage (a): decoded image -> segmentation predictions (InputPredictions).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/main.py (load_and_preprocess_predictions, get_predictions),
 * composed from the ports in this directory:
 *   autocrop.py -> autocrop.ts, resize.py -> resize.ts, color_adjust.py -> clahe.ts,
 *   segmentation/inference_segnet.py -> segnet.ts, noise_filtering.py -> noiseFilter.ts,
 *   staff_detection.make_lines_stronger -> lines.ts
 *
 * Pure and framework-free: runs in Node and in a Web Worker. The caller injects
 * the onnxruntime namespace (onnxruntime-node / onnxruntime-web) and a segnet
 * session; this module imports only types from onnxruntime-common.
 *
 * Input equivalence with homr's `cv2.imread(path)`: pass the decoded pixels in
 * RGB(A) order; alpha is dropped (not composited) and the pixels are reordered
 * to BGR, which is exactly what IMREAD_COLOR yields for 8-bit PNGs (RGB, RGBA,
 * palette, grayscale). Decoders must agree on the pixels themselves: JPEG IDCTs
 * differ between libjpeg-turbo (cv2) and other decoders, 16-bit PNGs are
 * reduced differently, and browsers may colour-manage — see pre-check.ts.
 *
 * homr calls cv2.resize(original/preprocessed, (W, H)) in extract() and
 * get_predictions() with the size of the class maps, which always equals the
 * input size; cv2.resize at an identical size is an exact copy, so it is a copy
 * here too.
 */
import type * as OrtNs from 'onnxruntime-common'
import { autocrop } from './autocrop'
import { applyClahe } from './clahe'
import { filterPredictions } from './noiseFilter'
import { makeLinesStronger } from './lines'
import { resizeImage } from './resize'
import { classMasks, mergePatches, runSegnet } from './segnet'
import {
  decodedToBgr,
  type BgrImage,
  type DecodedImage,
  type GrayImage,
  type InputPredictions,
  type ProgressFn,
} from './types'

type Ort = typeof OrtNs

export const SEGNET_WINDOW = 320
/** homr's get_predictions passes step_size=320 (no overlap except at the edges). */
export const SEGNET_STEP = 320
export const SEGNET_BATCH = 8

/** Raw intermediate as (bytes, numpy-style shape), for parity checks. */
export interface Intermediate {
  data: Uint8Array
  shape: number[]
}
export type IntermediateFn = (name: string, value: Intermediate) => void

export interface PreprocessOptions {
  ort: Ort
  /** Session for homr's segnet ONNX (segnet_308). */
  session: OrtNs.InferenceSession
  onProgress?: ProgressFn
  /** Receives every intermediate (names match sidecar/tools/dump_homr_pre.py). */
  onIntermediate?: IntermediateFn
  batchSize?: number
}

const bgrShape = (img: BgrImage) => [img.height, img.width, 3]
const grayShape = (img: GrayImage) => [img.height, img.width]

const PRED_KEYS = [
  'original',
  'preprocessed',
  'notehead',
  'symbols',
  'staff',
  'clefs_keys',
  'stems_rest',
] as const

function emitPredictions(prefix: string, p: InputPredictions, emit?: IntermediateFn): void {
  if (!emit) return
  for (const k of PRED_KEYS) {
    const img = p[k]
    emit(`${prefix}_${k}`, { data: img.data, shape: k === 'original' ? bgrShape(img) : grayShape(img) })
  }
}

/**
 * homr.main.load_and_preprocess_predictions, from decoded pixels.
 * Accepts either decoder output (RGB/RGBA) or an already-BGR image (e.g. a
 * cv2.imread dump).
 */
export async function loadAndPreprocessPredictions(
  input: DecodedImage | { bgr: BgrImage },
  opts: PreprocessOptions,
): Promise<InputPredictions> {
  const progress = opts.onProgress ?? (() => {})
  const emit = opts.onIntermediate

  progress('decode', 0)
  const decoded = 'bgr' in input ? input.bgr : decodedToBgr(input)
  emit?.('decoded', { data: decoded.data, shape: bgrShape(decoded) })

  progress('autocrop', 0.01)
  const cropped = autocrop(decoded)
  emit?.('autocrop', { data: cropped.data, shape: bgrShape(cropped) })

  progress('resize', 0.02)
  const image = resizeImage(cropped)
  emit?.('resized', { data: image.data, shape: bgrShape(image) })

  progress('clahe', 0.04)
  const preprocessed = applyClahe(image)
  emit?.('clahe', { data: preprocessed.data, shape: grayShape(preprocessed) })

  const { width, height } = preprocessed
  progress('segnet', 0.05)
  const patches = await runSegnet(opts.ort, opts.session, preprocessed, {
    batchSize: opts.batchSize ?? SEGNET_BATCH,
    win: SEGNET_WINDOW,
    step: SEGNET_STEP,
    onProgress: (done, total) => progress('segnet', 0.05 + 0.9 * (done / total)),
  })
  if (emit) {
    const all = new Uint8Array(patches.length * SEGNET_WINDOW * SEGNET_WINDOW)
    patches.forEach((p, i) => all.set(p, i * SEGNET_WINDOW * SEGNET_WINDOW))
    emit('patches', { data: all, shape: [patches.length, SEGNET_WINDOW, SEGNET_WINDOW] })
  }

  progress('merge', 0.95)
  const merged = mergePatches(patches, height, width, SEGNET_WINDOW, SEGNET_STEP)
  patches.length = 0
  emit?.('merged', { data: merged, shape: [height, width] })
  const masks = classMasks(merged, width, height)

  const predictions: InputPredictions = {
    width,
    height,
    original: { data: image.data.slice(), width, height }, // cv2.resize at identical size == copy
    preprocessed: { data: preprocessed.data.slice(), width, height },
    ...masks,
  }
  emitPredictions('pred', predictions, emit)

  progress('noise filter', 0.97)
  const filtered = filterPredictions(predictions)
  emitPredictions('filt', filtered, emit)

  progress('staff lines', 0.99)
  const staff = makeLinesStronger(filtered.staff)
  emit?.('staff_strong', { data: staff.data, shape: grayShape(staff) })
  progress('done', 1)
  return { ...filtered, staff }
}
