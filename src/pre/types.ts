/**
 * Shared types and exact-arithmetic helpers for the homr stage-(a) port
 * (image -> segmentation predictions).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/main.py (load_and_preprocess_predictions), homr/model.py
 * (InputPredictions), plus OpenCV's cvtColor(COLOR_BGR2GRAY) 8-bit formula.
 *
 * Conventions (mirror numpy/OpenCV layouts so dumps compare byte-for-byte):
 *  - All images are flat, row-major Uint8Array.
 *  - `BgrImage` is 3-channel interleaved B,G,R (what cv2.imread returns).
 *  - `GrayImage` is 1-channel.
 *  - `Mask` is 1-channel with values 0/1 (homr's uint8 class masks).
 */

export interface GrayImage {
  data: Uint8Array
  width: number
  height: number
}

/** 3-channel interleaved, B,G,R order (OpenCV's native order). */
export interface BgrImage {
  data: Uint8Array
  width: number
  height: number
}

/** 0/1 valued single-channel mask (same layout as GrayImage). */
export type Mask = GrayImage

/**
 * Decoded pixels as delivered by a PNG/JPEG decoder (pngjs, ImageData, ...).
 * `channels` is 3 (RGB) or 4 (RGBA). Alpha is DROPPED, not composited —
 * that is what cv2.imread(path) (IMREAD_COLOR) does for RGBA PNGs.
 */
export interface DecodedImage {
  data: Uint8Array | Uint8ClampedArray
  width: number
  height: number
  channels: 3 | 4
}

/** TS equivalent of homr.model.InputPredictions. All share width/height. */
export interface InputPredictions {
  width: number
  height: number
  /** BGR interleaved, 3 channels (homr keeps the cv2 colour image). */
  original: BgrImage
  /** CLAHE output, grayscale. */
  preprocessed: GrayImage
  notehead: Mask
  symbols: Mask
  staff: Mask
  clefs_keys: Mask
  stems_rest: Mask
}

/** Decoded RGB(A) -> cv2-equivalent BGR (alpha dropped). */
export function decodedToBgr(img: DecodedImage): BgrImage {
  const { width, height, channels, data } = img
  const n = width * height
  if (data.length < n * channels) throw new Error('decodedToBgr: data too short')
  const out = new Uint8Array(n * 3)
  for (let i = 0, s = 0, d = 0; i < n; i++, s += channels, d += 3) {
    out[d] = data[s + 2]
    out[d + 1] = data[s + 1]
    out[d + 2] = data[s]
  }
  return { data: out, width, height }
}

/**
 * cv2.cvtColor(img, COLOR_BGR2GRAY) for 8-bit input, bit-exact with
 * opencv-python 5.0.0 (verified exhaustively over all 2^24 colours):
 *   gray = (B*3735 + G*19235 + R*9798 + 16384) >> 15
 */
export function bgrToGray(img: BgrImage): GrayImage {
  const { width, height, data } = img
  const n = width * height
  const out = new Uint8Array(n)
  for (let i = 0, s = 0; i < n; i++, s += 3) {
    out[i] = (data[s] * 3735 + data[s + 1] * 19235 + data[s + 2] * 9798 + 16384) >> 15
  }
  return { data: out, width, height }
}

/** cv2.cvtColor(gray, COLOR_GRAY2BGR): replicate the channel. */
export function grayToBgr(img: GrayImage): BgrImage {
  const n = img.width * img.height
  const out = new Uint8Array(n * 3)
  for (let i = 0, d = 0; i < n; i++, d += 3) {
    const v = img.data[i]
    out[d] = v
    out[d + 1] = v
    out[d + 2] = v
  }
  return { data: out, width: img.width, height: img.height }
}

/**
 * Round half to even — Python's round(), numpy.rint, and OpenCV's cvRound /
 * saturate_cast (lrint in the default FE_TONEAREST mode).
 */
export function roundHalfEven(x: number): number {
  const f = Math.floor(x)
  const d = x - f
  if (d > 0.5) return f + 1
  if (d < 0.5) return f
  return f % 2 === 0 ? f : f + 1
}

/** Progress callback: stage name and fraction 0..1 within the whole stage (a). */
export type ProgressFn = (stage: string, fraction: number) => void
