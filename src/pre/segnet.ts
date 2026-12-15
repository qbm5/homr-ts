/**
 * Segnet sliding-window inference + patch merge (image -> 5 class masks).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/segmentation/inference_segnet.py (inference,
 * extract_patch, merge_patches, Segnet.run).
 *
 * onnxruntime is injected (caller passes the `ort` namespace and an
 * InferenceSession) and only TYPES are imported here, so this module runs in
 * Node (onnxruntime-node) and in a Web Worker (onnxruntime-web).
 *
 * Note: homr also calls cv2.resize(original, (staff.shape[1], staff.shape[0]))
 * in extract() and get_predictions(); the target size always equals the input
 * size there and cv2.resize with an identical size is an exact copy, so no
 * resize code is needed.
 */
import type * as OrtNs from 'onnxruntime-common'
import type { GrayImage, Mask } from './types'

export interface WindowOrigin {
  y: number
  x: number
}

/** homr's window loop (inference()). y/x may be negative for images smaller than the window. */
export function windowOrigins(h: number, w: number, win = 320, step = 320): WindowOrigin[] {
  const out: WindowOrigin[] = []
  for (let yl = 0; yl < Math.max(h, win); yl += step) {
    const y = Math.min(yl, h - win)
    for (let xl = 0; xl < Math.max(w, win); xl += step) {
      out.push({ y, x: Math.min(xl, w - win) })
    }
  }
  return out
}

/**
 * extract_patch on the GRAY2BGR float32 CHW image (3 identical channels), written
 * into out[offset .. offset + 3*win*win). Padded with 255; the in-image region is
 * copied TOP-LEFT aligned (homr quirk: not at offset y-y0).
 */
export function extractPatchInto(
  gray: GrayImage,
  y: number,
  x: number,
  win: number,
  out: Float32Array,
  offset: number,
): void {
  const { width: w, height: h, data } = gray
  const plane = win * win
  out.fill(255, offset, offset + 3 * plane)
  const y0 = Math.max(y, 0)
  const x0 = Math.max(x, 0)
  const y1 = Math.min(y + win, h)
  const x1 = Math.min(x + win, w)
  const ph = y1 - y0
  const pw = x1 - x0
  for (let r = 0; r < ph; r++) {
    const src = (y0 + r) * w + x0
    const dst = offset + r * win
    for (let c = 0; c < pw; c++) {
      const v = data[src + c]
      out[dst + c] = v
      out[dst + plane + c] = v
      out[dst + 2 * plane + c] = v
    }
  }
}

export interface RunSegnetOptions {
  batchSize?: number
  win?: number
  step?: number
  onProgress?: (done: number, total: number) => void
}

/** Run segnet over all windows; returns one argmax class map (win*win) per window, in homr order. */
export async function runSegnet(
  ort: typeof OrtNs,
  session: OrtNs.InferenceSession,
  gray: GrayImage,
  opts: RunSegnetOptions = {},
): Promise<Uint8Array[]> {
  const batchSize = opts.batchSize ?? 8
  const win = opts.win ?? 320
  const step = opts.step ?? 320
  const origins = windowOrigins(gray.height, gray.width, win, step)
  const total = origins.length
  const inName = session.inputNames[0]
  const outName = session.outputNames[0]
  const per = 3 * win * win
  const buffers = new Map<number, Float32Array>()
  const result: Uint8Array[] = []

  for (let b = 0; b < total; b += batchSize) {
    const n = Math.min(batchSize, total - b)
    let buf = buffers.get(n)
    if (!buf) {
      buf = new Float32Array(n * per)
      buffers.set(n, buf)
    }
    for (let i = 0; i < n; i++) {
      const o = origins[b + i]
      extractPatchInto(gray, o.y, o.x, win, buf, i * per)
    }
    const input = new ort.Tensor('float32', buf, [n, 3, win, win])
    const outputs = await session.run({ [inName]: input })
    const out = outputs[outName]
    const data = out.data as Float32Array
    const dims = out.dims as readonly number[]
    const classes = dims[1]
    const plane = win * win
    for (let i = 0; i < n; i++) {
      const base = i * classes * plane
      const am = new Uint8Array(plane)
      for (let p = 0; p < plane; p++) {
        let best = data[base + p]
        let bi = 0
        for (let c = 1; c < classes; c++) {
          const v = data[base + c * plane + p]
          if (v > best) {
            best = v
            bi = c
          }
        }
        am[p] = bi
      }
      result.push(am)
    }
    ;(input as { dispose?: () => void }).dispose?.()
    ;(out as { dispose?: () => void }).dispose?.()
    opts.onProgress?.(b + n, total)
  }
  return result
}

/**
 * Exact port of merge_patches: float32 accumulation, float32 division by the
 * overlap count, then astype(int64) (truncation). Overlapping windows therefore
 * average class indices (e.g. 2 and 5 -> 3), faithfully reproduced.
 */
export function mergePatches(patches: Uint8Array[], h: number, w: number, win: number, step: number): Uint8Array {
  const sum = new Float32Array(h * w)
  const weight = new Uint8Array(h * w)
  let idx = 0
  for (let iy = 0; iy < h; iy += step) {
    const y = Math.min(iy, h - win)
    const y0 = Math.max(y, 0)
    const y1 = Math.min(y + win, h)
    for (let ix = 0; ix < w; ix += step) {
      const x = Math.min(ix, w - win)
      const x0 = Math.max(x, 0)
      const x1 = Math.min(x + win, w)
      const patch = patches[idx]
      if (!patch) throw new Error(`mergePatches: missing patch ${idx}`)
      const pw = x1 - x0
      for (let r = 0; r < y1 - y0; r++) {
        const d = (y0 + r) * w + x0
        const s = r * win
        for (let c = 0; c < pw; c++) {
          sum[d + c] += patch[s + c]
          weight[d + c]++
        }
      }
      idx++
    }
  }
  const out = new Uint8Array(h * w)
  for (let i = 0; i < out.length; i++) {
    const wt = weight[i] || 1
    out[i] = Math.fround(sum[i] / wt) // nonnegative: truncation == floor via typed-array store
  }
  return out
}

export interface ClassMasks {
  stems_rest: Mask
  notehead: Mask
  clefs_keys: Mask
  staff: Mask
  symbols: Mask
}

function eqMask(merged: Uint8Array, v: number, width: number, height: number): Mask {
  const d = new Uint8Array(merged.length)
  for (let i = 0; i < d.length; i++) d[i] = merged[i] === v ? 1 : 0
  return { data: d, width, height }
}

export function classMasks(merged: Uint8Array, width: number, height: number): ClassMasks {
  return {
    stems_rest: eqMask(merged, 1, width, height),
    notehead: eqMask(merged, 2, width, height),
    clefs_keys: eqMask(merged, 3, width, height),
    staff: eqMask(merged, 4, width, height),
    symbols: eqMask(merged, 5, width, height),
  }
}
