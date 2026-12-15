/**
 * Encoder side of homr's Staff2Score: ConvertToArray + encoder session run.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/transformer/staff2score.py (ConvertToArray, predict),
 * homr/transformer/encoder_inference.py.
 *
 * Runtime-agnostic: only types are imported from onnxruntime-common; the `ort`
 * namespace and the sessions are injected by the caller.
 */
import type * as OrtNs from 'onnxruntime-common'
import type { GrayImage } from '../pre/types'

export type Ort = typeof OrtNs

/** homr ConvertToArray: float64 `(v/255 - 0.7931)/0.1738`, stored as float32. */
export function convertToArray(image: GrayImage): Float32Array {
  const n = image.width * image.height
  const out = new Float32Array(n)
  const d = image.data
  for (let i = 0; i < n; i++) out[i] = (d[i] / 255 - 0.7931) / 0.1738
  return out
}

/** Encoder input tensor [1, 1, H, W]. */
export function encoderInput(ort: Ort, image: GrayImage): OrtNs.Tensor {
  return new ort.Tensor('float32', convertToArray(image), [1, 1, image.height, image.width])
}

/** Runs the encoder ('input' -> 'output'); returns the context tensor [1, S, dim]. */
export async function runEncoder(
  ort: Ort,
  session: OrtNs.InferenceSession,
  image: GrayImage
): Promise<OrtNs.Tensor> {
  const input = encoderInput(ort, image)
  try {
    const out = await session.run({ input }, ['output'])
    return out.output
  } finally {
    input.dispose?.()
  }
}
