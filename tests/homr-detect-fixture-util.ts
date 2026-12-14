/**
 * Loader for the small cv2/numpy reference fixtures of the homr stage-(b) port,
 * written by `sidecar/tools/dump_homr_detect.py --fixtures tests/fixtures/homr-detect <image>`.
 * Arrays are stored as {shape, dtype, zb64}: zlib-compressed raw little-endian bytes, base64.
 * Non-finite floats in plain JSON are stored as the strings "NaN" / "Infinity" / "-Infinity".
 */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { inflateSync } from 'node:zlib'

export interface FixArray {
  shape: number[]
  dtype: 'uint8' | 'int32' | 'float32' | 'float64'
  zb64: string
}

export const FIXTURE_DIR = join(__dirname, 'fixtures', 'homr-detect')

const NON_FINITE: Record<string, number> = { NaN: NaN, Infinity: Infinity, '-Infinity': -Infinity }

/** Parse JSON, turning the strings "NaN"/"Infinity"/"-Infinity" back into numbers. */
export function parseDumpJson<T = any>(text: string): T {
  return JSON.parse(text, (_k, v) => (typeof v === 'string' && v in NON_FINITE ? NON_FINITE[v] : v)) as T
}

export function loadFixture<T = any>(name: string): T {
  return parseDumpJson<T>(readFileSync(join(FIXTURE_DIR, name), 'utf8'))
}

export type DecodedArray = Uint8Array | Int32Array | Float32Array | Float64Array

/** Decode a fixture array; cast the result to the typed array matching `a.dtype`. */
export function decodeArray(a: FixArray): DecodedArray {
  const buf = inflateSync(Buffer.from(a.zb64, 'base64'))
  const bytes = new Uint8Array(buf.byteLength)
  bytes.set(buf)
  switch (a.dtype) {
    case 'uint8':
      return bytes
    case 'int32':
      return new Int32Array(bytes.buffer)
    case 'float32':
      return new Float32Array(bytes.buffer)
    case 'float64':
      return new Float64Array(bytes.buffer)
    default:
      throw new Error(`unsupported fixture dtype ${(a as FixArray).dtype}`)
  }
}

/** Count differing elements (for readable failure messages). */
export function countDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Math.max(a.length, b.length)
  let n = 0
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i]) && a[i] !== b[i]) n++
  return n
}
