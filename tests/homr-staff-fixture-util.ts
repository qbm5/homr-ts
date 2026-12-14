/**
 * Loader for the small cv2/numpy reference fixtures of stage (c), written by
 * `sidecar/tools/dump_homr_staff.py --fixtures tests/fixtures/homr-staff`.
 * Arrays are stored as {shape, dtype, zb64}: zlib-compressed raw bytes
 * (little-endian), base64. Supported dtypes: uint8, int32, float32, float64.
 */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { inflateSync } from 'node:zlib'

export interface FixArray {
  shape: number[]
  dtype: string
  zb64: string
}

export const FIXTURE_DIR = join(__dirname, 'fixtures', 'homr-staff')

export function loadFixture<T = any>(name: string): T {
  return JSON.parse(readFileSync(join(FIXTURE_DIR, name), 'utf8')) as T
}

function raw(a: FixArray): Uint8Array {
  const buf = inflateSync(Buffer.from(a.zb64, 'base64'))
  // copy so the typed-array views below are aligned
  return new Uint8Array(buf)
}

export function decodeU8(a: FixArray): Uint8Array {
  if (a.dtype !== 'uint8') throw new Error(`expected uint8, got ${a.dtype}`)
  return raw(a)
}

export function decodeI32(a: FixArray): Int32Array {
  if (a.dtype !== 'int32') throw new Error(`expected int32, got ${a.dtype}`)
  return new Int32Array(raw(a).buffer)
}

export function decodeF32(a: FixArray): Float32Array {
  if (a.dtype !== 'float32') throw new Error(`expected float32, got ${a.dtype}`)
  return new Float32Array(raw(a).buffer)
}

export function decodeF64(a: FixArray): Float64Array {
  if (a.dtype !== 'float64') throw new Error(`expected float64, got ${a.dtype}`)
  return new Float64Array(raw(a).buffer)
}

/** Count differing elements (for readable failure messages). */
export function countDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Math.max(a.length, b.length)
  let n = 0
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++
  return n
}
