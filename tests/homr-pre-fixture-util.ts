/**
 * Loader for the small cv2/PIL reference fixtures written by
 * `sidecar/tools/dump_homr_pre.py --fixtures tests/fixtures/homr-pre <image>`.
 * Arrays are stored as {shape, dtype, zb64}: zlib-compressed raw bytes, base64.
 */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { inflateSync } from 'node:zlib'

export interface FixArray {
  shape: number[]
  dtype: string
  zb64: string
}

export const FIXTURE_DIR = join(__dirname, 'fixtures', 'homr-pre')

export function loadFixture<T = any>(name: string): T {
  return JSON.parse(readFileSync(join(FIXTURE_DIR, name), 'utf8')) as T
}

/** Decode a fixture array to bytes. Only uint8 (and int64 stored as uint8) is used. */
export function decodeArray(a: FixArray): Uint8Array {
  const buf = inflateSync(Buffer.from(a.zb64, 'base64'))
  if (a.dtype !== 'uint8') throw new Error(`unsupported fixture dtype ${a.dtype}`)
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
}

/** Count differing bytes (for readable failure messages). */
export function countDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Math.max(a.length, b.length)
  let n = 0
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++
  return n
}
