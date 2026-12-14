/**
 * homr/find_peaks.py (findPeaks.ts) against the Python implementation, incl. real row-count profiles of a staff
 * mask normalised exactly as homr's find_horizontal_lines does (np.insert zeros, (count-mean)/std).
 */
import { describe, expect, it } from 'vitest'
import { decodeArray, loadFixture } from './homr-detect-fixture-util'
import { findPeaks } from '../src/detect/findPeaks'
import { npMean, npStd } from '../src/detect/np'

function xs32(seed: number, n: number): number[] {
  let s = seed >>> 0
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    s = (s ^ (s << 13)) >>> 0
    s = (s ^ (s >>> 17)) >>> 0
    s = (s ^ (s << 5)) >>> 0
    out.push(s)
  }
  return out
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    t[n] = c >>> 0
  }
  return t
})()

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

const fx = loadFixture('findpeaks.json')

describe('findPeaks == homr.find_peaks.find_peaks', () => {
  it('synthetic plateau-heavy signals with every option combination', () => {
    const bad: string[] = []
    for (const [n, seed, lv, normalised, height, distance, prom, peaks] of fx.synthetic) {
      let x = xs32(seed, n).map((h) => (h % lv) / 2.0)
      if (normalised && n > 0) {
        const m = npMean(x)
        const sd = npStd(x)
        if (sd > 0) x = x.map((v) => (v - m) / sd)
      }
      const got = findPeaks(x, {
        height: height ?? undefined,
        distance: distance ?? undefined,
        prominence: prom ?? undefined,
      })
      if (JSON.stringify(got) !== JSON.stringify(peaks)) bad.push(`n=${n} seed=${seed}`)
    }
    expect(bad).toEqual([])
  })

  it('real staff-mask row-count profiles (normalised like find_horizontal_lines)', () => {
    for (const e of fx.real) {
      const counts = decodeArray(e.counts)
      const cn = Array.from(counts)
      const mean = npMean(cn)
      const std = npStd(cn)
      expect(Object.is(mean, e.mean), 'mean').toBe(true)
      expect(Object.is(std, e.std), 'std').toBe(true)
      const norm = Float64Array.from(cn, (c) => (c - mean) / std)
      expect(crc32(new Uint8Array(norm.buffer)), 'norm crc').toBe(e.normCrc)
      for (const [thr, unit, peaks] of e.runs) {
        const got = findPeaks(norm, { height: thr, distance: unit, prominence: 1 })
        expect(got, `thr ${thr} unit ${unit}`).toEqual(peaks)
      }
    }
  })
})
