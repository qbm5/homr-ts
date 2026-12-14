/**
 * cv2.getStructuringElement(MORPH_ELLIPSE) / dilate / erode / subtract (cv/morph.ts) against OpenCV 5.0.0.
 * Images are regenerated from a documented xorshift32 stream (see fixturegen/np_morph.py); results compared by
 * crc32 of the uint8 output.
 */
import { describe, expect, it } from 'vitest'
import { decodeArray, loadFixture } from './homr-detect-fixture-util'
import { dilate, ellipseKernel, erode, subtractSat, type Kernel } from '../src/detect/cv/morph'
import type { GrayImage } from '../src/pre/types'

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

function genImg(w: number, h: number, seed: number, mode: string): GrayImage {
  const hs = xs32(seed, w * h)
  const f =
    mode === 'gray' ? (v: number) => v % 256 : mode === 'sparse' ? (v: number) => (v % 100 < 3 ? 1 : 0) : (v: number) => (v % 100 >= 3 ? 1 : 0)
  return { data: Uint8Array.from(hs.map(f)), width: w, height: h }
}

function customKernel(kw: number, kh: number, seed: number): Kernel {
  return { data: Uint8Array.from(xs32(seed, kw * kh).map((v) => (v % 3 ? 1 : 0))), width: kw, height: kh }
}

const fx = loadFixture('morph.json')

describe('ellipseKernel == cv2.getStructuringElement(MORPH_ELLIPSE)', () => {
  it('explicit element bits (homr sizes and others)', () => {
    for (const [key, bits] of Object.entries(fx.ellipse) as [string, number[]][]) {
      const [kw, kh] = key.split('x').map(Number)
      const k = ellipseKernel(kw, kh)
      expect([k.width, k.height], key).toEqual([kw, kh])
      expect(Array.from(k.data), key).toEqual(bits)
    }
  })
  it('random sizes (crc of element)', () => {
    const bad: string[] = []
    for (const [kw, kh, crc] of fx.ellipseRandom) {
      if (crc32(ellipseKernel(kw, kh).data) !== crc) bad.push(`${kw}x${kh}`)
    }
    expect(bad).toEqual([])
  })
})

describe('dilate / erode == cv2 (default anchor, border, 1 iteration)', () => {
  it('random images with ellipse / rect / arbitrary kernels', () => {
    const bad: string[] = []
    for (const [w, h, seed, mode, kw, kh, kind, cd, ce] of fx.cases) {
      const img = genImg(w, h, seed, mode)
      const k: Kernel =
        kind === 'ellipse'
          ? ellipseKernel(kw, kh)
          : kind === 'rect'
            ? { data: new Uint8Array(kw * kh).fill(1), width: kw, height: kh }
            : customKernel(kw, kh, seed + 1)
      if (crc32(dilate(img, k).data) !== cd) bad.push(`dilate ${kind} ${w}x${h} k${kw}x${kh} ${mode}`)
      if (crc32(erode(img, k).data) !== ce) bad.push(`erode ${kind} ${w}x${h} k${kw}x${kh} ${mode}`)
    }
    expect(bad).toEqual([])
  })

  it("homr's kernels on hash images", () => {
    const sizes: [number, number][] = [[5, 35], [1, 5], [5, 3], [9, 3]]
    for (const row of fx.homr) {
      const [w, h, seed, mode] = row
      const img = genImg(w, h, seed, mode)
      sizes.forEach(([kw, kh], i) => {
        const k = ellipseKernel(kw, kh)
        expect(crc32(dilate(img, k).data), `dilate ${kw}x${kh} ${w}x${h}`).toBe(row[4 + 2 * i])
        expect(crc32(erode(img, k).data), `erode ${kw}x${kh} ${w}x${h}`).toBe(row[5 + 2 * i])
      })
    }
  })

  it('real staff-mask crop (brace/dot pipeline: erode (1,5) then dilate (5,35))', () => {
    const a = fx.real.img
    const img: GrayImage = { data: decodeArray(a) as Uint8Array, width: a.shape[1], height: a.shape[0] }
    expect(crc32(dilate(img, ellipseKernel(5, 35)).data)).toBe(fx.real.d535)
    expect(crc32(erode(img, ellipseKernel(1, 5)).data)).toBe(fx.real.e15)
    expect(crc32(erode(img, ellipseKernel(5, 3)).data)).toBe(fx.real.e53)
    expect(crc32(dilate(img, ellipseKernel(9, 3)).data)).toBe(fx.real.d93)
    expect(crc32(dilate(erode(img, ellipseKernel(1, 5)), ellipseKernel(5, 35)).data)).toBe(fx.real.pipeline)
  })

  it('dilate (5,35) of a 1900x2700 mask is fast enough', () => {
    const img = genImg(1900, 2700, 99, 'sparse')
    const t0 = performance.now()
    dilate(img, ellipseKernel(5, 35))
    const ms = performance.now() - t0
    console.log(`dilate (5,35) 1900x2700: ${ms.toFixed(0)} ms`)
    expect(ms).toBeLessThan(5000)
  })
})

describe('subtractSat == cv2.subtract (uint8)', () => {
  it('saturates at 0', () => {
    const { n, seedA, seedB, crc } = fx.subtract
    const a: GrayImage = { data: Uint8Array.from(xs32(seedA, n).map((v) => v % 256)), width: n, height: 1 }
    const b: GrayImage = { data: Uint8Array.from(xs32(seedB, n).map((v) => v % 256)), width: n, height: 1 }
    expect(crc32(subtractSat(a, b).data)).toBe(crc)
  })
})
