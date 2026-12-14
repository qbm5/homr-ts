import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { cvContourBoundingRects } from '../src/staff/cvContours'
import { decodeI32, decodeU8, loadFixture, type FixArray } from './homr-staff-fixture-util'

interface Fx {
  names: string[]
  shapes: number[][]
  bitLens: number[]
  bits: FixArray
  rectCounts: number[]
  rectSha256: string[]
  rects: FixArray
  realisticFrom: number
}

describe('cvContourBoundingRects vs cv2.findContours(RETR_TREE, CHAIN_APPROX_SIMPLE)', () => {
  const fx = loadFixture<Fx>('contours.json')
  const bits = decodeU8(fx.bits)
  const rects = decodeI32(fx.rects)

  const image = (i: number, off: number) => {
    const [h, w] = fx.shapes[i]
    const data = new Uint8Array(w * h)
    for (let p = 0; p < data.length; p++) data[p] = (bits[off + (p >> 3)] >> (7 - (p & 7))) & 1 ? 255 : 0
    return { data, width: w, height: h }
  }

  it('has >= 200 synthetic + 5 realistic cases', () => {
    expect(fx.realisticFrom).toBeGreaterThanOrEqual(200)
    expect(fx.names.length - fx.realisticFrom).toBeGreaterThanOrEqual(5)
  })

  it('rect multisets are identical (sorted by y,x,w,h)', () => {
    let off = 0
    let ro = 0
    const bad: string[] = []
    fx.names.forEach((name, i) => {
      const img = image(i, off)
      off += fx.bitLens[i]
      const got = cvContourBoundingRects(img)
      const flat = new Int32Array(got.length * 4)
      got.forEach((r, k) => flat.set([r.x, r.y, r.width, r.height], k * 4))
      const cnt = fx.rectCounts[i]
      const sha = createHash('sha256').update(Buffer.from(flat.buffer)).digest('hex').slice(0, 16)
      let ok = sha === fx.rectSha256[i] && got.length === Math.abs(cnt)
      if (cnt >= 0) {
        const exp = rects.subarray(ro, ro + cnt * 4)
        ro += cnt * 4
        ok = ok && flat.length === exp.length && flat.every((v, k) => v === exp[k])
      }
      if (!ok) bad.push(`${i} ${name} ${img.width}x${img.height} got=${got.length} exp=${Math.abs(cnt)}`)
    })
    expect(ro).toBe(rects.length)
    expect(bad).toEqual([])
  })

  it('is fast on a 1300x120 page crop', () => {
    const i = fx.names.findIndex((n) => n.includes('1300'))
    let off = 0
    for (let k = 0; k < i; k++) off += fx.bitLens[k]
    const img = image(i, off)
    cvContourBoundingRects(img)
    const t = performance.now()
    for (let k = 0; k < 10; k++) cvContourBoundingRects(img)
    console.log(`contours ${img.width}x${img.height}: ${((performance.now() - t) / 10).toFixed(2)} ms`)
  })
})
