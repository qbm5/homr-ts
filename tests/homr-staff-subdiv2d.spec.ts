import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { cvDelaunayTriangleList } from '../src/staff/cvSubdiv2D'
import { decodeF32, decodeU8, loadFixture, type FixArray } from './homr-staff-fixture-util'

interface Case {
  kind: string
  rect: [number, number, number, number]
  points: FixArray
  int16: boolean
  tri?: FixArray
  sha: string
}

function decodePoints(c: Case): Float32Array {
  if (!c.int16) return decodeF32(c.points)
  const b = decodeU8(c.points)
  const d = new Int16Array(b.buffer, b.byteOffset, b.length >> 1)
  const n = d.length >> 1
  const out = new Float32Array(n * 2)
  let x = 0
  let y = 0
  for (let i = 0; i < n; i++) {
    x += d[i]
    y += d[n + i]
    out[2 * i] = x
    out[2 * i + 1] = y
  }
  return out
}

const fx = loadFixture<{ cases: Case[] }>('subdiv2d.json')

describe('cvDelaunayTriangleList vs cv2.Subdiv2D', () => {
  it('has >= 200 cases', () => {
    expect(fx.cases.length).toBeGreaterThanOrEqual(200)
  })

  const byKind = new Map<string, Case[]>()
  for (const c of fx.cases) byKind.set(c.kind, [...(byKind.get(c.kind) ?? []), c])

  for (const [kind, cases] of byKind) {
    it(`${kind}: ${cases.length} cases bit-exact`, () => {
      let bad = 0
      for (const c of cases) {
        const pts = decodePoints(c)
        const [x, y, width, height] = c.rect
        const out = cvDelaunayTriangleList({ x, y, width, height }, pts)
        const sha = createHash('sha256')
          .update(Buffer.from(out.buffer, out.byteOffset, out.byteLength))
          .digest('hex')
          .slice(0, 32)
        let ok = sha === c.sha
        if (c.tri) {
          const idx = decodeU8(c.tri)
          const exp = new Float32Array(idx.length * 2)
          for (let i = 0; i < idx.length; i++) {
            exp[2 * i] = pts[2 * idx[i]]
            exp[2 * i + 1] = pts[2 * idx[i] + 1]
          }
          ok = ok && out.length === exp.length && exp.every((v, i) => v === out[i])
        }
        if (!ok) bad++
      }
      expect(bad).toBe(0)
    })
  }

  it('timing for a typical homr set (~120 points)', () => {
    const c = fx.cases.filter((k) => k.kind === 'homr_src').sort(
      (a, b) => Math.abs(decodePoints(a).length / 2 - 120) - Math.abs(decodePoints(b).length / 2 - 120),
    )[0]
    const pts = decodePoints(c)
    const [x, y, width, height] = c.rect
    const t0 = performance.now()
    const N = 50
    for (let i = 0; i < N; i++) cvDelaunayTriangleList({ x, y, width, height }, pts)
    const ms = (performance.now() - t0) / N
    console.log(`subdiv2d ${pts.length / 2} points: ${ms.toFixed(3)} ms/call`)
    expect(ms).toBeLessThan(100)
  })
})
