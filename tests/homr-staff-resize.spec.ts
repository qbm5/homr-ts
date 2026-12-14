import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
// @ts-ignore no type declarations for pngjs (same as scripts/omr-infer.ts)
import { PNG } from 'pngjs'
import { describe, expect, it } from 'vitest'
import { cvResizeLinear } from '../src/staff/cvResize'
import { bgrToGray, decodedToBgr, type GrayImage } from '../src/pre/types'
import { decodeU8, loadFixture, countDiff, type FixArray } from './homr-staff-fixture-util'

// mulberry32, mirrored in fixturegen/gen_resize.py
function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return (t ^ (t >>> 14)) >>> 0
  }
}

function makeImage(kind: string, seed: number, w: number, h: number): GrayImage {
  const rng = mulberry32(seed)
  const data = new Uint8Array(w * h)
  if (kind === 'noise') {
    for (let i = 0; i < w * h; i++) data[i] = rng() >>> 24
  } else if (kind === 'ramp') {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = (x * 7 + y * 13 + ((x * y) >> 3)) & 255
  } else {
    data.fill(255)
    const fill = (x0: number, y0: number, rw: number, rh: number, v: number) => {
      for (let y = y0; y < Math.min(h, y0 + rh); y++) for (let x = x0; x < Math.min(w, x0 + rw); x++) data[y * w + x] = v
    }
    const count = 4 + (rng() % 40)
    for (let i = 0; i < count; i++) {
      const t = rng() % 3
      if (t === 0) {
        const y = rng() % h, x0 = rng() % w, ln = (rng() % w) + 1, th = 1 + (rng() % 2), v = rng() % 80
        fill(x0, y, ln, th, v)
      } else if (t === 1) {
        const x = rng() % w, y0 = rng() % h, ln = (rng() % h) + 1, th = 1 + (rng() % 2), v = rng() % 80
        fill(x, y0, th, ln, v)
      } else {
        const x0 = rng() % w, y0 = rng() % h, bw = 1 + (rng() % 12), bh = 1 + (rng() % 12), v = rng() % 256
        fill(x0, y0, bw, bh, v)
      }
    }
  }
  return { data, width: w, height: h }
}

const sha = (a: Uint8Array) => createHash('sha256').update(a).digest('hex')

interface Case { tag: string; kind: string; seed: number; sw: number; sh: number; dw: number; dh: number; srcSha: string; outSha: string; out?: FixArray }
interface PageCase { tag: string; crop: number[] | null; dw: number; dh: number; outSha: string }
interface Fix { cases: Case[]; pages: { file: string; width: number; height: number; graySha: string; cases: PageCase[] }[] }

const fx = loadFixture<Fix>('resize.json')

describe('cvResizeLinear vs cv2.resize (INTER_LINEAR, uint8 1ch)', () => {
  it('synthetic cases are bit-exact', () => {
    expect(fx.cases.length).toBeGreaterThanOrEqual(250)
    const bad: string[] = []
    for (const c of fx.cases) {
      const src = makeImage(c.kind, c.seed, c.sw, c.sh)
      expect(sha(src.data).slice(0, 16)).toBe(c.srcSha)
      const out = cvResizeLinear(src, c.dw, c.dh)
      expect(out.width).toBe(c.dw)
      expect(out.height).toBe(c.dh)
      if (c.out && countDiff(out.data, decodeU8(c.out)) !== 0) bad.push(`${c.tag} ${c.sw}x${c.sh}->${c.dw}x${c.dh} (full)`)
      else if (sha(out.data) !== c.outSha) bad.push(`${c.tag} ${c.kind} ${c.sw}x${c.sh}->${c.dw}x${c.dh}`)
    }
    expect(bad).toEqual([])
  })

  // Needs the reference page images (not shipped): set HOMR_SHEETS_DIR.
  it.skipIf(!process.env.HOMR_SHEETS_DIR)('real pages and staff crops (test1.png, test2.png) are bit-exact', () => {
    let n = 0
    for (const p of fx.pages) {
      const png = PNG.sync.read(readFileSync(join(process.env.HOMR_SHEETS_DIR ?? '', p.file)))
      const gray = bgrToGray(decodedToBgr({ data: png.data, width: png.width, height: png.height, channels: 4 }))
      expect(gray.width).toBe(p.width)
      expect(gray.height).toBe(p.height)
      expect(sha(gray.data)).toBe(p.graySha)
      for (const c of p.cases) {
        let src = gray
        if (c.crop) {
          const [x0, y0, w, h] = c.crop
          const d = new Uint8Array(w * h)
          for (let y = 0; y < h; y++) d.set(gray.data.subarray((y0 + y) * gray.width + x0, (y0 + y) * gray.width + x0 + w), y * w)
          src = { data: d, width: w, height: h }
        }
        expect(sha(cvResizeLinear(src, c.dw, c.dh).data), `${p.file} ${c.tag}`).toBe(c.outSha)
        n++
      }
    }
    expect(n).toBe(26)
  })

  it('timing 1920x2500 -> 1600x2083', () => {
    const src = makeImage('scan', 7, 1920, 2500)
    cvResizeLinear(src, 1600, 2083)
    const t0 = performance.now()
    for (let i = 0; i < 5; i++) cvResizeLinear(src, 1600, 2083)
    console.log('cvResizeLinear 1920x2500->1600x2083 ms:', ((performance.now() - t0) / 5).toFixed(1))
  })
})
