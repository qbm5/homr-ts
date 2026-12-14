import { describe, it, expect } from 'vitest'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { windowOrigins, extractPatchInto, runSegnet } from '../src/pre/segnet'
import { countDiff } from './homr-pre-fixture-util'

function ref(h: number, w: number, win: number, step: number) {
  const out: { y: number; x: number }[] = []
  for (let yl = 0; yl < Math.max(h, win); yl += step) {
    const y = Math.min(yl, h - win)
    for (let xl = 0; xl < Math.max(w, win); xl += step) out.push({ y, x: Math.min(xl, w - win) })
  }
  return out
}

describe('windowOrigins', () => {
  for (const [h, w] of [[100, 200], [320, 320], [2326, 1700], [1920, 1920], [321, 640]]) {
    it(`${h}x${w}`, () => {
      const o = windowOrigins(h, w)
      expect(o).toEqual(ref(h, w, 320, 320))
      expect(o.length).toBe(Math.ceil(Math.max(h, 320) / 320) * Math.ceil(Math.max(w, 320) / 320))
    })
  }
  it('negative origin for small image', () => {
    expect(windowOrigins(100, 200)).toEqual([{ y: -220, x: -120 }])
  })
})

describe('extractPatchInto', () => {
  it('pads with 255 and copies top-left aligned (3 identical channels)', () => {
    const gray = { data: Uint8Array.from([1, 2, 3, 4, 5, 6]), width: 3, height: 2 }
    const win = 4
    const out = new Float32Array(3 * win * win)
    extractPatchInto(gray, -2, -1, win, out, 0)
    // y0=0,y1=min(2,2)=2; x0=0,x1=min(3,3)=3 -> rows 0..1, cols 0..2 copied at top-left
    const exp = [1, 2, 3, 255, 4, 5, 6, 255, 255, 255, 255, 255, 255, 255, 255, 255]
    for (let c = 0; c < 3; c++) expect(Array.from(out.subarray(c * 16, c * 16 + 16))).toEqual(exp)
  })
  it('respects offset and interior window', () => {
    const data = Uint8Array.from({ length: 36 }, (_, i) => i)
    const out = new Float32Array(5 + 3 * 4).fill(-1)
    extractPatchInto({ data, width: 6, height: 6 }, 1, 2, 2, out, 5)
    expect(Array.from(out.subarray(5, 9))).toEqual([8, 9, 14, 15])
    expect(out[0]).toBe(-1)
  })
})

const GOLD = process.env.HOMR_GOLDEN_DIR
const MODELS = process.env.HOMR_MODELS_DIR
describe.skipIf(!GOLD || !MODELS)('runSegnet vs python patches (onnxruntime-node)', () => {
  it('test2', async () => {
    const ort = await import('onnxruntime-node')
    const dir = join(GOLD!, 'test2')
    expect(existsSync(dir)).toBe(true)
    const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'))
    const rd = (n: string) => new Uint8Array(readFileSync(join(dir, meta.arrays[n].file)))
    const [H, W] = meta.arrays.clahe.shape
    const session = await ort.InferenceSession.create(join(MODELS!, 'segnet.onnx'))
    const patches = await runSegnet(ort as any, session as any, { data: rd('clahe'), width: W, height: H })
    const exp = rd('patches')
    expect(patches.length).toBe(meta.arrays.patches.shape[0])
    let diff = 0
    patches.forEach((p, i) => (diff += countDiff(p, exp.subarray(i * 102400, (i + 1) * 102400))))
    expect(diff).toBe(0)
  }, 300000)
})
