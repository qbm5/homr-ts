import { describe, expect, it } from 'vitest'
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { npDiff, npMean, npMedian, npSum } from '../src/staff/numpyMath'
import { getAt, staffFromGrid, staffPointUnitSize, transformStaff } from '../src/staff/staffModel'
import { calculateRegion, ensureSameNumberOfStaffs, StaffRegions } from '../src/staff/regions'
import {
  cropImageAndReturnNewTop,
  getTrOmrCanvasSize,
  removeBlackContoursAtEdges,
} from '../src/staff/imageUtils'
import {
  calculateSpanAndOptimalPoints,
  dewarpStaffImage,
  warpImage,
} from '../src/staff/dewarp'
import { prepareStaffImage } from '../src/staff/prepare'
import type { GrayImage } from '../src/pre/types'
import type { MultiStaffData, StaffData } from '../src/staff/types'
import { decodeF64, decodeI32, decodeU8, loadFixture, type FixArray } from './homr-staff-fixture-util'

const fx = loadFixture<any>('glue.json')

// ---- mulberry32, identical to fixturegen/gen_glue.py
class Rng {
  a: number
  constructor(seed: number) {
    this.a = seed | 0
  }
  next(): number {
    this.a = (this.a + 0x6d2b79f5) | 0
    let t = this.a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return (t ^ (t >>> 14)) >>> 0
  }
  u53(): number {
    const a = this.next() >>> 5
    const b = this.next() >>> 6
    return (a * 67108864 + b) / 9007199254740992
  }
  uniform(lo: number, hi: number): number {
    return lo + (hi - lo) * this.u53()
  }
}

function sha(a: Uint8Array): string {
  return createHash('sha256').update(a).digest('hex').slice(0, 16)
}

function genStaff(rng: Rng, ylo: number, yhi: number, intx = false, zero2 = false): StaffData {
  const n = 3 + (rng.next() % 8)
  let x0: number
  let step: number
  if (intx) {
    x0 = rng.next() % 60
    step = 8 + (rng.next() % 38)
  } else {
    x0 = rng.uniform(0, 60)
    step = rng.uniform(8, 45)
  }
  const nl = rng.next() % 4 === 0 ? 10 : 5
  const base = rng.uniform(ylo, yhi)
  const u = rng.uniform(6, 24)
  const xs: number[] = []
  for (let i = 0; i < n; i++) xs.push(x0 + i * step)
  let ys: number[][] = []
  for (let i = 0; i < n; i++) {
    const drift = rng.uniform(-6, 6)
    const row: number[] = []
    for (let k = 0; k < nl; k++) row.push(base + k * u + drift + rng.uniform(-0.5, 0.5))
    ys.push(row)
  }
  if (zero2) {
    const shift = ys[0][2]
    ys = ys.map((r) => r.map((y) => y - shift))
  }
  return staffFromGrid(xs.map((x, i) => ({ x, y: ys[i] })), false)
}

function mkStaff(xs: number[], ys: number[][], grand = false): StaffData {
  return staffFromGrid(xs.map((x, i) => ({ x, y: ys[i] })), grand)
}

const sum5 = (s: StaffData): number[] => [s.minX, s.maxX, s.minY, s.maxY, s.averageUnitSize]

describe('rng mirror', () => {
  it('matches python', () => {
    const r = new Rng(42)
    expect([0, 1, 2, 3, 4].map(() => r.next())).toEqual(fx.rngCheck[0])
    expect(new Rng(42).u53()).toBe(fx.rngCheck[1][0])
  })
})

describe('numpyMath', () => {
  const POW10: Record<number, number> = {}
  for (let e = -8; e <= 8; e++) POW10[e] = Number('1e' + e)
  function genArray(rng: Rng, k: number): number[] {
    const n = 1 + (rng.next() % 300)
    if (k % 5 === 0) {
      let v = rng.u53() * POW10[(rng.next() % 17) - 8]
      if (rng.next() & 1) v = -v
      return new Array(n).fill(v)
    }
    const out: number[] = []
    for (let i = 0; i < n; i++) {
      if (k % 7 === 0) out.push((rng.next() % 1000) / 2)
      else {
        const m = rng.u53()
        const e = (rng.next() % 17) - 8
        const neg = rng.next() & 1
        const v = m * POW10[e]
        out.push(neg ? -v : v)
      }
    }
    return out
  }
  it('sum / mean / median are bit-exact with numpy', () => {
    const rng = new Rng(fx.numpy.seed)
    const S = decodeF64(fx.numpy.sum)
    const Mn = decodeF64(fx.numpy.mean)
    const Md = decodeF64(fx.numpy.median)
    expect(fx.numpy.count).toBeGreaterThanOrEqual(400)
    const bad = { sum: 0, mean: 0, median: 0 }
    for (let k = 0; k < fx.numpy.count; k++) {
      const a = genArray(rng, k)
      if (!Object.is(npSum(a), S[k])) bad.sum++
      if (!Object.is(npMean(a), Mn[k])) bad.mean++
      if (!Object.is(npMedian(a), Md[k])) bad.median++
    }
    expect(bad).toEqual({ sum: 0, mean: 0, median: 0 })
  })
  it('diff', () => {
    expect(npDiff([1, 4, 9.5])).toEqual([3, 5.5])
  })
})

describe('staffModel vs homr', () => {
  it('unit size, summary, get_at, transform', () => {
    const rng = new Rng(fx.staff.seed)
    fx.staff.cases.forEach((c: any, ci: number) => {
      const s = genStaff(rng, 30, 1500, ci % 3 === 0)
      const grand = !!(rng.next() & 1)
      const off: [number, number] = [rng.uniform(0, 300), rng.uniform(0, 500)]
      const sc = rng.uniform(0.2, 3.0)
      const qs: number[] = []
      for (let i = 0; i < 6; i++) qs.push(rng.uniform(-80, s.grid[s.grid.length - 1].x + 80))
      for (let i = 0; i < Math.min(3, s.grid.length - 1); i++) qs.push((s.grid[i].x + s.grid[i + 1].x) / 2)
      const staff = staffFromGrid(s.grid, grand)
      expect(s.grid.map((p) => staffPointUnitSize(p.y))).toEqual(Array.from(decodeF64(c.unit)))
      expect(sum5(staff)).toEqual(Array.from(decodeF64(c.summary)))
      expect(qs.map((q) => { const p = getAt(staff, q); return p ? staff.grid.indexOf(p) : -1 })).toEqual(c.getAt)
      const t = transformStaff(staff, off, sc)
      expect(t.grid.map((p) => p.x)).toEqual(Array.from(decodeF64(c.tx)))
      expect(t.grid.flatMap((p) => p.y)).toEqual(Array.from(decodeF64(c.ty)))
      expect(sum5(t)).toEqual(Array.from(decodeF64(c.tsummary)))
      expect(t.isGrandstaff).toBe(c.tgrand)
    })
  })
})

describe('ensureSameNumberOfStaffs / regions vs homr', () => {
  it('all four branches', () => {
    const seen = new Set<string>()
    for (const c of fx.ensure.cases) {
      const multis: MultiStaffData[] = c.systems.map((sys: number[][]) => ({
        staffs: sys.map((s) =>
          mkStaff([s[0], s[1]], [[0, 1, 2, 3, 4].map((k) => s[2] + 10 * k), [0, 1, 2, 3, 4].map((k) => s[2] + 10 * k)]),
        ),
      }))
      const r = ensureSameNumberOfStaffs(multis, c.H)
      expect(r.branch).toBe(c.branch)
      seen.add(r.branch)
      const ids = new Map<StaffData, [number, number]>()
      multis.forEach((m, si) => m.staffs.forEach((s, ti) => ids.set(s, [si, ti])))
      expect(r.multiStaffs.map((m) => m.staffs.map((s) => ids.get(s))))
        .toEqual(c.order)
    }
    expect([...seen].sort()).toEqual(['breakApart', 'dropFirst', 'dropLast', 'same'])
  })

  it('StaffRegions + calculateRegion', () => {
    for (const c of fx.regions.cases) {
      const multis: MultiStaffData[] = c.multis.map((m: any[]) => ({
        staffs: m.map((s) =>
          mkStaff(s.xs, s.xs.map(() => [0, 1, 2, 3, 4].map((k) => s.base + k * s.u))),
        ),
      }))
      const regs = new StaffRegions(multis)
      expect(regs.centers.flat()).toEqual(c.centers.flat())
      const got: number[][] = []
      multis.forEach((m) => m.staffs.forEach((s) => got.push(calculateRegion(s, regs))))
      expect(got).toEqual(c.regions)
      expect(c.ys.map((y: number) => regs.getStartOfClosestStaffAbove(y))).toEqual(c.above)
      expect(c.ys.map((y: number) => regs.getStartOfClosestStaffBelow(y))).toEqual(c.below)
    }
    expect(new StaffRegions([]).getStartOfClosestStaffBelow(5)).toBe(1e12)
  })
})

describe('imageUtils vs homr', () => {
  it('getTrOmrCanvasSize', () => {
    const rng = new Rng(fx.canvas.seed)
    const out = decodeI32(fx.canvas.out)
    for (let k = 0; k < fx.canvas.count; k++) {
      let h: number
      let w: number
      if (k < 120) {
        h = 1 + (rng.next() % 1500)
        w = 5 * h + (rng.next() % 5) - 2
      } else {
        h = 1 + (rng.next() % 3000)
        w = 1 + (rng.next() % 6000)
      }
      w = Math.max(w, 1)
      expect(getTrOmrCanvasSize(h, w), `h=${h} w=${w}`).toEqual([out[2 * k], out[2 * k + 1]])
    }
  })

  it('cropImageAndReturnNewTop edge cases', () => {
    const rng = new Rng(fx.crop.seed)
    fx.crop.cases.forEach((c: any, ci: number) => {
      const w = 3 + (rng.next() % 38)
      const h = 3 + (rng.next() % 38)
      const data = new Uint8Array(w * h)
      for (let i = 0; i < w * h; i++) data[i] = rng.next() & 255
      const co: number[] = []
      for (let i = 0; i < 4; i++) co.push(rng.next() % 3 === 0 ? rng.uniform(-40, 80) : (rng.next() % 241) / 2 - 40)
      const r = cropImageAndReturnNewTop({ data, width: w, height: h }, co[0], co[1], co[2], co[3])
      expect([r.image.height, r.image.width], `case ${ci}`).toEqual(c.shape)
      expect(r.topLeft).toEqual(c.tl)
      expect(sha(r.image.data)).toBe(c.sha)
    })
  })

  it('removeBlackContoursAtEdges (needs cvContours)', () => {
    const rng = new Rng(fx.black.seed)
    let changed = 0
    for (const c of fx.black.cases) {
      const w = 40 + (rng.next() % 100)
      const h = 30 + (rng.next() % 60)
      const img = new Uint8Array(w * h).fill(255)
      for (let i = 0; i < 6; i++) {
        let x = rng.next() % w
        let y = rng.next() % h
        let rw = 1 + (rng.next() % Math.floor(w / 2))
        let rh = 1 + (rng.next() % Math.floor(h / 2))
        const v = rng.next() & 255
        if (rng.next() % 3 === 0) x = 0
        if (rng.next() % 3 === 0) y = 0
        if (rng.next() % 4 === 0) rw = w - x
        if (rng.next() % 4 === 0) rh = h - y
        for (let yy = y; yy < Math.min(h, y + rh); yy++) img.fill(v, yy * w + x, yy * w + Math.min(w, x + rw))
      }
      const unit = [1.5, 3.0, 5.0, 8.25][rng.next() % 4]
      expect(unit).toBe(c.unit)
      const out = removeBlackContoursAtEdges({ data: img, width: w, height: h }, unit)
      expect(sha(out.data)).toBe(c.sha)
      let n = 0
      for (let i = 0; i < img.length; i++) if (out.data[i] !== img[i]) n++
      expect(n).toBe(c.changed)
      changed += n
    }
    expect(changed).toBeGreaterThan(0)
  })
})

describe('dewarp vs homr', () => {
  it('calculateSpanAndOptimalPoints', () => {
    const rng = new Rng(fx.span.seed)
    const dec = (a: FixArray): [number, number][][] => {
      const v = decodeI32(a)
      let p = 0
      const nl = v[p++]
      const lines: [number, number][][] = []
      for (let l = 0; l < nl; l++) {
        const np = v[p++]
        const line: [number, number][] = []
        for (let i = 0; i < np; i++) {
          line.push([v[p], v[p + 1]])
          p += 2
        }
        lines.push(line)
      }
      return lines
    }
    let nonEmpty = 0
    fx.span.cases.forEach((c: any, ci: number) => {
      let H = 30 + (rng.next() % 570)
      const W = 100 + (rng.next() % 1100)
      if (ci === 3) H = 11
      const s = genStaff(rng, -20, H + 20, ci % 4 === 1, ci % 3 === 0)
      expect([W, H]).toEqual([c.W, c.H])
      const r = calculateSpanAndOptimalPoints(s, W, H)
      expect(r.span, `span ${ci}`).toEqual(dec(c.span))
      expect(r.optimal, `optimal ${ci}`).toEqual(dec(c.opt))
      if (r.span.length) nonEmpty++
    })
    expect(nonEmpty).toBeGreaterThan(5)
  })
})

// ---- tests that need the cv primitives (all present at the time of writing; gated anyway)
const dir = join(__dirname, '..', 'src', 'staff')
const hasCv = ['cvResize', 'cvWarpAffine', 'cvSubdiv2D', 'cvFillConvexPoly', 'cvContours'].every((n) =>
  existsSync(join(dir, n + '.ts')),
)

describe.skipIf(!hasCv)('dewarp / prepare end-to-end vs homr', () => {
  const page: GrayImage = { data: decodeU8(fx.page), width: fx.pageW, height: fx.pageH }
  const crop = (w: number, h: number): GrayImage => {
    const d = new Uint8Array(w * h)
    for (let y = 0; y < h; y++) d.set(page.data.subarray(y * page.width, y * page.width + w), y * w)
    return { data: d, width: w, height: h }
  }

  it('calculateDewarpTransformation + warpImage', () => {
    const rng = new Rng(fx.pageCases.seed)
    for (const c of fx.pageCases.warp) {
      const img = crop(c.cw, c.ch)
      const s = genStaff(rng, 30, c.ch - 70)
      const dw = dewarpStaffImage(img, s)
      expect(dw.pa !== null, `ok ${c.cw}x${c.ch} ${dw.error}`).toBe(c.ok)
      if (!dw.pa) continue
      expect(dw.pa.simplices.flat()).toEqual(Array.from(decodeI32(c.simplices)))
      const want = decodeF64(c.affine)
      const got = dw.pa.affine.flatMap((m) => (m ? Array.from(m) : [NaN, NaN, NaN, NaN, NaN, NaN]))
      expect(got.length).toBe(want.length)
      let bad = 0
      for (let i = 0; i < want.length; i++) if (!Object.is(got[i], want[i])) bad++
      expect(bad, 'affine matrices').toBe(0)
      const out = warpImage(dw.pa, img)
      expect(sha(out.data), `warp ${c.cw}x${c.ch}`).toBe(c.sha)
    }
  })

  it('prepareStaffImage', () => {
    const xs = Array.from({ length: 17 }, (_, i) => 20 + 40 * i)
    const staffs: StaffData[] = fx.pageCases.grids.map((g: any) => {
      const flat = decodeF64(g.ys)
      return mkStaff(xs, xs.map((_, i) => Array.from(flat.subarray(5 * i, 5 * i + 5))), g.grand)
    })
    const regions = new StaffRegions(staffs.map((s) => ({ staffs: [s] })))
    staffs.forEach((s, i) => {
      const want = fx.pageCases.prepare[i]
      const r = prepareStaffImage(s, page, regions)
      expect([r.image.height, r.image.width]).toEqual(want.shape)
      expect(sha(r.image.data), `canvas ${i}`).toBe(want.sha)
      expect(sum5(r.staff)).toEqual(Array.from(decodeF64(want.tsummary)))
      expect(r.staff.grid.map((p) => p.x)).toEqual(Array.from(decodeF64(want.tx)))
      expect(r.staff.grid.flatMap((p) => p.y)).toEqual(Array.from(decodeF64(want.ty)))
      expect(r.staff.isGrandstaff).toBe(want.tgrand)
    })
  })
})
