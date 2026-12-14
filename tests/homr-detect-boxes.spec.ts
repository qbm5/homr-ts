/**
 * Fixture-driven tests of homr/bounding_boxes.py port: createRotatedBoundingBoxes /
 * createBoundingEllipses (merge, size filters, thickening) and the overlap predicates, on small
 * masks (random shapes + crops of a thresholded real page). Expected values come from real
 * cv2 / homr (fixturegen/boxes.py). These depend on the cv primitives (contours, minAreaRect,
 * boxPoints, pointPolygonTest, rotatedRectangleIntersection, fitEllipse, ellipse2Poly).
 */
import { describe, expect, it } from 'vitest'
import {
  AngledBoundingBox,
  createBoundingEllipses,
  createRotatedBoundingBoxes,
  type BoxCreationOptions,
} from '../src/detect/boxes'
import { CvRng } from '../src/detect/cv/ellipse'
import { decodeArray, loadFixture } from './homr-detect-fixture-util'

const F: any = loadFixture('boxes.json')

/** h = (h * 31 + v) mod 2^32 over the flat int sequence */
function h32(a: ArrayLike<number>): number {
  let h = 0
  for (let i = 0; i < a.length; i++) h = (Math.imul(h, 31) + (a[i] | 0)) >>> 0
  return h
}

function mkImg(c: any) {
  const [height, width] = c.img.shape
  return { data: decodeArray(c.img) as Uint8Array, width, height }
}

function toOpts(o: any): BoxCreationOptions {
  return { skipMerging: o.skipMerging, minSize: o.minSize, maxSize: o.maxSize, thickenBoxes: o.thickenBoxes }
}

function expectBox(b: AngledBoundingBox, e: any, label: string, fullPolygon: boolean) {
  expect(b.box, `${label} box`).toEqual(e.box)
  expect(b.debugId, `${label} id`).toBe(e.id)
  expect(b.contours.length / 2, `${label} ncontour`).toBe(e.nc)
  expect(h32(b.contours), `${label} contour hash`).toBe(e.hc)
  if (fullPolygon) expect(Array.from(b.polygon), `${label} polygon`).toEqual(e.polygon)
  else {
    expect(b.polygon.length / 2, `${label} npoly`).toBe(e.np)
    expect(h32(b.polygon), `${label} poly hash`).toBe(e.hp)
  }
}

describe('createRotatedBoundingBoxes', () => {
  F.cases.forEach((c: any, ci: number) => {
    it(`case ${ci}: all option variants`, () => {
      const img = mkImg(c)
      for (const v of c.rot) {
        const got = createRotatedBoundingBoxes(img, toOpts(v.opts))
        const label = `case ${ci} ${JSON.stringify(v.opts)}`
        expect(got.length, label).toBe(v.res.length)
        got.forEach((b, i) => expectBox(b, v.res[i], `${label}[${i}]`, true))
      }
    })
  })
})

describe('createBoundingEllipses', () => {
  F.cases.forEach((c: any, ci: number) => {
    it(`case ${ci}: all option variants (fresh CvRng per call)`, () => {
      const img = mkImg(c)
      for (const v of c.ell) {
        const got = createBoundingEllipses(img, toOpts(v.opts), new CvRng())
        const label = `case ${ci} ${JSON.stringify(v.opts)}`
        expect(got.length, label).toBe(v.res.length)
        got.forEach((b, i) => expectBox(b, v.res[i], `${label}[${i}]`, false))
      }
    })
  })
})

describe('overlap predicates', () => {
  const bits = (n: number, m: number, f: (i: number, j: number) => boolean) => {
    let s = ''
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) s += f(i, j) ? '1' : '0'
    return s
  }
  F.cases.forEach((c: any, ci: number) => {
    it(`case ${ci}: isOverlapping / isIntersecting / isOverlappingExtrapolated / derived boxes`, () => {
      const img = mkImg(c)
      const P = c.pairs
      const rb = createRotatedBoundingBoxes(img, { skipMerging: true }).slice(0, 5)
      const eb = createBoundingEllipses(img, { skipMerging: true }, new CvRng()).slice(0, 5)
      const bbx = rb.map((b) => b.toBoundingBox())
      expect(rb.length).toBe(P.nr)
      expect(eb.length).toBe(P.ne)
      expect(bits(rb.length, rb.length, (i, j) => rb[i].isOverlapping(rb[j])), 'rotOverlap').toBe(P.rotOverlap)
      expect(bits(rb.length, rb.length, (i, j) => rb[i].isIntersecting(rb[j])), 'rotIntersect').toBe(P.rotIntersect)
      expect(bits(rb.length, rb.length, (i, j) => rb[i].isOverlappingExtrapolated(rb[j], 10.0)), 'rotExtrap').toBe(P.rotExtrap)
      expect(bits(rb.length, rb.length, (i, j) => rb[i].isOverlappingExtrapolated(rb[j], 4.5)), 'rotExtrap4').toBe(P.rotExtrap4)
      expect(bits(eb.length, eb.length, (i, j) => eb[i].isOverlapping(eb[j])), 'ellOverlap').toBe(P.ellOverlap)
      expect(bits(rb.length, eb.length, (i, j) => rb[i].isOverlapping(eb[j])), 'rotVsEll').toBe(P.rotVsEll)
      expect(bits(eb.length, rb.length, (i, j) => eb[i].isOverlapping(rb[j])), 'ellVsRot').toBe(P.ellVsRot)
      expect(bits(rb.length, bbx.length, (i, j) => rb[i].isOverlapping(bbx[j])), 'rotVsBBox').toBe(P.rotVsBBox)
      expect(bbx.map((b) => b.box)).toEqual(P.bboxBox)
      expect(bbx.slice(0, 2).map((b) => Array.from(b.polygon))).toEqual(P.bboxPoly)
      expect(rb.map((b, i) => b.isOverlappingWithAny([...rb.slice(0, i), ...rb.slice(i + 1)]))).toEqual(P.overlapAny)
      P.thicker.forEach((e: any, i: number) => expectBox(rb[i].makeBoxThicker(3), e, `thicker${i}`, true))
      P.taller.forEach((e: any, i: number) => expectBox(rb[i].makeBoxTaller(4), e, `taller${i}`, true))
      P.ellTaller.forEach((e: any, i: number) => expectBox(eb[i].makeBoxTaller(4), e, `ellTaller${i}`, true))
      P.ellThicker.forEach((e: any, i: number) => expectBox(eb[i].makeBoxThicker(3), e, `ellThicker${i}`, false))
    })
  })
})
