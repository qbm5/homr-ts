/**
 * homr prepare_staff_image: crop a staff region out of the page, dewarp it,
 * remove black edge contours and centre it on the 1280x256 TrOMR canvas.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/staff_parsing.py (prepare_staff_image, _dewarp_staff).
 */
import type { GrayImage } from '../pre/types'
import { roundHalfEven } from '../pre/types'
import { cvResizeLinear } from './cvResize'
import { dewarpStaffImage, warpImage, type PiecewiseAffine, type WarpTraceEntry } from './dewarp'
import {
  centerImageOnCanvas,
  cropImageAndReturnNewTop,
  getTrOmrCanvasSize,
  removeBlackContoursAtEdges,
} from './imageUtils'
import { calculateRegion, type StaffRegions } from './regions'
import { transformStaff } from './staffModel'
import type { StaffData } from './types'

/** Optional sink for every intermediate of prepareStaffImage (parity tests). */
export interface PrepareTrace {
  region?: number[]
  imageDimensions?: [number, number]
  scalingFactor?: number
  resized?: GrayImage
  regionScaled?: number[]
  regionStep1?: number[]
  topLeft1?: [number, number]
  crop1?: GrayImage
  regionStep2?: number[]
  topLeftScaled?: [number, number]
  transformedStaff?: StaffData
  dewarp?: {
    ok: boolean
    error: string | null
    span: [number, number][][]
    optimal: [number, number][][]
    pa: PiecewiseAffine | null
    warp: WarpTraceEntry[]
  }
  dewarped?: GrayImage
  crop2?: GrayImage
  topLeft2?: [number, number]
  averageUnitSize?: number
  blackContours?: { threshold?: number; rects: [number, number, number, number, string][] }
  blackRemoved?: GrayImage
  canvas?: GrayImage
}

export function prepareStaffImage(
  staff: StaffData,
  image: GrayImage,
  regions: StaffRegions,
  trace?: PrepareTrace,
): { image: GrayImage; staff: StaffData; dewarped: boolean; staffImageWidth: number; staffImageHeight: number } {
  const region = calculateRegion(staff, regions)
  const imageDimensions = getTrOmrCanvasSize(Math.trunc(region[3] - region[1]), Math.trunc(region[2] - region[0]))
  const s = imageDimensions[1] / (region[3] - region[1])
  const resized = cvResizeLinear(image, Math.trunc(image.width * s), Math.trunc(image.height * s))
  const regionScaled = region.map((v) => roundHalfEven(v * s))
  const step1 = [regionScaled[0] - 10, regionScaled[1] - 50, regionScaled[2] + 10, regionScaled[3] + 50]
  const c1 = cropImageAndReturnNewTop(resized, step1[0], step1[1], step1[2], step1[3])
  const tl1 = c1.topLeft
  const step2 = [regionScaled[0] - tl1[0], regionScaled[1] - tl1[1], regionScaled[2] - tl1[0], regionScaled[3] - tl1[1]]
  const topLeftScaled: [number, number] = [tl1[0] / s, tl1[1] / s]
  const transformed = transformStaff(staff, topLeftScaled, s)
  const dw = dewarpStaffImage(c1.image, transformed)
  const warp: WarpTraceEntry[] = []
  const dewarpedImg = dw.pa ? warpImage(dw.pa, c1.image, 1, warp) : c1.image
  const c2 = cropImageAndReturnNewTop(dewarpedImg, step2[0], step2[1], step2[2], step2[3])
  const bc: { threshold?: number; rects: [number, number, number, number, string][] } = { rects: [] }
  const cleaned = removeBlackContoursAtEdges(c2.image, transformed.averageUnitSize, bc)
  const canvas = centerImageOnCanvas(cleaned, imageDimensions)

  if (trace) {
    trace.region = region
    trace.imageDimensions = imageDimensions
    trace.scalingFactor = s
    trace.resized = resized
    trace.regionScaled = regionScaled
    trace.regionStep1 = step1
    trace.topLeft1 = tl1
    trace.crop1 = c1.image
    trace.regionStep2 = step2
    trace.topLeftScaled = topLeftScaled
    trace.transformedStaff = transformed
    trace.dewarp = { ok: dw.pa !== null, error: dw.error, span: dw.span, optimal: dw.optimal, pa: dw.pa, warp }
    trace.dewarped = dewarpedImg
    trace.crop2 = c2.image
    trace.topLeft2 = c2.topLeft
    trace.averageUnitSize = transformed.averageUnitSize
    trace.blackContours = bc
    trace.blackRemoved = cleaned
    trace.canvas = canvas
  }
  return {
    image: canvas,
    staff: transformed,
    dewarped: dw.pa !== null,
    staffImageWidth: c2.image.width,
    staffImageHeight: c2.image.height,
  }
}
