/**
 * Image helpers of homr's stage (c): crop, TrOMR canvas sizing and placement,
 * black-edge-contour removal.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/image_utils.py, homr/staff_parsing.py
 * (get_tr_omr_canvas_size, center_image_on_canvas,
 * remove_black_contours_at_edges_of_image).
 */
import type { GrayImage } from '../pre/types'
import { roundHalfEven } from '../pre/types'
import { cvContourBoundingRects } from './cvContours'
import { cvResizeLinear } from './cvResize'

/** transformer config: max_height / max_width */
export const TR_OMR_MAX_HEIGHT = 256
export const TR_OMR_MAX_WIDTH = 1280

function limit(v: number, size: number): number {
  return Math.max(0, Math.min(size - 1, roundHalfEven(v)))
}

/**
 * image_utils.crop_image_and_return_new_top. Quirk kept: the limit is size-1, so
 * the last column/row can never be part of a crop. Returns a copy.
 */
export function cropImageAndReturnNewTop(
  img: GrayImage,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
): { image: GrayImage; topLeft: [number, number] } {
  const xa = limit(Math.min(x1, x2), img.width)
  const ya = limit(Math.min(y1, y2), img.height)
  const xb = limit(Math.max(x1, x2), img.width)
  const yb = limit(Math.max(y1, y2), img.height)
  const w = Math.max(0, xb - xa)
  const h = Math.max(0, yb - ya)
  const data = new Uint8Array(w * h)
  if (w > 0 && h > 0) {
    for (let y = 0; y < h; y++) {
      const s = (ya + y) * img.width + xa
      data.set(img.data.subarray(s, s + w), y * w)
    }
  }
  return { image: { data, width: w, height: h }, topLeft: [xa, ya] }
}

/** get_tr_omr_canvas_size (margins 0) -> [newWidth, newHeight]. */
export function getTrOmrCanvasSize(height: number, width: number): [number, number] {
  const ratio = TR_OMR_MAX_HEIGHT / TR_OMR_MAX_WIDTH
  if (width === 0) throw new Error('ZeroDivisionError: division by zero')
  if (height / width > ratio) {
    return [Math.trunc((width / height) * TR_OMR_MAX_HEIGHT), TR_OMR_MAX_HEIGHT]
  }
  return [TR_OMR_MAX_WIDTH, Math.trunc((height / width) * TR_OMR_MAX_WIDTH)]
}

/** center_image_on_canvas, grayscale branch. */
export function centerImageOnCanvas(img: GrayImage, canvasSize: readonly [number, number]): GrayImage {
  const resized = cvResizeLinear(img, canvasSize[0], canvasSize[1])
  const out = new Uint8Array(TR_OMR_MAX_WIDTH * TR_OMR_MAX_HEIGHT).fill(255)
  const yOffset = Math.floor((TR_OMR_MAX_HEIGHT - resized.height) / 2)
  if (yOffset < 0 || yOffset + resized.height > TR_OMR_MAX_HEIGHT || resized.width > TR_OMR_MAX_WIDTH) {
    throw new Error('centerImageOnCanvas: resized image does not fit the canvas')
  }
  for (let y = 0; y < resized.height; y++) {
    out.set(resized.data.subarray(y * resized.width, (y + 1) * resized.width), (yOffset + y) * TR_OMR_MAX_WIDTH)
  }
  return { data: out, width: TR_OMR_MAX_WIDTH, height: TR_OMR_MAX_HEIGHT }
}

/**
 * remove_black_contours_at_edges_of_image. homr mutates in place; this returns the
 * modified copy. The mean of the 0/255 slice is an exact integer sum / count, so
 * summation order cannot matter.
 */
export function removeBlackContoursAtEdges(
  gray: GrayImage,
  unitSize: number,
  trace?: { threshold?: number; rects?: [number, number, number, number, string][] },
): GrayImage {
  const { width: W, height: H } = gray
  const out = new Uint8Array(gray.data)
  const thresh = new Uint8Array(W * H)
  for (let i = 0; i < thresh.length; i++) thresh[i] = gray.data[i] > 97 ? 0 : 255
  const rects = cvContourBoundingRects({ data: thresh, width: W, height: H })
  const threshold = 2 * unitSize
  if (trace) trace.threshold = threshold
  for (const r of rects) {
    const { x, y, width: w, height: h } = r
    let status = 'cleared'
    if (w < threshold || h < threshold) status = 'small'
    else if (!(x === 0 || y === 0 || x + w === W || y + h === H)) status = 'notEdge'
    else {
      let sum = 0
      for (let yy = y; yy < y + h; yy++) {
        const o = yy * W
        for (let xx = x; xx < x + w; xx++) sum += thresh[o + xx]
      }
      if (sum / (w * h) < 127) status = 'dark'
    }
    if (trace?.rects) trace.rects.push([x, y, w, h, status])
    if (status === 'cleared') {
      for (let yy = y; yy < y + h; yy++) out.fill(255, yy * W + x, yy * W + x + w)
    }
  }
  return { data: out, width: W, height: H }
}
