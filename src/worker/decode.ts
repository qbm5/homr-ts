/**
 * Image decode for the homr worker. This exact recipe (no colour conversion,
 * no premultiply, no background fill) is pixel-identical to cv2.imread.
 */
import type { DecodedImage } from '../pre/types'

export interface DecodedPage {
  image: DecodedImage
  width: number
  height: number
  ms: number
}

export async function decodeImage(blob: Blob): Promise<DecodedPage> {
  const t = performance.now()
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
  const width = bitmap.width
  const height = bitmap.height
  const ctx = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })
  if (!ctx) {
    bitmap.close()
    throw new Error('OffscreenCanvas 2d context unavailable')
  }
  ctx.drawImage(bitmap, 0, 0)
  const px = ctx.getImageData(0, 0, width, height)
  bitmap.close()
  return {
    image: { data: px.data, width, height, channels: 4 },
    width,
    height,
    ms: performance.now() - t,
  }
}
