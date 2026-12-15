/**
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/color_adjust.py (apply_clahe).
 * Reproduces OpenCV 5.0.0 cv2.createCLAHE(clipLimit, tileGridSize).apply()
 * on 8-bit single-channel images bit-exactly (float32 arithmetic emulated
 * with Math.fround after every operation).
 */
import { bgrToGray, roundHalfEven, type BgrImage, type GrayImage } from './types'

const f = Math.fround

function reflect101(p: number, len: number): number {
  if (len === 1) return 0
  for (;;) {
    if (p < 0) p = -p
    else if (p >= len) p = 2 * len - p - 2
    else return p
  }
}

function satU8(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v
}

export function claheOpenCV(src: GrayImage, clipLimit = 1.0, tilesX = 8, tilesY = 8): GrayImage {
  const { width: w, height: h } = src
  const histSize = 256

  let ext = src.data
  let extW = w
  let extH = h
  if (!(w % tilesX === 0 && h % tilesY === 0)) {
    const bottom = tilesY - (h % tilesY)
    const right = tilesX - (w % tilesX)
    extW = w + right
    extH = h + bottom
    ext = new Uint8Array(extW * extH)
    const xmap = new Int32Array(extW)
    for (let x = 0; x < extW; x++) xmap[x] = reflect101(x, w)
    for (let y = 0; y < extH; y++) {
      const sy = reflect101(y, h) * w
      const d = y * extW
      for (let x = 0; x < extW; x++) ext[d + x] = src.data[sy + xmap[x]]
    }
  }

  const tw = extW / tilesX
  const th = extH / tilesY
  const total = tw * th
  const lutScale = f(255 / total)
  let clip = 0
  if (clipLimit > 0) {
    clip = Math.trunc((clipLimit * total) / histSize)
    if (clip < 1) clip = 1
  }

  const lut = new Uint8Array(tilesX * tilesY * histSize)
  const hist = new Int32Array(histSize)
  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      hist.fill(0)
      for (let y = 0; y < th; y++) {
        let p = (ty * th + y) * extW + tx * tw
        for (let x = 0; x < tw; x++) hist[ext[p++]]++
      }
      if (clip > 0) {
        let clipped = 0
        for (let i = 0; i < histSize; i++) {
          if (hist[i] > clip) {
            clipped += hist[i] - clip
            hist[i] = clip
          }
        }
        const redist = Math.floor(clipped / histSize)
        let residual = clipped - redist * histSize
        for (let i = 0; i < histSize; i++) hist[i] += redist
        if (residual !== 0) {
          const step = Math.max(Math.floor(histSize / residual), 1)
          for (let i = 0; i < histSize && residual > 0; i += step, residual--) hist[i]++
        }
      }
      const base = (ty * tilesX + tx) * histSize
      let sum = 0
      for (let i = 0; i < histSize; i++) {
        sum += hist[i]
        lut[base + i] = satU8(roundHalfEven(f(f(sum) * lutScale)))
      }
    }
  }

  const invTw = f(1 / tw)
  const invTh = f(1 / th)
  const tx1A = new Int32Array(w)
  const tx2A = new Int32Array(w)
  const xaA = new Float32Array(w)
  const xa1A = new Float32Array(w)
  for (let x = 0; x < w; x++) {
    const txf = f(f(x * invTw) - 0.5)
    const t1 = Math.floor(txf)
    const xa = f(txf - t1)
    tx1A[x] = Math.max(t1, 0)
    tx2A[x] = Math.min(t1 + 1, tilesX - 1)
    xaA[x] = xa
    xa1A[x] = f(1 - xa)
  }

  const out = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    const tyf = f(f(y * invTh) - 0.5)
    const t1 = Math.floor(tyf)
    const ya = f(tyf - t1)
    const ya1 = f(1 - ya)
    const r1 = Math.max(t1, 0) * tilesX
    const r2 = Math.min(t1 + 1, tilesY - 1) * tilesX
    const row = y * w
    for (let x = 0; x < w; x++) {
      const v = src.data[row + x]
      const xa = xaA[x]
      const xa1 = xa1A[x]
      const a = lut[(r1 + tx1A[x]) * histSize + v]
      const b = lut[(r1 + tx2A[x]) * histSize + v]
      const c = lut[(r2 + tx1A[x]) * histSize + v]
      const d = lut[(r2 + tx2A[x]) * histSize + v]
      const res = f(
        f(f(f(a * xa1) + f(b * xa)) * ya1) + f(f(f(c * xa1) + f(d * xa)) * ya),
      )
      out[row + x] = satU8(roundHalfEven(res))
    }
  }
  return { data: out, width: w, height: h }
}

/** homr apply_clahe: BGR -> gray, then CLAHE (clip 1.0, 8x8 tiles). */
export function applyClahe(img: BgrImage): GrayImage {
  return claheOpenCV(bgrToGray(img), 1.0, 8, 8)
}
