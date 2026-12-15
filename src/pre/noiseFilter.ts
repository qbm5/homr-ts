/**
 * Noise filtering of segmentation predictions.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/noise_filtering.py.
 *
 * Probed facts (numpy 2.5.2 / cv2 5.0.0 on the dev machine):
 *  - cv2.filter2D on a numpy slice behaves as on an isolated copy: the border
 *    (BORDER_REFLECT_101) is computed WITHIN THE TILE.
 *  - `grid[i,j] = float64` into uint8 truncates toward zero and then WRAPS
 *    mod 256 (300.7 -> 44, 256.0 -> 0, 1000.5 -> 232, -1.5 -> 255). Non-finite
 *    or out-of-int-range values are UB (0 here); sigma is always finite and
 *    >= 0 so only the wrap matters.
 */
import type { BgrImage, GrayImage, InputPredictions, Mask } from './types'

export const IMAGE_NOISE_LIMIT = 50

/** cv2.BORDER_REFLECT_101 index. */
function reflect101(i: number, n: number): number {
  if (n === 1) return 0
  if (i < 0) i = -i
  if (i >= n) i = 2 * (n - 1) - i
  return i
}

/**
 * estimate_noise on a tile (th x tw, row-major, any ints). Sum of |filter2D|
 * with kernel [[1,-2,1],[-2,4,-2],[1,-2,1]] is exact in integers; divided as float64.
 */
export function estimateNoise(tile: Uint8Array, th: number, tw: number): number {
  let sum = 0
  const xm = new Int32Array(tw)
  const xp = new Int32Array(tw)
  for (let x = 0; x < tw; x++) {
    xm[x] = reflect101(x - 1, tw)
    xp[x] = reflect101(x + 1, tw)
  }
  for (let y = 0; y < th; y++) {
    const r0 = reflect101(y - 1, th) * tw
    const r1 = y * tw
    const r2 = reflect101(y + 1, th) * tw
    for (let x = 0; x < tw; x++) {
      const a = xm[x]
      const c = xp[x]
      const v =
        tile[r0 + a] - 2 * tile[r0 + x] + tile[r0 + c] +
        -2 * tile[r1 + a] + 4 * tile[r1 + x] - 2 * tile[r1 + c] +
        tile[r2 + a] - 2 * tile[r2 + x] + tile[r2 + c]
      sum += v < 0 ? -v : v
    }
  }
  return sum / (th * tw)
}

export interface Grid {
  grid: Uint8Array
  rows: number
  cols: number
}

/** create_grid. `gray` is the 0/255 staff image. */
export function createGrid(gray: GrayImage, M: number, N: number): Grid {
  const { width: W, height: H, data } = gray
  const rows = Math.ceil(H / M)
  const cols = Math.ceil(W / N)
  const grid = new Uint8Array(rows * cols)
  let tile = new Uint8Array(M * N)
  for (let i = 0, y1 = 0; y1 < H; i++, y1 += M) {
    const th = Math.min(y1 + M, H) - y1
    for (let j = 0, x1 = 0; x1 < W; j++, x1 += N) {
      const tw = Math.min(x1 + N, W) - x1
      if (tile.length < th * tw) tile = new Uint8Array(th * tw)
      for (let r = 0; r < th; r++) {
        const s = (y1 + r) * W + x1
        tile.set(data.subarray(s, s + tw), r * tw)
      }
      const sigma = estimateNoise(tile, th, tw)
      // numpy float64 -> uint8 store: truncate toward zero, wrap mod 256
      grid[i * cols + j] = ((Math.trunc(sigma) % 256) + 256) % 256
    }
  }
  return { grid, rows, cols }
}

export interface NoiseFilterResult {
  mask: Uint8Array // 0/255
  filtered: number
  total: number
}

/** apply_noise_filter. */
export function applyNoiseFilter(grid: Grid, width: number, height: number, M: number, N: number): NoiseFilterResult {
  const { grid: g, rows, cols } = grid
  const mask = new Uint8Array(width * height)
  let filtered = 0
  let total = 0
  const lim = IMAGE_NOISE_LIMIT
  for (let i = 0, y1 = 0; y1 < height; i++, y1 += M) {
    const y2 = Math.min(y1 + M, height)
    for (let j = 0, x1 = 0; x1 < width; j++, x1 += N) {
      const x2 = Math.min(x1 + N, width)
      const noise = g[i * cols + j]
      const nb =
        (i > 0 && g[(i - 1) * cols + j] > lim) ||
        (j > 0 && g[i * cols + j - 1] > lim) ||
        (i < rows - 1 && g[(i + 1) * cols + j] > lim) ||
        (j < cols - 1 && g[i * cols + j + 1] > lim)
      if (noise > lim && nb) {
        filtered++
      } else {
        for (let y = y1; y < y2; y++) mask.fill(255, y * width + x1, y * width + x2)
      }
      total++
    }
  }
  return { mask, filtered, total }
}

/** handle_filter_results: mask or null (null = skip filtering). */
export function handleFilterResults(filtered: number, total: number, mask: Uint8Array): Uint8Array | null {
  if (filtered / total > 0.5) return null
  if (filtered > 0) return mask
  return null
}

/** create_noise_grid: mask (0/255) or null. */
export function createNoiseMask(staff255: GrayImage): Uint8Array | null {
  const M = Math.floor(staff255.height / 20)
  const N = Math.floor(staff255.width / 20)
  if (M < 1 || N < 1) return null
  const grid = createGrid(staff255, M, N)
  const r = applyNoiseFilter(grid, staff255.width, staff255.height, M, N)
  return handleFilterResults(r.filtered, r.total, r.mask)
}

function andMask1(m: Mask | GrayImage, mask: Uint8Array): GrayImage {
  const d = new Uint8Array(m.data.length)
  for (let i = 0; i < d.length; i++) d[i] = mask[i] ? m.data[i] : 0
  return { data: d, width: m.width, height: m.height }
}

function andMask3(m: BgrImage, mask: Uint8Array): BgrImage {
  const d = new Uint8Array(m.data.length)
  for (let i = 0, s = 0; i < mask.length; i++, s += 3) {
    if (mask[i]) {
      d[s] = m.data[s]
      d[s + 1] = m.data[s + 1]
      d[s + 2] = m.data[s + 2]
    }
  }
  return { data: d, width: m.width, height: m.height }
}

/** filter_predictions: returns the SAME object when no filtering applies. */
export function filterPredictions(pred: InputPredictions): InputPredictions {
  const s = pred.staff
  const staff255: GrayImage = { data: new Uint8Array(s.data.length), width: s.width, height: s.height }
  for (let i = 0; i < s.data.length; i++) staff255.data[i] = (s.data[i] * 255) & 255
  const mask = createNoiseMask(staff255)
  if (mask === null) return pred
  return {
    width: pred.width,
    height: pred.height,
    original: andMask3(pred.original, mask),
    preprocessed: andMask1(pred.preprocessed, mask),
    notehead: andMask1(pred.notehead, mask),
    symbols: andMask1(pred.symbols, mask),
    staff: andMask1(pred.staff, mask),
    clefs_keys: andMask1(pred.clefs_keys, mask),
    stems_rest: andMask1(pred.stems_rest, mask),
  }
}
