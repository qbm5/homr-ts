/**
 * homr scanPage (src/core/omr/homr/pipeline.ts) with fake ONNX sessions:
 * progress reporting and the mapping of homr's user-facing failures.
 */
import * as ort from 'onnxruntime-common'
import type { InferenceSession } from 'onnxruntime-common'
import { describe, expect, it } from 'vitest'
import { HomrDetectError } from '../src/detect/detect'
import { HomrScanError, mapHomrError, scanPage, type ScanProgress } from '../src/index'
import type { DecodedImage } from '../src/pre/types'

const WIN = 320
const CLASSES = 6

/** Fake segnet: class 0 everywhere, plus an optional notehead (class 2) blob in window 0. */
function fakeSegnet(opts: { notehead: boolean }): { session: InferenceSession; calls: number[] } {
  const calls: number[] = []
  const session = {
    inputNames: ['input'],
    outputNames: ['output'],
    async run(feeds: Record<string, ort.Tensor>) {
      const n = feeds.input.dims[0]
      calls.push(n)
      const plane = WIN * WIN
      const data = new Float32Array(n * CLASSES * plane)
      for (let i = 0; i < n; i++) data.fill(1, i * CLASSES * plane, i * CLASSES * plane + plane) // class 0 wins
      if (opts.notehead && calls.length === 1) {
        // a filled ellipse (a rectangle's simple-chain contour has 4 points, too few for fitEllipse)
        for (let y = 90; y < 112; y++)
          for (let x = 90; x < 122; x++)
            if (((x - 106) / 14) ** 2 + ((y - 101) / 9) ** 2 <= 1) data[2 * plane + y * WIN + x] = 5
      }
      return { output: new ort.Tensor('float32', data, [n, CLASSES, WIN, WIN]) }
    },
  } as unknown as InferenceSession
  return { session, calls }
}

const unused = {
  inputNames: [],
  outputNames: [],
  run: async () => {
    throw new Error('transformer must not run')
  },
} as unknown as InferenceSession

function whitePage(w = 300, h = 400): DecodedImage {
  return { data: new Uint8Array(w * h * 4).fill(255), width: w, height: h, channels: 4 }
}

async function scan(notehead: boolean) {
  const seg = fakeSegnet({ notehead })
  const progress: ScanProgress[] = []
  let err: unknown = null
  try {
    await scanPage(whitePage(), { ort, sessions: { segnet: seg.session, encoder: unused, decoder: unused }, onProgress: (p) => progress.push(p) })
  } catch (e) {
    err = e
  }
  return { err, progress, calls: seg.calls }
}

describe('homr scanPage with fake sessions', () => {
  it('maps "No noteheads found" to HomrScanError(no-noteheads)', async () => {
    const { err, progress, calls } = await scan(false)
    expect(err).toBeInstanceOf(HomrScanError)
    expect((err as HomrScanError).code).toBe('no-noteheads')
    expect((err as HomrScanError).message).toBe('No noteheads found')
    expect((err as Error & { cause?: unknown }).cause).toBeInstanceOf(HomrDetectError)
    expect(calls.length).toBeGreaterThan(0)
    // progress: one fraction, monotonic, phases in pipeline order, stops at detect
    const fr = progress.map((p) => p.fraction)
    expect(fr.every((f, i) => i === 0 || f >= fr[i - 1])).toBe(true)
    expect(fr.every((f) => f >= 0 && f <= 1)).toBe(true)
    const phases = progress.map((p) => p.phase).filter((p, i, a) => i === 0 || a[i - 1] !== p)
    expect(phases).toEqual(['preprocess', 'segnet', 'postprocess', 'detect'])
    expect(progress.filter((p) => p.phase === 'segnet').length).toBeGreaterThanOrEqual(calls.length)
    expect(fr[fr.length - 1]).toBeLessThan(1)
  })

  it('maps "No staffs found" to HomrScanError(no-staffs)', async () => {
    const { err } = await scan(true)
    expect(err).toBeInstanceOf(HomrScanError)
    expect((err as HomrScanError).code).toBe('no-staffs')
    expect((err as HomrScanError).message).toBe('No staffs found')
  })

  it('passes other errors through unchanged', async () => {
    const boom = new Error('segnet exploded')
    const bad = { inputNames: ['input'], outputNames: ['output'], run: async () => Promise.reject(boom) } as unknown as InferenceSession
    await expect(scanPage(whitePage(), { ort, sessions: { segnet: bad, encoder: unused, decoder: unused } })).rejects.toBe(boom)
    expect(mapHomrError(boom)).toBe(boom)
    expect(mapHomrError(new HomrDetectError('something else'))).toBeInstanceOf(HomrDetectError)
  })

  it('honours an aborted signal before any work', async () => {
    const seg = fakeSegnet({ notehead: false })
    const ac = new AbortController()
    ac.abort()
    await expect(
      scanPage(whitePage(), { ort, sessions: { segnet: seg.session, encoder: unused, decoder: unused }, signal: ac.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' })
    expect(seg.calls).toHaveLength(0)
  })
})
