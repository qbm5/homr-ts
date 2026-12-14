/** The error surfaced when onnxruntime's wasm init failed earlier (offline scans). */
import { describe, expect, it, vi } from 'vitest'

vi.mock('onnxruntime-web', () => ({}))

import { withFirstInitFailure } from '../src/worker/sessions'

describe('withFirstInitFailure', () => {
  const previous = new Error("no available backend found. ERR: [wasm] Error: previous call to 'initWasm()' failed.")
  const gpu = new Error('no available backend found. ERR: [webgpu] TypeError: Failed to fetch dynamically imported module: /ort/ort-wasm-simd-threaded.jsep.mjs')

  it('appends the first (WebGPU) failure to the masked WASM error', () => {
    const e = withFirstInitFailure(previous, gpu) as Error
    expect(e.message).toContain("previous call to 'initWasm()' failed")
    expect(e.message).toContain('first failure, on WebGPU')
    expect(e.message).toContain('Failed to fetch dynamically imported module')
  })

  it('returns the WASM error unchanged when there was no earlier failure or it is unrelated', () => {
    expect(withFirstInitFailure(previous, null)).toBe(previous)
    const other = new Error('protobuf parsing failed')
    expect(withFirstInitFailure(other, gpu)).toBe(other)
  })
})
