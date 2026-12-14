/**
 * ONNX session creation for the homr worker. segnet + encoder prefer WebGPU;
 * the decoder is always WASM (its ONNX fails on WebGPU, see
 * scripts/homr-spike/RESULTS.md).
 */
import * as ort from 'onnxruntime-web'
import type { HomrModelName, HomrProvider } from './protocol'

export type SessionMap = Record<HomrModelName, ort.InferenceSession>

export async function webgpuAvailable(): Promise<boolean> {
  try {
    const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu
    return !!gpu && (await gpu.requestAdapter()) !== null
  } catch {
    return false
  }
}

export async function createSession(
  model: HomrModelName,
  bytes: Uint8Array,
  useGpu: boolean
): Promise<{ session: ort.InferenceSession; provider: HomrProvider }> {
  const wantGpu = useGpu && model !== 'decoder'
  let gpuError: unknown = null
  if (wantGpu) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      })
      return { session, provider: 'webgpu' }
    } catch (e) {
      gpuError = e
      console.warn(`[homr-worker] WebGPU session for ${model} failed, falling back to WASM`, e)
    }
  }
  try {
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    })
    return { session, provider: 'wasm' }
  } catch (e) {
    throw withFirstInitFailure(e, gpuError)
  }
}

/**
 * onnxruntime-web initialises its wasm module once per worker and caches a
 * failure: after a failed WebGPU attempt (both backends share the same
 * module), the WASM fallback only says "previous call to 'initWasm()'
 * failed", which hides the cause (e.g. the runtime .mjs could not be
 * fetched). Append the first failure's message so the user-visible error and
 * the logs carry the real reason.
 */
export function withFirstInitFailure(wasmError: unknown, gpuError: unknown): unknown {
  if (!gpuError) return wasmError
  const msg = (e: unknown) => (e instanceof Error ? e.message : String(e))
  const wasmMsg = msg(wasmError)
  if (!wasmMsg.includes("previous call to 'initWasm()' failed")) return wasmError
  return new Error(`${wasmMsg} (first failure, on WebGPU: ${msg(gpuError)})`)
}

export function backendLabel(p: Record<HomrModelName, HomrProvider>): string {
  if (p.segnet === 'webgpu' && p.encoder === 'webgpu') return 'homr (browser, WebGPU+WASM)'
  if (p.segnet === 'wasm' && p.encoder === 'wasm' && p.decoder === 'wasm') return 'homr (browser, WASM)'
  const ep = (x: HomrProvider) => (x === 'webgpu' ? 'WebGPU' : 'WASM')
  return `homr (browser, segnet ${ep(p.segnet)}, encoder ${ep(p.encoder)}, decoder ${ep(p.decoder)})`
}
