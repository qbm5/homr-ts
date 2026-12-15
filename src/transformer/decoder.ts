/**
 * Greedy autoregressive decoder of homr's Staff2Score.
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/transformer/decoder_inference.py (ScoreDecoder.generate),
 * homr/transformer/configs.py (max_seq_len, bos/eos/nonote tokens).
 */
import type * as OrtNs from 'onnxruntime-common'
import type { TokenTuple } from '../staff/types'

export type Ort = typeof OrtNs

export const DECODER = {
  maxSeqLen: 608,
  bos: 1,
  eos: 2,
  nonote: 0,
  cacheTensors: 32, // decoder_depth (8) * 4
  heads: 8,
  headDim: 64, // decoder_dim 512 / heads 8
} as const

/** Head output names in token order [rhythm, pitch, lift, articulation, position]. */
export const HEAD_OUTPUTS = ['out_rhythms', 'out_pitchs', 'out_lifts', 'out_articulations', 'out_positions'] as const

const cacheInNames = Array.from({ length: DECODER.cacheTensors }, (_, i) => `cache_in${i}`)
const cacheOutNames = Array.from({ length: DECODER.cacheTensors }, (_, i) => `cache_out${i}`)

/** Output names requested when `fetchSubset` is on (everything except 'attention'). */
export const FETCH_SUBSET: readonly string[] = [...HEAD_OUTPUTS, ...cacheOutNames]

/**
 * numpy argmax over the last `size` entries of `data`: first maximum wins, and
 * the first NaN counts as the maximum.
 */
export function argmaxLast(data: ArrayLike<number>, size: number): number {
  const off = data.length - size
  let best = 0
  let bestV = data[off]
  if (Number.isNaN(bestV)) return 0
  for (let i = 1; i < size; i++) {
    const v = data[off + i]
    if (Number.isNaN(v)) return i
    if (v > bestV) {
      bestV = v
      best = i
    }
  }
  return best
}

export interface DecodeOptions {
  maxSeqLen?: number
  /** Request only head + cache outputs (skip 'attention'). Default true. */
  fetchSubset?: boolean
  onStep?: (step: number, maxSteps: number) => void
}

export interface DecodeResult {
  /** Non-EOS steps. */
  tokens: TokenTuple[]
  eos: boolean
  /** Decoder runs incl. the EOS step. */
  steps: number
}

function int64(ort: Ort, values: number[], dims: number[]): OrtNs.Tensor {
  return new ort.Tensor('int64', BigInt64Array.from(values.map((v) => BigInt(v))), dims)
}

/** True when `session` is the derived Loop decoder (`decoder_loop.onnx`, see `decodeLoop`). */
export function isLoopDecoder(session: OrtNs.InferenceSession): boolean {
  return (session.inputNames as readonly string[] | undefined)?.includes('max_steps') ?? false
}

/** Greedy decode with the original one-step model, or with the Loop model when `session` is one. */
export function decodeAuto(
  ort: Ort,
  session: OrtNs.InferenceSession,
  context: OrtNs.Tensor,
  opts: LoopDecodeOptions = {}
): Promise<DecodeResult> {
  return isLoopDecoder(session) ? decodeLoop(ort, session, context, opts) : decodeGreedy(ort, session, context, opts)
}

export interface LoopDecodeOptions extends DecodeOptions {
  /**
   * Decoder steps per session.run of the Loop model. The KV cache crosses the
   * JS boundary once per chunk instead of once per step; smaller chunks give
   * finer onStep progress (and abort points). Default `LOOP_CHUNK`.
   */
  chunk?: number
}

/** Default steps per Loop run (see scripts/homr-port/P1B_RESULTS.md). */
export const LOOP_CHUNK = 64

const loopCacheInNames = Array.from({ length: DECODER.cacheTensors }, (_, i) => `in_cache${i}`)
const loopCacheOutNames = Array.from({ length: DECODER.cacheTensors }, (_, i) => `final_cache${i}`)

/**
 * homr ScoreDecoder.generate on `decoder_loop.onnx` (sidecar/tools/optimize_homr_decoder.py):
 * the unchanged decoder graph inside an ONNX Loop that runs up to `chunk` steps
 * per session.run, with argmax and the EOS test in the graph. Same tokens as
 * `decodeGreedy` (checked by scripts/homr-port/staff-check.ts).
 */
export async function decodeLoop(
  ort: Ort,
  session: OrtNs.InferenceSession,
  context: OrtNs.Tensor,
  opts: LoopDecodeOptions = {}
): Promise<DecodeResult> {
  const maxSeqLen = opts.maxSeqLen ?? DECODER.maxSeqLen
  const chunk = Math.max(1, Math.floor(opts.chunk ?? LOOP_CHUNK))
  const [b, , dim] = context.dims as number[]
  const contextReduced = new ort.Tensor('float32', (context.data as Float32Array).slice(0, b * dim), [b, 1, dim])

  let cache: OrtNs.Tensor[] = []
  for (let i = 0; i < DECODER.cacheTensors; i++) {
    cache.push(new ort.Tensor('float32', new Float32Array(0), [1, DECODER.heads, 0, DECODER.headDim]))
  }
  let x: TokenTuple = [DECODER.bos, DECODER.nonote, DECODER.nonote, DECODER.nonote, DECODER.nonote]
  const tokens: TokenTuple[] = []
  let eos = false
  let steps = 0

  try {
    while (steps < maxSeqLen && !eos) {
      const m = Math.min(chunk, maxSeqLen - steps)
      const last = steps + m >= maxSeqLen // no continuation possible: skip fetching the caches
      const small: OrtNs.Tensor[] = [
        int64(ort, [x[0]], [1, 1]),
        int64(ort, [x[1]], [1, 1]),
        int64(ort, [x[2]], [1, 1]),
        int64(ort, [x[3]], [1, 1]),
        int64(ort, [steps], [1]),
        int64(ort, [m], []),
      ]
      const feeds: Record<string, OrtNs.Tensor> = {
        in_rhythms: small[0],
        in_pitchs: small[1],
        in_lifts: small[2],
        in_articulations: small[3],
        in_context: steps === 0 ? context : contextReduced,
        start_step: small[4],
        max_steps: small[5],
      }
      for (let i = 0; i < DECODER.cacheTensors; i++) feeds[loopCacheInNames[i]] = cache[i]
      const fetches = last ? ['tokens'] : ['tokens', ...loopCacheOutNames]
      const out = await session.run(feeds, fetches)

      const rows = out.tokens.data as BigInt64Array
      const n = (out.tokens.dims as readonly number[])[0]
      for (let r = 0; r < n; r++) {
        const o = r * 5
        const tok = [Number(rows[o]), Number(rows[o + 1]), Number(rows[o + 2]), Number(rows[o + 3]), Number(rows[o + 4])] as TokenTuple
        steps++
        if (tok[0] === DECODER.eos) {
          eos = true
          break
        }
        tokens.push(tok)
        x = tok
      }
      for (const t of small) t.dispose?.()
      out.tokens.dispose?.()
      for (const c of cache) c.dispose?.()
      cache = last ? [] : loopCacheOutNames.map((name) => out[name]).filter((t) => t !== undefined)
      if (!eos && n < m) throw new Error(`decoder loop stopped after ${n} of ${m} steps without EOS`)
      if (!eos && !last && cache.length !== DECODER.cacheTensors) throw new Error('decoder loop returned no KV cache')
      opts.onStep?.(steps, maxSeqLen)
    }
  } finally {
    for (const c of cache) c.dispose?.()
    contextReduced.dispose?.()
  }
  return { tokens, eos, steps }
}

/** homr ScoreDecoder.generate. `context` is the encoder output [1, S, dim] (float32, CPU). */
export async function decodeGreedy(
  ort: Ort,
  session: OrtNs.InferenceSession,
  context: OrtNs.Tensor,
  opts: DecodeOptions = {}
): Promise<DecodeResult> {
  const maxSeqLen = opts.maxSeqLen ?? DECODER.maxSeqLen
  const fetches = (opts.fetchSubset ?? true) ? FETCH_SUBSET : undefined
  const [b, , dim] = context.dims as number[]
  const contextReduced = new ort.Tensor('float32', (context.data as Float32Array).slice(0, b * dim), [b, 1, dim])

  let cache: OrtNs.Tensor[] = []
  for (let i = 0; i < DECODER.cacheTensors; i++) {
    cache.push(new ort.Tensor('float32', new Float32Array(0), [1, DECODER.heads, 0, DECODER.headDim]))
  }

  let x: TokenTuple = [DECODER.bos, DECODER.nonote, DECODER.nonote, DECODER.nonote, DECODER.nonote]
  const tokens: TokenTuple[] = []
  let eos = false
  let steps = 0

  try {
    for (let step = 0; step < maxSeqLen; step++) {
      const small: OrtNs.Tensor[] = [
        int64(ort, [x[0]], [1, 1]),
        int64(ort, [x[1]], [1, 1]),
        int64(ort, [x[2]], [1, 1]),
        int64(ort, [x[3]], [1, 1]),
        int64(ort, [step], [1]),
      ]
      const feeds: Record<string, OrtNs.Tensor> = {
        rhythms: small[0],
        pitchs: small[1],
        lifts: small[2],
        articulations: small[3],
        context: step === 0 ? context : contextReduced,
        cache_len: small[4],
      }
      for (let i = 0; i < DECODER.cacheTensors; i++) feeds[cacheInNames[i]] = cache[i]

      const out = fetches ? await session.run(feeds, fetches as string[]) : await session.run(feeds)
      steps++

      const tok = HEAD_OUTPUTS.map((name) => {
        const t = out[name]
        const dims = t.dims as readonly number[]
        return argmaxLast(t.data as Float32Array, dims[dims.length - 1])
      }) as TokenTuple

      for (const t of small) t.dispose?.()
      for (const c of cache) c.dispose?.()
      cache = cacheOutNames.map((n) => out[n])
      for (const name of HEAD_OUTPUTS) out[name].dispose?.()
      out.attention?.dispose?.()
      opts.onStep?.(step + 1, maxSeqLen)

      if (tok[0] === DECODER.eos) {
        eos = true
        break
      }
      tokens.push(tok)
      x = tok // homr feeds back rhythm, pitch, lift, articulation (position is ignored by the model input)
    }
  } finally {
    for (const c of cache) c.dispose?.()
    contextReduced.dispose?.()
  }
  return { tokens, eos, steps }
}
