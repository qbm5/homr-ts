/**
 * Staff2Score: staff image -> token stream (encoder + greedy decoder).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python sources: homr/transformer/staff2score.py, encoder_inference.py,
 * decoder_inference.py, configs.py.
 */
import type * as OrtNs from 'onnxruntime-common'
import type { GrayImage } from '../pre/types'
import type { TokenTuple } from '../staff/types'
import { decodeAuto, DECODER } from './decoder'
import { runEncoder } from './encoder'

export type Ort = typeof OrtNs

export interface Staff2ScoreSessions {
  encoder: OrtNs.InferenceSession
  decoder: OrtNs.InferenceSession
}

export interface PredictProgress {
  step: number
  maxSteps: number
}

export interface PredictResult {
  tokens: TokenTuple[]
  eos: boolean
  steps: number
  encoderMs: number
  decoderMs: number
}

export interface Staff2Score {
  predict(image: GrayImage, onStep?: (p: PredictProgress) => void): Promise<PredictResult>
}

export function createStaff2Score(
  ort: Ort,
  sessions: Staff2ScoreSessions,
  options: { maxSeqLen?: number; fetchSubset?: boolean; loopChunk?: number } = {}
): Staff2Score {
  const maxSeqLen = options.maxSeqLen ?? DECODER.maxSeqLen
  const fetchSubset = options.fetchSubset ?? true
  return {
    async predict(image, onStep) {
      const t0 = performance.now()
      const context = await runEncoder(ort, sessions.encoder, image)
      const t1 = performance.now()
      try {
        const res = await decodeAuto(ort, sessions.decoder, context, {
          maxSeqLen,
          fetchSubset,
          chunk: options.loopChunk,
          onStep: onStep ? (step, max) => onStep({ step, maxSteps: max }) : undefined,
        })
        return {
          tokens: res.tokens,
          eos: res.eos,
          steps: res.steps,
          encoderMs: t1 - t0,
          decoderMs: performance.now() - t1,
        }
      } finally {
        context.dispose?.()
      }
    },
  }
}
