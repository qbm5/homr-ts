// Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
// Python sources: homr/transformer/staff2score.py, encoder_inference.py, decoder_inference.py.
// Public entry of the staff transformer (encoder + greedy decoder) with injected ort + sessions.
export { createStaff2Score } from './staff2score'
export type { Ort, Staff2ScoreSessions, PredictProgress, PredictResult, Staff2Score } from './staff2score'
export { decodeGreedy, decodeLoop, decodeAuto, isLoopDecoder, argmaxLast, DECODER, FETCH_SUBSET, HEAD_OUTPUTS, LOOP_CHUNK } from './decoder'
export type { DecodeOptions, DecodeResult, LoopDecodeOptions } from './decoder'
export { convertToArray, encoderInput, runEncoder } from './encoder'
