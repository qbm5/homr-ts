// Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
// Symbol-side part of homr/staff_parsing.py (`parse_staffs`) and
// homr/staff_parsing_tromr.py (`predict_best`), homr 0.6.2.
//
// Stage boundary: everything pixel-side stays upstream (stage c) —
// `_ensure_same_number_of_staffs` (drops a first/last system near the image
// edge or breaks systems apart), StaffRegions, dewarping, cropping and the
// transformer itself. What reaches this module is, per voice, the list of
// staffs (one per system, in page order) with the raw `Staff2Score.predict`
// symbols and the staff's `is_grandstaff` flag.

import { EncodedSymbol, removeDuplicatedSymbols, vocabularyByIndex, type SymbolTuple } from './vocabulary'

/** One transformer call: the raw decoder output for one staff + the pixel-side flag it needs. */
export interface StaffPrediction {
  /** `staff.is_grandstaff` of the (dewarped) staff passed to predict_best. */
  isGrandstaff: boolean
  /** `Staff2Score.predict` output: EncodedSymbols, string tuples, or [rhythm, pitch, lift, articulation, position] vocab indices (EOS excluded). */
  symbols: ReadonlyArray<EncodedSymbol | SymbolTuple | readonly [number, number, number, number, number]>
}

/**
 * The plain-data page structure stage (c) must hand over.
 * `voices[v][s]` = staff `v` of system `s` (after `_ensure_same_number_of_staffs`),
 * i.e. exactly the order homr's parse_staffs visits them (voice-major). Staffs
 * skipped by `selected_staff` must be left out by the caller (the sidecar uses -1).
 */
export interface ScorePageInput {
  voices: StaffPrediction[][]
}

/** Decode one token tuple into an EncodedSymbol (the decoder's detokenize step). */
export function toEncodedSymbol(s: StaffPrediction['symbols'][number]): EncodedSymbol {
  if (s instanceof EncodedSymbol) return s
  if (Array.isArray(s)) {
    const v = vocabularyByIndex()
    const [r, p, l, a, pos] = s as readonly number[]
    const tok = (arr: string[], i: number | undefined, head: string): string => {
      const t = i === undefined ? undefined : arr[i]
      if (t === undefined) throw new RangeError(`token index ${i} out of range for ${head}`)
      return t
    }
    return new EncodedSymbol(
      tok(v.rhythm, r, 'rhythm'),
      tok(v.pitch, p, 'pitch'),
      tok(v.lift, l, 'lift'),
      tok(v.articulation, a, 'articulation'),
      tok(v.position, pos, 'position'),
    )
  }
  return EncodedSymbol.fromJSON(s as SymbolTuple)
}

/** predict_best: drop "lower"-position symbols unless the staff is a grand staff. */
export function predictBestFilter(staff: StaffPrediction): EncodedSymbol[] {
  const result = staff.symbols.map(toEncodedSymbol)
  if (staff.isGrandstaff) return result
  return result.filter((r) => r.position !== 'lower')
}

/** parse_staffs, symbol side: per voice, concatenate staffs with "newline" markers, skip empty staffs, clean up. */
export function parseStaffs(page: ScorePageInput): EncodedSymbol[][] {
  const voices: EncodedSymbol[][] = []
  for (const staffsForVoice of page.voices) {
    const resultForVoice: EncodedSymbol[] = []
    for (const staff of staffsForVoice) {
      const resultStaff = predictBestFilter(staff)
      if (resultStaff.length === 0) continue // "Skipping empty staff"
      resultStaff.push(new EncodedSymbol('newline'))
      resultForVoice.push(...resultStaff)
    }
    voices.push(removeDuplicatedSymbols(resultForVoice))
  }
  return voices
}
