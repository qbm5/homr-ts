// Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
// Port of homr/transformer/vocabulary.py (homr 0.6.2): the five decoder
// vocabularies (built in code, index-for-index identical to Python's),
// EncodedSymbol with its duration/tuplet/articulation helpers, and the
// symbol clean-up passes (remove_duplicated_symbols, sort_token_chords).
// Python's eprint() diagnostics are dropped; behaviour is otherwise unchanged,
// including homr's quirks (noted inline).

import { Fraction } from './fraction'

export const NONOTE = '.'
export const EMPTY = '_' // used for decorations on note, if there is no decoration

export type Vocab = Map<string, number>

function buildDict(tokens: Iterable<string>): Vocab {
  const result: Vocab = new Map()
  let i = 0
  for (const t of tokens) {
    if (result.has(t)) throw new Error('Duplicated entry for ' + t)
    if (!t.trim()) throw new Error('Tokens must not be a whitespace, this makes parsing easier')
    if (t.trim() !== t) throw new Error('Tokens must not contain a whitespace, this makes parsing easier')
    if (t.includes('&')) throw new Error('& is reserved as alternatives for chords')
    result.set(t, i)
    i++
  }
  return result
}

function range(start: number, stop: number): number[] {
  const out: number[] = []
  for (let i = start; i < stop; i++) out.push(i)
  return out
}

export function buildRhythm(): Vocab {
  const rhythm: string[] = []
  // sequence symbols
  rhythm.push('PAD', 'BOS', 'EOS')
  rhythm.push('chord')
  // bar lines
  rhythm.push('barline', 'doublebarline', 'bolddoublebarline')
  rhythm.push('repeatStart', 'repeatEnd', 'repeatEndStart')
  rhythm.push('voltaStart', 'voltaStop', 'voltaDiscontinue')
  // clefs
  rhythm.push(...range(3, 6).map((c) => `clef_F${c}`))
  rhythm.push(...range(1, 6).map((c) => `clef_C${c}`))
  rhythm.push(...range(1, 3).map((c) => `clef_G${c}`))
  // signatures
  rhythm.push(...range(-7, 8).map((c) => `keySignature_${c}`))
  rhythm.push(...[1, 2, 3, 4, 6, 8, 12, 16, 32, 48].map((c) => `timeSignature/${c}`))
  // rhythm, kern durations (https://www.humdrum.org/rep/kern/)
  rhythm.push(...range(2, 11).map((c) => `rest_${c}m`)) // multirests
  const kernBaseDurations = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 128]
  const dots = ['', '.', '..']
  const grace = ['', 'G']
  // itertools.product(kern_base_durations, grace, dots): last iterable varies fastest
  const kernValues: string[] = []
  for (const d of kernBaseDurations) for (const g of grace) for (const dot of dots) kernValues.push(`${d}${g}${dot}`)
  // Durations coming from tuplets
  const irregularDurations = [7, 11, 13, 18, 20, 21, 22, 24, 26, 28, 30, 34, 36, 40, 48, 56, 96]
  rhythm.push(...kernValues.map((d) => `note_${d}`))
  rhythm.push(...irregularDurations.map((d) => `note_${d}`))
  rhythm.push(...kernValues.map((d) => `rest_${d}`))
  rhythm.push(...irregularDurations.map((d) => `rest_${d}`))
  // Note relations
  rhythm.push('tieSlur')
  return buildDict(rhythm)
}

export function buildLift(): Vocab {
  return buildDict([NONOTE, EMPTY, '#', '##', 'N', 'b', 'bb'])
}

/** The staff position, applies to notes, rests and clefs */
export function buildPosition(): Vocab {
  return buildDict([NONOTE, 'upper', 'lower'])
}

const ARTICULATIONS_LIEDER = [
  'accent', 'accent_arpeggiate', 'accent_arpeggiate_fermata', 'accent_arpeggiate_slurStart',
  'accent_arpeggiate_slurStart_staccato', 'accent_arpeggiate_slurStop', 'accent_arpeggiate_slurStop_staccato',
  'accent_arpeggiate_staccato', 'accent_breathMark', 'accent_breathMark_fermata', 'accent_breathMark_slurStart',
  'accent_breathMark_slurStop', 'accent_fermata', 'accent_fermata_slurStart', 'accent_fermata_slurStart_trill',
  'accent_fermata_slurStop', 'accent_slurStart', 'accent_slurStart_slurStop', 'accent_slurStart_slurStop_tenuto',
  'accent_slurStart_slurStop_trill', 'accent_slurStart_staccato', 'accent_slurStart_tenuto',
  'accent_slurStart_tieStart', 'accent_slurStart_tieStop', 'accent_slurStart_tremolo', 'accent_slurStart_trill',
  'accent_slurStop', 'accent_slurStop_staccato', 'accent_slurStop_tenuto', 'accent_slurStop_tieStart',
  'accent_slurStop_tremolo', 'accent_slurStop_trill', 'accent_staccatissimo', 'accent_staccato',
  'accent_staccato_tenuto', 'accent_tenuto', 'accent_tieStart', 'accent_tieStart_trill', 'accent_tieStop',
  'accent_tremolo', 'accent_trill', 'arpeggiate', 'arpeggiate_fermata', 'arpeggiate_fermata_slurStart',
  'arpeggiate_fermata_slurStop', 'arpeggiate_slurStart', 'arpeggiate_slurStart_slurStop',
  'arpeggiate_slurStart_staccatissimo', 'arpeggiate_slurStart_staccato', 'arpeggiate_slurStart_staccato_tenuto',
  'arpeggiate_slurStart_tenuto', 'arpeggiate_slurStart_tremolo', 'arpeggiate_slurStop',
  'arpeggiate_slurStop_staccatissimo', 'arpeggiate_slurStop_staccato', 'arpeggiate_slurStop_tenuto',
  'arpeggiate_staccatissimo', 'arpeggiate_staccato', 'arpeggiate_tenuto', 'arpeggiate_tremolo', 'arpeggiate_trill',
  'breathMark', 'breathMark_fermata', 'breathMark_fermata_slurStop', 'breathMark_fermata_tenuto',
  'breathMark_slurStart', 'breathMark_slurStart_trill', 'breathMark_slurStop', 'breathMark_slurStop_staccato',
  'breathMark_slurStop_trill', 'breathMark_staccato', 'breathMark_staccato_tenuto', 'breathMark_tenuto',
  'breathMark_tremolo', 'fermata', 'fermata_slurStart', 'fermata_slurStart_slurStop', 'fermata_slurStart_trill',
  'fermata_slurStop', 'fermata_slurStop_staccato', 'fermata_slurStop_tenuto', 'fermata_slurStop_tremolo',
  'fermata_slurStop_trill', 'fermata_slurStop_turn', 'fermata_staccato', 'fermata_tenuto',
  'fermata_tieStart_tieStop', 'fermata_tieStop', 'fermata_tremolo', 'fermata_trill', 'slurStart',
  'slurStart_slurStop', 'slurStart_slurStop_staccato', 'slurStart_slurStop_staccato_tenuto',
  'slurStart_slurStop_tenuto', 'slurStart_slurStop_tieStart_tieStop', 'slurStart_slurStop_tremolo',
  'slurStart_slurStop_trill', 'slurStart_slurStop_turn', 'slurStart_staccatissimo', 'slurStart_staccato',
  'slurStart_staccato_tenuto', 'slurStart_staccato_tieStop', 'slurStart_tenuto', 'slurStart_tenuto_tieStart',
  'slurStart_tenuto_trill', 'slurStart_tieStart', 'slurStart_tieStart_tieStop', 'slurStart_tieStop',
  'slurStart_tieStop_trill', 'slurStart_tremolo', 'slurStart_trill', 'slurStart_turn', 'slurStop',
  'slurStop_staccatissimo', 'slurStop_staccato', 'slurStop_staccato_tenuto', 'slurStop_tenuto',
  'slurStop_tieStart', 'slurStop_tieStart_tieStop', 'slurStop_tieStop', 'slurStop_tremolo', 'slurStop_trill',
  'slurStop_turn', 'staccatissimo', 'staccato', 'staccato_tenuto', 'staccato_tieStart', 'staccato_tieStop',
  'staccato_tremolo', 'staccato_trill', 'staccato_turn', 'tenuto', 'tieStart', 'tieStart_tieStop',
  'tieStart_tieStop_trill', 'tieStart_trill', 'tieStop', 'tieStop_trill', 'tremolo', 'trill', 'turn',
]

export function buildArticulation(): Vocab {
  return buildDict([NONOTE, EMPTY, ...ARTICULATIONS_LIEDER])
}

export function buildPitch(): Vocab {
  const noteNames = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
  const forward: string[] = []
  // itertools.product(octave, note_names) -> f"{n}{octave}", then reversed
  for (let octave = 0; octave < 10; octave++) for (const n of noteNames) forward.push(`${n}${octave}`)
  return buildDict([NONOTE, EMPTY, ...forward.reverse()])
}

export function hasRhythmSymbolAPosition(rhythm: string): boolean {
  return rhythm.startsWith('note') || rhythm.startsWith('rest') || rhythm.startsWith('clef')
}

export const HEADS = ['rhythm', 'pitch', 'lift', 'articulation', 'position'] as const
export type Head = (typeof HEADS)[number]

export class Vocabulary {
  readonly rhythm = buildRhythm()
  readonly lift = buildLift()
  readonly articulation = buildArticulation()
  readonly pitch = buildPitch()
  readonly position = buildPosition()

  /** head -> tokens by index (the inverse vocab the decoder uses to detokenize). */
  byIndex(): Record<Head, string[]> {
    const inv = (v: Vocab): string[] => {
      const out: string[] = new Array(v.size)
      for (const [t, i] of v) out[i] = t
      return out
    }
    return {
      rhythm: inv(this.rhythm),
      pitch: inv(this.pitch),
      lift: inv(this.lift),
      articulation: inv(this.articulation),
      position: inv(this.position),
    }
  }
}

let cachedByIndex: Record<Head, string[]> | null = null
/** Shared inverse vocabularies (built once). */
export function vocabularyByIndex(): Record<Head, string[]> {
  if (!cachedByIndex) cachedByIndex = new Vocabulary().byIndex()
  return cachedByIndex
}

export class SymbolDuration {
  readonly baseDuration: Fraction
  readonly dots: number
  readonly actualNotes: number
  readonly normalNotes: number
  readonly fraction: Fraction
  readonly kern: number

  constructor(baseDuration: Fraction, dots: number, actualNotes: number, normalNotes: number, kern: number) {
    this.baseDuration = baseDuration
    this.dots = dots
    const actionNormal = new Fraction(actualNotes, normalNotes)
    this.actualNotes = actionNormal.num
    this.normalNotes = actionNormal.den
    this.fraction = this.toFraction()
    this.kern = kern
  }

  /** Final duration relative to a whole note. */
  private toFraction(): Fraction {
    let dur = this.baseDuration
    // Apply dots
    let add = dur.div(2)
    for (let i = 0; i < this.dots; i++) {
      dur = dur.add(add)
      add = add.div(2)
    }
    // Apply tuplet scaling
    if (this.actualNotes !== this.normalNotes) dur = dur.mul(new Fraction(this.normalNotes, this.actualNotes))
    return dur
  }
}

/** Return the next power of two <= n. */
export function priorPowerOfTwo(n: number): number {
  if (n < 1) return 1 // This produces wrong rhythms, but at least it produces something
  // 1 << (n.bit_length() - 1), without 32-bit overflow
  let p = 1
  while (p * 2 <= n) p *= 2
  return p
}

function isDigit(c: string): boolean {
  return c >= '0' && c <= '9'
}

/** Parse a Humdrum **kern duration string into a SymbolDuration. */
export function kernToSymbolDuration(kern: string): SymbolDuration {
  // homr quirk: `if kern.endswith("m"): SymbolDuration(...)` has no `return`,
  // so multirests ("2m") fall through and parse as their numeric prefix.
  let i = 0
  while (i < kern.length && isDigit(kern[i]!)) i++
  const baseStr = kern.slice(0, i)
  const rest = kern.slice(i)

  const base = baseStr ? parseInt(baseStr, 10) : 4 // default quarter
  const dots = rest.split('.').length - 1

  if (kern.includes('G')) return new SymbolDuration(new Fraction(0), dots, 1, 1, base) // Grace note
  if (base === 0) return new SymbolDuration(new Fraction(1), dots, 1, 1, base) // Whole measure rest

  if ((base & (base - 1)) === 0) {
    // power of two: a normal note
    return new SymbolDuration(new Fraction(1, base), dots, 1, 1, base)
  }
  // Tuplet case
  const normalNotes = priorPowerOfTwo(base)
  return new SymbolDuration(new Fraction(1, normalNotes), dots, base, normalNotes, normalNotes)
}

const TUPLET_RE = /^(note|rest)_(\d+)(.*)/

/** A musical symbol split into the different decoder branches. */
export class EncodedSymbol {
  rhythm: string
  pitch: string
  lift: string
  articulation: string
  position: string
  private durationCache: SymbolDuration | null = null

  constructor(rhythm: string, pitch = NONOTE, lift = NONOTE, articulation = NONOTE, position = NONOTE) {
    this.rhythm = rhythm
    this.pitch = pitch
    this.lift = lift
    this.articulation = articulation
    this.position = position
  }

  /** Python copy.copy(self) */
  clone(): EncodedSymbol {
    const c = new EncodedSymbol(this.rhythm, this.pitch, this.lift, this.articulation, this.position)
    c.durationCache = this.durationCache
    return c
  }

  isControlSymbol(): boolean {
    return this.rhythm === 'BOS' || this.rhythm === 'EOS' || this.rhythm === 'PAD'
  }

  isTuplet(): boolean {
    return this.removeTuplet().rhythm !== this.rhythm
  }

  removeTuplet(): EncodedSymbol {
    // Python re.match anchors at the start only; (.*) stops at a newline in both engines.
    const match = TUPLET_RE.exec(this.rhythm)
    if (!match) return this
    let duration = parseInt(match[2]!, 10)
    if (duration % 3 === 0) duration = Math.floor(duration / 3) * 2
    else if (duration % 5 === 0) duration = Math.floor(duration / 5) * 4
    else if (duration % 7 === 0) duration = Math.floor(duration / 7) * 4
    else return this
    const result = this.clone()
    result.rhythm = match[1] + '_' + String(duration) + match[3]
    result.durationCache = null
    return result
  }

  changeLift(lift: string): EncodedSymbol {
    const result = this.clone()
    result.lift = lift
    return result
  }

  toUpperPosition(): EncodedSymbol {
    if (this.position !== 'lower') return this
    const result = this.clone()
    result.position = 'upper'
    return result
  }

  isValid(): boolean {
    const hasPosition = hasRhythmSymbolAPosition(this.rhythm)
    return [this.lift, this.articulation, this.pitch, this.position].every((s) => (s !== NONOTE) === hasPosition)
  }

  addArticulations(articulations: string[]): EncodedSymbol {
    const all = [...articulations, ...this.articulation.split('_').filter((a) => a)]
    const result = this.clone()
    result.articulation = [...all].sort(pyStrCompare).join('_')
    return result
  }

  stripArticulations(toBeRemoved: string[], removeAll = false): [string[], EncodedSymbol] {
    const stripped: string[] = []
    const remaining: string[] = []
    for (const articulation of this.articulation.split('_')) {
      if (!articulation) continue
      if (removeAll || toBeRemoved.includes(articulation)) stripped.push(articulation)
      else remaining.push(articulation)
    }
    const result = this.clone()
    result.articulation = remaining.length ? remaining.join('_') : EMPTY
    return [stripped, result]
  }

  /** Humdrum **kern duration as a Fraction of a whole note. */
  getDuration(): SymbolDuration {
    if (this.durationCache !== null) return this.durationCache
    const rhythm = this.rhythm
    if (!(rhythm.startsWith('note') || rhythm.startsWith('rest'))) {
      // "Warning, invalid symbol in group: Only notes and rests have durations" (not cached)
      return new SymbolDuration(new Fraction(0), 0, 1, 1, 1)
    }
    const parts = rhythm.split('_')
    if (parts.length < 2) throw new Error('IndexError: list index out of range')
    const duration = kernToSymbolDuration(parts[1]!)
    this.durationCache = duration
    return duration
  }

  toString(): string {
    return [this.rhythm, this.pitch, this.lift, this.articulation, this.position].join(' ')
  }

  equals(o: unknown): boolean {
    return (
      o instanceof EncodedSymbol &&
      this.rhythm === o.rhythm &&
      this.pitch === o.pitch &&
      this.lift === o.lift &&
      this.articulation === o.articulation &&
      this.position === o.position
    )
  }

  /** Plain-data form (as dumped by the Python tools). */
  toJSON(): SymbolTuple {
    return { rhythm: this.rhythm, pitch: this.pitch, lift: this.lift, articulation: this.articulation, position: this.position }
  }

  static fromJSON(s: SymbolTuple): EncodedSymbol {
    return new EncodedSymbol(s.rhythm, s.pitch, s.lift, s.articulation, s.position)
  }
}

export interface SymbolTuple {
  rhythm: string
  pitch: string
  lift: string
  articulation: string
  position: string
}

/** Python str ordering (code point); tokens are ASCII so UTF-16 order is identical. */
export function pyStrCompare(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0
}

/** Python `sorted(list_of_EncodedSymbol)`: __lt__ is `str(self) > str(other)`, so descending by str; stable. */
export function sortSymbols(chord: EncodedSymbol[]): EncodedSymbol[] {
  return [...chord].sort((a, b) => pyStrCompare(b.toString(), a.toString()))
}

export function removeRedundantClefsKeysAndTimeSignatures(chords: EncodedSymbol[][]): EncodedSymbol[][] {
  let clefUpper = ''
  let clefLower = ''
  let key = ''
  let time = ''
  const resultChords: EncodedSymbol[][] = []
  for (const chord of chords) {
    const result: EncodedSymbol[] = []
    for (const symbol of chord) {
      if (symbol.rhythm.startsWith('clef')) {
        if (symbol.position === 'upper') {
          if (symbol.rhythm !== clefUpper) {
            clefUpper = symbol.rhythm
            result.push(symbol)
          }
        } else if (symbol.rhythm !== clefLower) {
          clefLower = symbol.rhythm
          result.push(symbol)
        }
      } else if (symbol.rhythm.startsWith('keySignature')) {
        if (symbol.rhythm !== key) {
          key = symbol.rhythm
          result.push(symbol)
        }
      } else if (symbol.rhythm.startsWith('timeSignature')) {
        if (symbol.rhythm !== time) {
          time = symbol.rhythm
          result.push(symbol)
        }
      } else {
        result.push(symbol)
      }
    }
    resultChords.push(result)
  }
  return resultChords
}

function isNoteOrRest(rhythm: string): boolean {
  return rhythm.startsWith('note') || rhythm.startsWith('rest')
}

export function removeDuplicatedPitches(chord: EncodedSymbol[]): EncodedSymbol[] {
  if (chord.length <= 1 || !isNoteOrRest(chord[0]!.rhythm)) return chord
  // homr quirk: on a longer duplicate it stores `by_pitch[symbol.pitch]` (not the
  // "pitch position" key), an entry that is never read back — so the FIRST
  // occurrence of each pitch+position always wins. Reproduced as such.
  const byKey = new Map<string, EncodedSymbol>()
  const order: string[] = []
  for (const symbol of chord) {
    const key = symbol.pitch + ' ' + symbol.position
    if (byKey.has(key)) {
      // Python still evaluates get_duration() on both here (it can raise for malformed rhythms).
      symbol.getDuration()
      byKey.get(key)!.getDuration()
    } else {
      byKey.set(key, symbol)
      order.push(key)
    }
  }
  return order.map((k) => byKey.get(k)!)
}

export function groupIntoChords(symbols: EncodedSymbol[]): EncodedSymbol[][] {
  const chords: EncodedSymbol[][] = []
  let isInChord = false
  for (const symbol of symbols) {
    if (symbol.rhythm === 'chord') {
      isInChord = true
    } else if (isInChord && chords.length > 0) {
      chords[chords.length - 1]!.push(symbol)
      isInChord = false
    } else {
      chords.push([symbol])
    }
  }
  return chords
}

export function flattenChords(chords: EncodedSymbol[][]): EncodedSymbol[] {
  const result: EncodedSymbol[] = []
  for (const chord of chords) {
    let isInChord = false
    for (const symbol of chord) {
      if (isInChord) result.push(new EncodedSymbol('chord'))
      result.push(symbol)
      isInChord = true
    }
  }
  return result
}

function isMeasureEnd(chord: EncodedSymbol[]): boolean {
  return chord.length > 0 && (chord[0]!.rhythm.includes('barline') || chord[0]!.rhythm.includes('repeat'))
}

export function groupIntoMeasures(chords: EncodedSymbol[][]): EncodedSymbol[][][] {
  const measures: EncodedSymbol[][][] = []
  let current: EncodedSymbol[][] = []
  for (const chord of chords) {
    current.push(chord)
    if (isMeasureEnd(chord)) {
      measures.push(current)
      current = []
    }
  }
  if (current.length > 0) measures.push(current)
  return measures
}

export function getDurationOfMeasure(measure: EncodedSymbol[][]): Fraction {
  let total = new Fraction(0)
  for (const chord of measure) {
    let duration = new Fraction(0)
    for (const symbol of chord) {
      if (isNoteOrRest(symbol.rhythm)) {
        const fraction = symbol.getDuration().fraction
        if (fraction.gt(0) && (fraction.lt(duration) || duration.isZero())) duration = fraction
      }
    }
    total = total.add(duration)
  }
  return total
}

export function getTypicalDurationOfMeasures(measures: EncodedSymbol[][][]): Fraction {
  const durations = measures.map(getDurationOfMeasure)
  if (durations.length === 0) return new Fraction(0)
  const sorted = [...durations].sort((a, b) => a.cmp(b))
  return sorted[Math.floor(sorted.length / 2)]!
}

/** The transformer tends to add too many tuplets; drop them from measures shorter than the typical one. */
export function fixOverEagerTuplets(chords: EncodedSymbol[][]): EncodedSymbol[][] {
  const measures = groupIntoMeasures(chords)
  const mean = getTypicalDurationOfMeasures(measures)
  const result: EncodedSymbol[][][] = []
  for (const measure of measures) {
    if (getDurationOfMeasure(measure).lt(mean)) result.push(measure.map((c) => c.map((s) => s.removeTuplet())))
    else result.push(measure)
  }
  return result.flat(1)
}

export function onlyKeepLowerStaffIfThereIsAClef(chords: EncodedSymbol[][]): EncodedSymbol[][] {
  let hasLowerClef = false
  const all: EncodedSymbol[][] = []
  chords.forEach((chord, i) => {
    const result: EncodedSymbol[] = []
    for (const symbol of chord) {
      if (hasLowerClef) {
        result.push(symbol)
      } else if (i < 5 && symbol.rhythm.startsWith('clef') && symbol.position === 'lower') {
        hasLowerClef = true
        result.push(symbol)
      } else {
        result.push(symbol.toUpperPosition())
      }
    }
    all.push(result)
  })
  return all
}

export function removeDuplicatedSymbols(symbols: EncodedSymbol[], cleanupTuplets = true): EncodedSymbol[] {
  let chords = groupIntoChords(symbols)
  if (cleanupTuplets) {
    chords = fixOverEagerTuplets(chords)
    chords = onlyKeepLowerStaffIfThereIsAClef(chords)
  }
  chords = chords.map(removeDuplicatedPitches)
  chords = removeRedundantClefsKeysAndTimeSignatures(chords)
  return flattenChords(chords)
}

export function sortTokenChords(symbols: EncodedSymbol[], keepChordSymbol = false): EncodedSymbol[][] {
  const chords: EncodedSymbol[][] = []
  let isInChord = false
  for (const symbol of symbols) {
    if (symbol.rhythm === 'chord') {
      isInChord = true
    } else if (isInChord && chords.length > 0) {
      if (keepChordSymbol) chords[chords.length - 1]!.push(new EncodedSymbol('chord'))
      chords[chords.length - 1]!.push(symbol)
      isInChord = false
    } else {
      chords.push([symbol])
    }
  }
  return chords.map(sortSymbols)
}
