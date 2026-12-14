// Tests for the TS port of homr/transformer/vocabulary.py (derived from homr,
// https://github.com/liebharc/homr, AGPL-3.0).
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

import { Fraction } from '../src/score/fraction'
import {
  EncodedSymbol,
  HEADS,
  kernToSymbolDuration,
  priorPowerOfTwo,
  removeDuplicatedSymbols,
  sortTokenChords,
  vocabularyByIndex,
} from '../src/score/vocabulary'
import { parseStaffs, toEncodedSymbol } from '../src/score/staffParsing'

const pyVocab = JSON.parse(readFileSync(join(__dirname, 'fixtures/homr-score/vocab.json'), 'utf8')) as Record<string, string[]>

const sym = (rhythm: string, pitch = '.', lift = '.', articulation = '.', position = '.') =>
  new EncodedSymbol(rhythm, pitch, lift, articulation, position)
const note = (rhythm: string, pitch = 'C4', position = 'upper') => sym(rhythm, pitch, '_', '_', position)

describe('homr vocabularies', () => {
  it('are index-for-index identical to the Python export (vocab.json)', () => {
    const ts = vocabularyByIndex()
    for (const head of HEADS) {
      expect(ts[head].length, head).toBe(pyVocab[head]!.length)
      expect(ts[head], head).toEqual(pyVocab[head])
    }
    expect(ts.rhythm.length).toBe(260)
    expect(ts.pitch.length).toBe(72)
    expect(ts.articulation.length).toBe(144)
  })

  it('decodes index tuples like the decoder detokenizer', () => {
    const v = vocabularyByIndex()
    const s = toEncodedSymbol([v.rhythm.indexOf('note_8.'), v.pitch.indexOf('G4'), v.lift.indexOf('#'), 1, 2])
    expect(s.toString()).toBe('note_8. G4 # _ lower')
    expect(() => toEncodedSymbol([999, 0, 0, 0, 0])).toThrow(RangeError)
  })
})

describe('kern durations', () => {
  const frac = (k: string) => kernToSymbolDuration(k).fraction.toString()
  it('handles plain, dotted, tuplet, grace, whole-measure and multirest kerns', () => {
    expect(frac('4')).toBe('1/4')
    expect(frac('8.')).toBe('3/16')
    expect(frac('2..')).toBe('7/8')
    expect(frac('12')).toBe('1/12') // triplet eighth
    const t = kernToSymbolDuration('12')
    expect([t.actualNotes, t.normalNotes, t.kern]).toEqual([3, 2, 8])
    expect(frac('6.')).toBe('1/4') // dotted triplet quarter: 3/8 * 2/3
    expect(frac('8G')).toBe('0')
    expect(kernToSymbolDuration('8G.').dots).toBe(1)
    expect(frac('0')).toBe('1')
    // homr quirk: the multirest branch lacks `return`, "3m" parses as a 3-tuplet
    expect(frac('3m')).toBe('1/3')
    expect(frac('')).toBe('1/4')
  })

  it('priorPowerOfTwo matches 1 << (n.bit_length() - 1)', () => {
    expect([0, 1, 2, 3, 5, 12, 96, 128].map(priorPowerOfTwo)).toEqual([1, 1, 2, 2, 4, 8, 64, 128])
  })

  it('EncodedSymbol duration helpers', () => {
    expect(note('note_12').isTuplet()).toBe(true)
    expect(note('note_12').removeTuplet().rhythm).toBe('note_8')
    expect(note('rest_20.').removeTuplet().rhythm).toBe('rest_16.')
    expect(note('note_7').removeTuplet().rhythm).toBe('note_4')
    expect(note('note_8').isTuplet()).toBe(false)
    expect(sym('clef_G2').getDuration().fraction.eq(new Fraction(0))).toBe(true)
    const [stripped, rest] = sym('note_4', 'C4', '_', 'slurStart_staccato_tieStop', 'upper').stripArticulations(['slurStart', 'tieStop'])
    expect(stripped).toEqual(['slurStart', 'tieStop'])
    expect(rest.articulation).toBe('staccato')
    expect(note('note_4').isValid()).toBe(true)
    expect(sym('barline').isValid()).toBe(true)
  })
})

describe('symbol clean-up passes', () => {
  it('sort_token_chords sorts each chord descending by str (Python __lt__ is reversed)', () => {
    const chords = sortTokenChords([note('note_4', 'C4'), sym('chord'), note('note_4', 'E4'), sym('chord'), note('note_8', 'G4'), sym('barline')])
    expect(chords.map((c) => c.map((s) => s.pitch))).toEqual([['G4', 'E4', 'C4'], ['.']])
  })

  it('remove_duplicated_symbols drops repeated clef/key/time and keeps the FIRST duplicate pitch', () => {
    const out = removeDuplicatedSymbols([
      sym('clef_G2', '.', '.', '.', 'upper'),
      sym('keySignature_1'),
      note('note_8', 'C4'),
      sym('chord'),
      note('note_4', 'C4'),
      sym('barline'),
      sym('clef_G2', '.', '.', '.', 'upper'),
      sym('keySignature_1'),
      note('note_4', 'D4'),
    ])
    expect(out.map(String)).toEqual([
      'clef_G2 . . . upper',
      'keySignature_1 . . . .',
      'note_8 C4 _ _ upper',
      'barline . . . .',
      'note_4 D4 _ _ upper',
    ])
  })

  it('moves lower symbols up unless a lower clef appears in the first 5 chords', () => {
    const out = removeDuplicatedSymbols([note('note_4', 'C3', 'lower'), sym('barline')])
    expect(out[0]!.position).toBe('upper')
  })

  it('parse_staffs filters lower symbols on non-grand staffs, skips empty staffs, appends newline', () => {
    const lower = { rhythm: 'note_4', pitch: 'C3', lift: '_', articulation: '_', position: 'lower' }
    const upper = { rhythm: 'note_4', pitch: 'C5', lift: '_', articulation: '_', position: 'upper' }
    const voices = parseStaffs({
      voices: [
        [
          { isGrandstaff: false, symbols: [lower] },
          { isGrandstaff: false, symbols: [upper, lower] },
        ],
      ],
    })
    expect(voices[0]!.map(String)).toEqual(['note_4 C5 _ _ upper', 'newline . . . .'])
  })
})
