// The keepSlursAndTies option (not in homr): slur/tie marks survive into the
// MusicXML only when asked for; the default output is homr's.
import { describe, expect, it } from 'vitest'

import { scoreToMusicXml } from '../src/score'
import type { ScorePageInput } from '../src/score/staffParsing'
import { EncodedSymbol } from '../src/score/vocabulary'

const sym = (rhythm: string, pitch = '.', articulation = '_', lift = '_') =>
  new EncodedSymbol(rhythm, pitch, pitch === '.' ? '.' : lift, pitch === '.' ? '.' : articulation, 'upper')

function page(): ScorePageInput {
  return {
    voices: [
      [
        {
          isGrandstaff: false,
          symbols: [
            sym('clef_G2'),
            sym('keySignature_0'),
            sym('timeSignature/4'),
            sym('note_4', 'G4', 'slurStart'),
            sym('note_4', 'G4', 'slurStop'),
            sym('note_2', 'A4', 'staccato_tieStart'),
            sym('barline'),
            sym('note_1', 'A4', 'tieStop'),
            sym('barline'),
          ],
        },
      ],
    ],
  }
}

const count = (xml: string, re: RegExp) => (xml.match(re) ?? []).length

describe('keepSlursAndTies', () => {
  it('default output strips slurs and ties (homr behaviour)', () => {
    const xml = scoreToMusicXml(page())
    expect(xml).not.toMatch(/<slur|<tied/)
    expect(count(xml, /<staccato/g)).toBe(1)
    expect(scoreToMusicXml(page(), { keepSlursAndTies: false })).toBe(xml)
  })

  it('keeps them as notations when asked', () => {
    const xml = scoreToMusicXml(page(), { keepSlursAndTies: true })
    expect(count(xml, /<slur type="start"/g)).toBe(1)
    expect(count(xml, /<slur type="stop"/g)).toBe(1)
    expect(count(xml, /<tied type="start"/g)).toBe(1)
    expect(count(xml, /<tied type="stop"/g)).toBe(1)
    expect(count(xml, /<staccato/g)).toBe(1)
    // nothing else differs: stripping the marks gives the default output back
    const stripped = xml
      .replace(/^\s*<(slur|tied) type="(start|stop)"\s*\/>\n/gm, '')
      .replace(/<notations>\n\s*<\/notations>/g, '<notations />')
    expect(stripped).toBe(scoreToMusicXml(page()))
  })
})
