// @vitest-environment jsdom
// Golden end-to-end tests for the TS port of homr's tokens -> MusicXML stage
// (derived from homr, https://github.com/liebharc/homr, AGPL-3.0).
//
// Fixtures (tests/fixtures/homr-score/<image>/) were dumped from the real
// homr 0.6.2 run by sidecar/tools/dump_homr_xml_inputs.py and trimmed:
//   page.json         { numVoices, numSystems, title, calls: [{voice, system, isGrandstaff, raw: [[r,p,l,a,pos] vocab indices]}],
//                       parsed: [[ "rhythm pitch lift articulation position" ]] }  (parse_staffs result)
//   expected.musicxml homr's own output file (git may switch its line endings; the test follows the file's)
// Set HOMR_GOLDEN_DIR to a full dump dir (…/score/dump) to also run every image dumped there.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

import { scoreToMusicXml } from '../src/score'
import { parseStaffs, type ScorePageInput, type StaffPrediction } from '../src/score/staffParsing'
import type { SymbolTuple } from '../src/score/vocabulary'

type Tok = [number, number, number, number, number]
interface PageFixture {
  numVoices: number
  numSystems: number
  title: string
  calls: { voice: number; system: number; isGrandstaff: boolean; raw: Tok[] | SymbolTuple[] }[]
  parsed: string[][]
}

function toPage(f: PageFixture): ScorePageInput {
  const voices: StaffPrediction[][] = Array.from({ length: f.numVoices }, () => [])
  for (const c of f.calls) voices[c.voice]!.push({ isGrandstaff: c.isGrandstaff, symbols: c.raw })
  return { voices }
}

function check(name: string, f: PageFixture, expected: string): void {
  const page = toPage(f)
  expect(parseStaffs(page).map((v) => v.map(String))).toEqual(f.parsed)
  const eol = expected.includes('\r\n') ? '\r\n' : '\n'
  const ours = scoreToMusicXml(page, { title: f.title, eol })
  expect(ours, name).toBe(expected)
}

const FIXTURES = join(__dirname, 'fixtures/homr-score')
const committed = readdirSync(FIXTURES).filter((d) => existsSync(join(FIXTURES, d, 'page.json')))

describe('homr stage (d) golden fixtures: tokens -> MusicXML byte-identical to homr', () => {
  it('has the required fixtures', () => {
    expect(committed).toEqual(expect.arrayContaining(['test1', 'test2']))
  })
  for (const name of committed) {
    it(name, () => {
      const f = JSON.parse(readFileSync(join(FIXTURES, name, 'page.json'), 'utf8')) as PageFixture
      check(name, f, readFileSync(join(FIXTURES, name, 'expected.musicxml'), 'utf8'))
    })
  }
})

const fullDir = process.env.HOMR_GOLDEN_DIR
describe.skipIf(!fullDir)('homr stage (d) against a full dump dir (HOMR_GOLDEN_DIR)', () => {
  const dirs = fullDir
    ? readdirSync(fullDir).filter((d) => statSync(join(fullDir, d)).isDirectory() && existsSync(join(fullDir, d, 'inputs.json')))
    : []
  for (const name of dirs) {
    it(name, () => {
      const inp = JSON.parse(readFileSync(join(fullDir!, name, 'inputs.json'), 'utf8'))
      const f: PageFixture = {
        numVoices: inp.numVoices,
        numSystems: inp.systems.length,
        title: inp.generateXml.title,
        calls: inp.staffCalls,
        parsed: inp.parseStaffsResult.map((v: SymbolTuple[]) =>
          v.map((s) => [s.rhythm, s.pitch, s.lift, s.articulation, s.position].join(' ')),
        ),
      }
      check(name, f, readFileSync(join(fullDir!, name, 'result.musicxml'), 'utf8'))
    })
  }
})
