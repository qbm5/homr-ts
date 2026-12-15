// Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
// Port of homr/music_xml_generator.py (homr 0.6.2): EncodedSymbol staffs -> MusicXML
// string, byte-identical to `generate_xml(...).to_string()` of the Python musicxml lib.
// Python eprint() diagnostics are dropped; Python exceptions become Errors whose
// message starts with the Python exception type name.

import { Fraction } from './fraction'
import { EMPTY, EncodedSymbol, NONOTE, pyStrCompare, sortTokenChords } from './vocabulary'
import {
  XmlEl,
  checkDivisions,
  checkDuration,
  checkMultipleRest,
  checkOctave,
  checkSign,
  checkStep,
  checkTempo,
  el,
  pyError,
  pyInt,
  pyKeyError,
  xmlToString,
} from './xmlWriter'

const DURATION_OF_QUARTER = 16

export interface XmlGeneratorArguments {
  largePage: boolean | null
  metronome: number | null
  tempo: number | null
  /**
   * NOT in homr: keep the decoder's slur/tie marks as `<slur>`/`<tied>`
   * notations instead of stripping them (homr's behaviour, the default).
   * The marks are raw model output: unpaired starts/stops are possible and the
   * model reports most ties as slurs. The consumer is expected to clean them.
   */
  keepSlursAndTies?: boolean
}

export const SIDECAR_XML_ARGS: XmlGeneratorArguments = { largePage: null, metronome: null, tempo: null }

export class ConversionState {
  beats = 4 * DURATION_OF_QUARTER
  tremoloState = 'stop'
  voltaNumber = 1
  lastVoltaMeasure = -10
  constructor(
    public division: number,
    public nominator: Fraction,
  ) {}

  startVolta(measureNo: number): number {
    if (measureNo === this.lastVoltaMeasure + 1) this.voltaNumber += 1
    else this.voltaNumber = 1
    return this.voltaNumber
  }

  stopVolta(measureNo: number): number {
    this.lastVoltaMeasure = measureNo
    return this.voltaNumber
  }

  toggleTremoloState(): string {
    this.tremoloState = this.tremoloState === 'start' ? 'stop' : 'start'
    return this.tremoloState
  }
}

const isNoteOrRest = (r: string): boolean => r.startsWith('note') || r.startsWith('rest')

export class SymbolChord {
  constructor(
    public symbols: EncodedSymbol[],
    public tupletMark = '',
  ) {}

  toString(): string {
    return this.symbols.map((s) => s.toString()).join('&')
  }

  isBarline(): boolean {
    if (this.symbols.length === 0) return false
    const first = this.symbols[0]!.rhythm
    return first.includes('barline') || first.includes('repeat')
  }

  getDuration(): Fraction {
    let min: Fraction | null = null
    for (const s of this.symbols) {
      if (!isNoteOrRest(s.rhythm)) continue
      const f = s.getDuration().fraction
      if (min === null || f.lt(min)) min = f
    }
    return min ?? new Fraction(0)
  }

  intoPositions(): SymbolChord[] {
    const upper: EncodedSymbol[] = []
    const lower: EncodedSymbol[] = []
    let lowerIsOnlyRest = true
    for (const s of this.symbols) {
      if (s.position === 'upper') upper.push(s)
      else {
        lower.push(s)
        lowerIsOnlyRest = lowerIsOnlyRest && s.rhythm.startsWith('rest')
      }
    }
    let chords = [new SymbolChord(upper, this.tupletMark), new SymbolChord(lower, this.tupletMark)]
    if (lowerIsOnlyRest) chords = [chords[1]!, chords[0]!]
    return chords.filter((c) => c.symbols.length > 0)
  }

  stripSlurTies(): [string[], SymbolChord] {
    const set = new Set<string>()
    const result: EncodedSymbol[] = []
    for (const s of this.symbols) {
      const [stripped, r] = s.stripArticulations(['slurStart', 'slurStop', 'tieStart', 'tieStop'])
      result.push(r)
      for (const a of stripped) set.add(a)
    }
    return [[...set].sort(pyStrCompare), new SymbolChord(result, this.tupletMark)]
  }
}

export function groupIntoChords(voice: EncodedSymbol[]): SymbolChord[] {
  return sortTokenChords(voice).map((s) => new SymbolChord(s))
}

export function addTupletStartStop(groups: SymbolChord[]): SymbolChord[] {
  let hasTupletMark = false
  for (const group of groups) {
    let isTuplet = false
    for (const symbol of group.symbols) {
      if (isNoteOrRest(symbol.rhythm)) {
        const d = symbol.getDuration()
        isTuplet = isTuplet || d.normalNotes !== d.actualNotes
      }
    }
    if (isTuplet !== hasTupletMark) {
      group.tupletMark = hasTupletMark ? 'stop' : 'start'
      hasTupletMark = isTuplet
    }
  }
  return groups
}

function gcd(a: number, b: number): number {
  a = Math.abs(a)
  b = Math.abs(b)
  while (b) [a, b] = [b, a % b]
  return a
}

export function findCommonDivision(durations: Fraction[]): number {
  const dens = durations.filter((d) => d.gt(0)).map((d) => d.den)
  if (dens.length === 0) return 1
  let common = dens[0]!
  for (const d of dens.slice(1)) common = Math.abs(common * d) / gcd(common, d)
  return common
}

/** np.median of Fractions (exact). */
function medianFraction(values: Fraction[]): Fraction {
  const s = [...values].sort((a, b) => a.cmp(b))
  const n = s.length
  if (n % 2 === 1) return s[(n - 1) / 2]!
  return s[n / 2 - 1]!.add(s[n / 2]!).div(2)
}

export function findDivisionAndTimeSignatureNominator(voice: SymbolChord[]): [number, Fraction] {
  const durations: Fraction[] = [new Fraction(1, 4)]
  let inMeasure = new Fraction(0)
  const measureDuration: Fraction[] = []
  for (const chord of voice) {
    if (chord.isBarline() && inMeasure.gt(0)) {
      measureDuration.push(inMeasure)
      inMeasure = new Fraction(0)
    } else {
      const d = chord.getDuration()
      if (d.gt(0)) {
        durations.push(d)
        inMeasure = inMeasure.add(d)
      }
    }
  }
  if (inMeasure.gt(0)) measureDuration.push(inMeasure)
  if (measureDuration.length === 0) return [findCommonDivision(durations), new Fraction(1)]
  return [findCommonDivision(durations), medianFraction(measureDuration)]
}

// ---- element builders ----

export function getPartId(index: number): string {
  return 'P' + String(index + 1)
}

function buildWork(title: string): XmlEl {
  const work = el('work')
  work.add(el('work-title', [], title))
  return work
}

function buildDefaults(args: XmlGeneratorArguments): XmlEl {
  const defaults = el('defaults')
  if (!args.largePage) return defaults
  const pl = el('page-layout')
  pl.add(el('page-height', [], '300'))
  pl.add(el('page-width', [], '110'))
  defaults.add(pl)
  return defaults
}

function buildPartList(staffs: number): XmlEl {
  const partList = el('part-list')
  for (let i = 0; i < staffs; i++) {
    const id = getPartId(i)
    const sp = el('score-part', [['id', id]])
    sp.add(el('part-name', [], ''))
    const si = el('score-instrument', [['id', id + '-I1']])
    si.add(el('instrument-name', [], 'Piano'))
    si.add(el('instrument-sound', [], 'keyboard.piano'))
    sp.add(si)
    const mi = el('midi-instrument', [['id', id + '-I1']])
    mi.add(el('midi-channel', [], '1'))
    mi.add(el('midi-program', [], '1'))
    mi.add(el('volume', [], '100'))
    mi.add(el('pan', [], '0'))
    sp.add(mi)
    partList.add(sp)
  }
  return partList
}

export function buildOrGetAttributes(measure: XmlEl, last: XmlEl | null, forceNew = false): XmlEl {
  if (last !== null && !forceNew) return last
  const a = el('attributes')
  measure.add(a)
  return a
}

export function buildOrGetBarline(measure: XmlEl, location: string): XmlEl {
  for (const c of measure.ofType('barline')) if (c.attr('location') === location) return c
  const b = el('barline', [['location', location]])
  measure.add(b)
  return b
}

function pyIndex(parts: string[]): string {
  if (parts.length < 2) throw pyError('IndexError', 'list index out of range')
  return parts[1]!
}

function buildKey(symbol: EncodedSymbol, attributes: XmlEl): void {
  const key = el('key')
  const circle = pyIndex(symbol.rhythm.split('_'))
  const fifths = el('fifths', [], String(pyInt(circle)))
  attributes.add(key)
  key.add(fifths)
}

function getStaff(symbol: EncodedSymbol): number {
  return symbol.position === 'lower' ? 2 : 1
}

function buildClef(clefSymbol: EncodedSymbol, attributes: XmlEl): void {
  const signAndLine = pyIndex(clefSymbol.rhythm.split('_'))
  // Python str indexing is by code point
  const chars = [...signAndLine]
  if (chars.length < 1) throw pyError('IndexError', 'string index out of range')
  const sign = chars[0]!
  if (chars.length < 2) throw pyError('IndexError', 'string index out of range')
  const line = chars[1]!
  const clef = el('clef', [['number', String(getStaff(clefSymbol))]])
  attributes.add(clef)
  clef.add(el('sign', [], checkSign(sign)))
  clef.add(el('line', [], String(pyInt(line))))
}

function buildTimeSignature(symbol: EncodedSymbol, attributes: XmlEl, state: ConversionState): void {
  const parts = symbol.rhythm.split('/')
  if (parts.length < 2) throw pyError('IndexError', 'list index out of range')
  const denominator = parts[1]!
  const time = el('time')
  attributes.add(time)
  const beats = Math.max(state.nominator.mul(pyInt(denominator)).trunc(), 1)
  time.add(el('beats', [], String(beats)))
  time.add(el('beat-type', [], denominator))
  state.beats = beats
}

function buildBarlineStyle(barline: EncodedSymbol, xml: XmlEl): void {
  xml.add(el('bar-style', [], barline.rhythm === 'bolddoublebarline' ? 'heavy-heavy' : 'light-light'))
}

function buildBarlineEnding(volta: EncodedSymbol, xml: XmlEl, voltaNumber: number): void {
  let type: string
  if (volta.rhythm.startsWith('voltaStart')) type = 'start'
  else if (volta.rhythm.startsWith('voltaStop')) type = 'stop'
  else if (volta.rhythm.startsWith('voltaDiscontinue')) type = 'discontinue'
  else throw pyError('ValueError', 'Unknown ending ' + volta.toString())
  xml.add(el('ending', [['type', type], ['number', String(voltaNumber)]]))
}

function buildRepeat(barline: EncodedSymbol, xml: XmlEl): void {
  if (xml.ofType('repeat').length > 0) return
  xml.add(el('repeat', [['direction', barline.rhythm === 'repeatStart' ? 'forward' : 'backward']]))
}

const LIFT_TO_ALTER = new Map<string, number>([
  ['N', 0],
  ['#', 1],
  ['##', 2],
  ['b', -1],
  ['bb', -2],
])

const DURATION_NAMES = new Map<number, string>([
  [0, 'breve'],
  [1, 'whole'],
  [2, 'half'],
  [4, 'quarter'],
  [8, 'eighth'],
  [16, '16th'],
  [32, '32nd'],
  [64, '64th'],
  [128, '128th'],
])

function durationName(k: number): string {
  const n = DURATION_NAMES.get(k)
  if (n === undefined) throw pyKeyError(k)
  return n
}

function buildArticulations(note: XmlEl, articulations: string, tupletMark: string, state: ConversionState): void {
  const notation = el('notations')
  note.add(notation)
  const xmlArticulations: XmlEl[] = []
  const xmlOrnaments: XmlEl[] = []

  for (const a of articulations.split('_')) {
    if (a === '' || a === NONOTE) continue
    else if (a === 'fermata') notation.add(el('fermata'))
    else if (a === 'arpeggiate') notation.add(el('arpeggiate'))
    else if (a === 'accent') xmlArticulations.push(el('accent'))
    else if (a === 'staccato') xmlArticulations.push(el('staccato'))
    else if (a === 'staccatissimo') xmlArticulations.push(el('staccatissimo'))
    else if (a === 'tenuto') xmlArticulations.push(el('tenuto'))
    else if (a === 'tremolo') xmlOrnaments.push(el('tremolo', [['type', state.toggleTremoloState()]], '3'))
    else if (a === 'trill') xmlOrnaments.push(el('trill-mark'))
    else if (a === 'breathMark') xmlArticulations.push(el('breath-mark'))
    else if (a === 'turn') xmlOrnaments.push(el('inverted-turn'))
    else if (a === 'caesura') xmlArticulations.push(el('caesura'))
    else if (a === 'doit') xmlArticulations.push(el('doit'))
    else if (a === 'slurStart') notation.add(el('slur', [['type', 'start']]))
    else if (a === 'slurStop') notation.add(el('slur', [['type', 'stop']]))
    else if (a === 'tieStart') notation.add(el('tied', [['type', 'start']]))
    else if (a === 'tieStop') notation.add(el('tied', [['type', 'stop']]))
    else throw pyError('ValueError', 'Unsupported articulation ' + a)
  }

  if (tupletMark !== '') notation.add(el('tuplet', [['type', tupletMark]]))
  if (xmlArticulations.length > 0) {
    const p = el('articulations')
    for (const c of xmlArticulations) p.add(c)
    notation.add(p)
  }
  if (xmlOrnaments.length > 0) {
    const p = el('ornaments')
    for (const c of xmlOrnaments) p.add(c)
    notation.add(p)
  }
}

function charAt(s: string, i: number): string {
  const chars = [...s]
  if (i >= chars.length) throw pyError('IndexError', 'string index out of range')
  return chars[i]!
}

export function buildNoteOrRest(
  model: EncodedSymbol,
  voice: number,
  isChord: boolean,
  state: ConversionState,
  tupletMark: string,
): XmlEl {
  const note = el('note')
  if (isChord) note.add(el('chord'))
  const modelPitch = model.pitch
  const dur = model.getDuration()
  if (modelPitch === EMPTY) {
    if (dur.fraction.num === 0) note.add(el('rest', [['measure', 'yes']]))
    else note.add(el('rest'))
  } else if (modelPitch === NONOTE) {
    note.add(el('rest'))
  } else {
    const pitch = el('pitch')
    pitch.add(el('step', [], checkStep(charAt(modelPitch, 0))))
    pitch.add(el('octave', [], String(checkOctave(pyInt(charAt(modelPitch, 1))))))
    if (model.lift === NONOTE) {
      // homr only warns
    } else if (model.lift !== EMPTY) {
      const alter = LIFT_TO_ALTER.get(model.lift)
      if (alter === undefined) throw pyKeyError(model.lift)
      pitch.add(el('alter', [], String(alter)))
    }
    note.add(pitch)
  }

  if (model.rhythm.includes('G')) {
    note.add(el('grace'))
    note.add(el('type', [], durationName(dur.kern)))
  } else if (dur.fraction.num > 0) {
    const base = dur.kern === 0 ? 1 : dur.kern
    note.add(el('type', [], durationName(base)))
    note.add(el('duration', [], String(checkDuration(dur.fraction.mul(state.division).trunc()))))
  } else {
    note.add(el('type', [], durationName(0)))
    note.add(el('duration', [], String(checkDuration(state.beats))))
  }

  note.add(el('staff', [], String(getStaff(model))))
  note.add(el('voice', [], String(voice + 1)))
  for (let i = 0; i < dur.dots; i++) note.add(el('dot'))
  if (dur.actualNotes !== dur.normalNotes) {
    const tm = el('time-modification')
    tm.add(el('actual-notes', [], String(dur.actualNotes)))
    tm.add(el('normal-notes', [], String(dur.normalNotes)))
    note.add(tm)
    buildArticulations(note, model.articulation, tupletMark, state)
  } else {
    buildArticulations(note, model.articulation, '', state)
  }
  return note
}

function buildMultiMeasureRest(symbol: EncodedSymbol, attributes: XmlEl): void {
  if (attributes.ofType('measure-style').length > 0) return
  const duration = pyInt(pyIndex(symbol.rhythm.split('_')).replace(/m/g, ''))
  const style = el('measure-style')
  style.add(el('multiple-rest', [], String(checkMultipleRest(duration))))
  attributes.add(style)
}

function groupNotes(notes: EncodedSymbol[]): Map<string, { fraction: Fraction; notes: EncodedSymbol[] }> {
  const groups = new Map<string, { fraction: Fraction; notes: EncodedSymbol[] }>()
  if (notes.length === 0) throw pyError('ValueError', 'max() arg is an empty sequence')
  let maxDuration = notes[0]!.getDuration().fraction
  for (const n of notes) {
    const f = n.getDuration().fraction
    if (f.gt(maxDuration)) maxDuration = f
  }
  for (const note of notes) {
    const d = note.getDuration()
    let fraction: Fraction
    if (note.rhythm.includes('G')) fraction = new Fraction(0)
    else if (d.fraction.num === 0) fraction = maxDuration
    else fraction = d.fraction
    const k = fraction.key()
    let g = groups.get(k)
    if (!g) groups.set(k, (g = { fraction, notes: [] }))
    g.notes.push(note)
  }
  return groups
}

function backup(duration: number): XmlEl {
  const b = el('backup')
  b.add(el('duration', [], String(checkDuration(duration))))
  return b
}

export function buildNoteChord(
  noteChord: SymbolChord,
  state: ConversionState,
  chordDuration: Fraction,
  keepSlursAndTies = false,
): XmlEl[] {
  const stripped = keepSlursAndTies ? noteChord : noteChord.stripSlurTies()[1]
  const byDuration = groupNotes(stripped.symbols)
  const result: XmlEl[] = []
  let finalDuration = new Fraction(0)
  const sorted = [...byDuration.values()].sort((a, b) => a.fraction.cmp(b.fraction))
  sorted.forEach((group, i) => {
    let isFirst = true
    for (const n of group.notes) {
      result.push(buildNoteOrRest(n, i, !isFirst, state, stripped.tupletMark))
      isFirst = false
    }
    if (i !== byDuration.size - 1 && group.fraction.gt(0)) result.push(backup(group.fraction.mul(state.division).trunc()))
    finalDuration = group.fraction
  })
  if (chordDuration.lt(finalDuration)) result.push(backup(finalDuration.sub(chordDuration).mul(state.division).trunc()))
  return result
}

function buildAddTimeDirection(args: XmlGeneratorArguments): XmlEl | null {
  if (!args.metronome) return null
  const direction = el('direction')
  const dt = el('direction-type')
  direction.add(dt)
  const metronome = el('metronome')
  dt.add(metronome)
  metronome.add(el('beat-unit', [], 'quarter'))
  metronome.add(el('per-minute', [], String(args.metronome)))
  direction.add(el('sound', [['tempo', String(checkTempo(args.tempo ? args.tempo : args.metronome))]]))
  return direction
}

export function buildMeasures(args: XmlGeneratorArguments, voice: EncodedSymbol[], isFirstPart: boolean): XmlEl[] {
  let measureNumber = 1
  const groups = addTupletStartStop(groupIntoChords(voice))
  const [division, nominator] = findDivisionAndTimeSignatureNominator(groups)
  const state = new ConversionState(division, nominator)
  const measures: XmlEl[] = []
  const newMeasure = (): XmlEl => el('measure', [['number', String(measureNumber)]])
  let current = newMeasure()
  const firstAttributes = buildOrGetAttributes(current, null)
  firstAttributes.add(el('divisions', [], String(checkDivisions(Math.floor(division / 4)))))
  if (isFirstPart) {
    const direction = buildAddTimeDirection(args)
    if (direction) current.add(direction)
  }
  let attributes: XmlEl | null = firstAttributes
  groups.forEach((group, groupNo) => {
    const symbol = group.symbols[0]!
    const rhythm = symbol.rhythm
    const last = attributes
    attributes = null
    if (isNoteOrRest(rhythm)) {
      if (group.symbols.length === 1 && rhythm.endsWith('m')) {
        attributes = buildOrGetAttributes(current, last)
        buildMultiMeasureRest(symbol, attributes)
      } else {
        const positions = group.intoPositions()
        positions.forEach((pos, posNo) => {
          const chordDuration = posNo === positions.length - 1 ? group.getDuration() : new Fraction(0)
          for (const n of buildNoteChord(pos, state, chordDuration, args.keepSlursAndTies === true)) current.add(n)
        })
      }
      return
    }
    if (rhythm === 'newline') {
      if (groupNo !== groups.length - 1) current.add(el('print', [['new-system', 'yes']]))
    } else if (rhythm.startsWith('clef')) {
      attributes = buildOrGetAttributes(current, last, true)
      for (const s of group.symbols) if (s.rhythm.startsWith('clef')) buildClef(s, attributes)
    } else if (rhythm.startsWith('keySignature')) {
      attributes = buildOrGetAttributes(current, last)
      buildKey(symbol, attributes)
    } else if (rhythm.startsWith('timeSignature')) {
      attributes = buildOrGetAttributes(current, last)
      buildTimeSignature(symbol, attributes, state)
    } else if (rhythm.includes('barline')) {
      if (rhythm !== 'barline') buildBarlineStyle(symbol, buildOrGetBarline(current, 'right'))
      measures.push(current)
      measureNumber += 1
      current = newMeasure()
    } else if (rhythm === 'repeatStart') {
      measures.push(current)
      measureNumber += 1
      current = newMeasure()
      buildRepeat(symbol, buildOrGetBarline(current, 'right'))
    } else if (rhythm === 'repeatEnd') {
      buildRepeat(symbol, buildOrGetBarline(current, 'right'))
      measures.push(current)
      measureNumber += 1
      current = newMeasure()
    } else if (rhythm === 'repeatEndStart') {
      buildRepeat(new EncodedSymbol('repeatEnd'), buildOrGetBarline(current, 'right'))
      measures.push(current)
      measureNumber += 1
      current = newMeasure()
      buildRepeat(new EncodedSymbol('repeatStart'), buildOrGetBarline(current, 'right'))
    } else if (rhythm.startsWith('voltaStart')) {
      const n = state.startVolta(measureNumber)
      buildBarlineEnding(symbol, buildOrGetBarline(current, 'left'), n)
    } else if (rhythm.startsWith('voltaStop') || rhythm.startsWith('voltaDiscontinue')) {
      const n = state.stopVolta(measureNumber)
      buildBarlineEnding(symbol, buildOrGetBarline(current, 'right'), n)
    }
  })
  if (current.children.length > 0) measures.push(current)
  return measures
}

function buildPart(args: XmlGeneratorArguments, voice: EncodedSymbol[], index: number): XmlEl {
  const part = el('part', [['id', getPartId(index)]])
  for (const m of buildMeasures(args, voice, index === 0)) part.add(m)
  return part
}

/** Python generate_xml(...) element tree (before to_string's final checks). */
export function generateXml(args: XmlGeneratorArguments, staffs: EncodedSymbol[][], title: string): XmlEl {
  const root = el('score-partwise')
  root.add(buildWork(title))
  root.add(buildDefaults(args))
  root.add(buildPartList(staffs.length))
  staffs.forEach((staff, i) => root.add(buildPart(args, staff, i)))
  return root
}

/** == Python generate_xml(args, staffs, title).to_string() (LF newlines, trailing "\n", no XML declaration). */
export function generateXmlString(args: XmlGeneratorArguments, staffs: EncodedSymbol[][], title: string): string {
  return xmlToString(generateXml(args, staffs, title))
}

/** == the bytes homr's XMLScorePartwise.write() puts in the .musicxml file, "\n" replaced by `eol`. */
export function generateMusicXmlFile(
  args: XmlGeneratorArguments,
  staffs: EncodedSymbol[][],
  title: string,
  eol: '\n' | '\r\n' = '\n',
): string {
  const text = '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n' + generateXmlString(args, staffs, title)
  return eol === '\n' ? text : text.replace(/\n/g, eol)
}
