// Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
// Reproduces the serialisation of the Python `musicxml` 1.4 package / xml.etree
// (ET.indent(space="  ") + ET.tostring) as used by homr's music_xml_generator.py:
// XSD child ordering, the lib's value validation and maxOccurs checks, and the
// exact text/attribute escaping. No DOM; runs in a Web Worker and Node.

/** Error whose message starts with the Python exception type name. */
export function pyError(type: string, msg = ''): Error {
  return new Error(msg ? `${type}: ${msg}` : type)
}

/** Python repr() of a str (enough for error messages). */
export function pyRepr(s: string): string {
  const q = s.includes("'") && !s.includes('"') ? '"' : "'"
  let out = q
  for (const ch of s) {
    if (ch === '\\') out += '\\\\'
    else if (ch === q) out += '\\' + q
    else if (ch === '\n') out += '\\n'
    else if (ch === '\r') out += '\\r'
    else if (ch === '\t') out += '\\t'
    else out += ch
  }
  return out + q
}

/** Python int(str): optional whitespace/sign, digits with single underscores between digits. */
export function pyInt(s: string): number {
  const t = s.trim()
  if (!/^[+-]?\d+(_\d+)*$/.test(t)) throw pyError('ValueError', `invalid literal for int() with base 10: ${pyRepr(s)}`)
  return parseInt(t.replace(/_/g, ''), 10)
}

export function pyKeyError(key: string | number): Error {
  return pyError('KeyError', typeof key === 'number' ? String(key) : pyRepr(key))
}

// ---- value validation (what the musicxml lib enforces at element construction) ----

function checkMin(label: string, v: number, min: number, strict: boolean): void {
  if (strict ? !(v > min) : !(v >= min))
    throw pyError('ValueError', `${label} '${v}' must be greater than${strict ? '' : ' or equal to'} '${min}'`)
}

/** XMLDuration (note and backup): positive-divisions, > 0. */
export function checkDuration(v: number): number {
  checkMin('XMLDuration.value', v, 0, true)
  return v
}
export function checkDivisions(v: number): number {
  checkMin('XMLDivisions.value', v, 0, true)
  return v
}
export function checkOctave(v: number): number {
  checkMin('XMLOctave.value', v, 0, false)
  if (!(v <= 9)) throw pyError('ValueError', `XMLOctave.value '${v}' must be less than or equal to '9'`)
  return v
}
export function checkMultipleRest(v: number): number {
  if (!(v >= 1))
    throw pyError('ValueError', `XMLMultipleRest: XSDSimpleTypePositiveInteger.value '${v}' must be greater than or equal to '1'`)
  return v
}
export function checkTempo(v: number): number {
  if (!(v >= 0))
    throw pyError('ValueError', `XSDSimpleTypeNonNegativeDecimal.value '${v}' must be greater than or equal to '0'`)
  return v
}
const STEPS = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
export function checkStep(v: string): string {
  if (!STEPS.includes(v)) throw pyError('ValueError', `XMLStep.value ${pyRepr(v)} must be in [${STEPS.map(pyRepr).join(', ')}]`)
  return v
}
const SIGNS = ['G', 'F', 'C', 'percussion', 'TAB', 'jianpu', 'none']
export function checkSign(v: string): string {
  if (!SIGNS.includes(v)) throw pyError('ValueError', `XMLSign.value ${pyRepr(v)} must be in [${SIGNS.map(pyRepr).join(', ')}]`)
  return v
}

// ---- element tree ----

/** XSD sequence order of children (names not listed, or parents without a table, keep insertion order). */
const CHILD_ORDER: Record<string, string[]> = {
  'score-partwise': ['work', 'movement-number', 'movement-title', 'identification', 'defaults', 'credit', 'part-list', 'part'],
  work: ['work-number', 'work-title', 'opus'],
  'page-layout': ['page-height', 'page-width', 'page-margins'],
  'score-part': ['identification', 'part-name', 'part-name-display', 'part-abbreviation', 'part-abbreviation-display', 'group', 'score-instrument', 'player', 'midi-device', 'midi-instrument'],
  'score-instrument': ['instrument-name', 'instrument-abbreviation', 'instrument-sound', 'solo', 'ensemble', 'virtual-instrument'],
  'midi-instrument': ['midi-channel', 'midi-name', 'midi-bank', 'midi-program', 'midi-unpitched', 'volume', 'pan', 'elevation'],
  direction: ['direction-type', 'offset', 'footnote', 'level', 'voice', 'staff', 'sound', 'listening'],
  attributes: ['footnote', 'level', 'divisions', 'key', 'time', 'staves', 'part-symbol', 'instruments', 'clef', 'staff-details', 'transpose', 'for-part', 'directive', 'measure-style'],
  key: ['cancel', 'fifths', 'mode'],
  time: ['beats', 'beat-type'],
  clef: ['sign', 'line', 'clef-octave-change'],
  pitch: ['step', 'alter', 'octave'],
  backup: ['duration', 'footnote', 'level'],
  barline: ['bar-style', 'footnote', 'level', 'wavy-line', 'segno', 'coda', 'fermata', 'ending', 'repeat'],
  'time-modification': ['actual-notes', 'normal-notes', 'normal-type', 'normal-dot'],
  note: ['grace', 'cue', 'chord', 'pitch', 'unpitched', 'rest', 'duration', 'tie', 'instrument', 'footnote', 'level', 'voice', 'type', 'dot', 'accidental', 'time-modification', 'stem', 'notehead', 'notehead-text', 'staff', 'beam', 'notations', 'lyric', 'play'],
}

/** Children that may occur at most once under a parent (maxOccurs=1). */
const MAX_ONE: Record<string, string[]> = {
  note: ['grace', 'chord', 'pitch', 'rest', 'duration', 'voice', 'type', 'accidental', 'time-modification', 'stem', 'notehead', 'staff', 'notations'],
  pitch: ['step', 'alter', 'octave'],
  barline: ['bar-style', 'ending', 'repeat'],
  attributes: ['divisions', 'staves'],
  backup: ['duration'],
  'time-modification': ['actual-notes', 'normal-notes'],
  clef: ['sign', 'line'],
  key: ['fifths'],
  direction: ['sound'],
  'measure-style': ['multiple-rest'],
  work: ['work-title'],
  defaults: ['page-layout'],
  'page-layout': ['page-height', 'page-width'],
  'score-part': ['part-name', 'midi-instrument'],
  'score-instrument': ['instrument-name', 'instrument-sound'],
  'midi-instrument': ['midi-channel', 'midi-program', 'volume', 'pan'],
  metronome: ['per-minute'],
}

export class XmlEl {
  readonly children: XmlEl[] = []
  constructor(
    readonly name: string,
    readonly attrs: [string, string][] = [],
    public text: string | null = null,
  ) {}

  /** add_child: enforces maxOccurs=1 like the lib (XMLChildContainerMaxOccursError). */
  add(child: XmlEl): XmlEl {
    const one = MAX_ONE[this.name]
    if (one && one.includes(child.name) && this.children.some((c) => c.name === child.name))
      throw pyError('XMLChildContainerMaxOccursError', `${this.name}/${child.name}`)
    this.children.push(child)
    return child
  }

  ofType(name: string): XmlEl[] {
    return this.children.filter((c) => c.name === name)
  }

  attr(name: string): string | undefined {
    return this.attrs.find((a) => a[0] === name)?.[1]
  }

  /** Children in serialisation order (XSD sequence order, stable). */
  orderedChildren(): XmlEl[] {
    const order = CHILD_ORDER[this.name]
    if (!order) return this.children
    const rank = (c: XmlEl): number => {
      const i = order.indexOf(c.name)
      return i < 0 ? order.length : i
    }
    return this.children.map((c, i) => [c, i] as const).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map((x) => x[0])
  }
}

export function el(name: string, attrs: [string, string][] = [], text: string | null = null): XmlEl {
  return new XmlEl(name, attrs, text)
}

/** xml.etree `_escape_cdata` */
export function escapeText(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

/** xml.etree `_escape_attrib` */
export function escapeAttr(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/\r/g, '&#13;')
    .replace(/\n/g, '&#10;')
    .replace(/\t/g, '&#09;')
}

function write(e: XmlEl, level: number, out: string[]): void {
  const pad = '  '.repeat(level)
  let open = pad + '<' + e.name
  for (const [k, v] of e.attrs) open += ` ${k}="${escapeAttr(v)}"`
  const kids = e.orderedChildren()
  if (kids.length > 0) {
    out.push(open + '>')
    for (const c of kids) write(c, level + 1, out)
    out.push(pad + '</' + e.name + '>')
  } else if (e.text) {
    out.push(open + '>' + escapeText(e.text) + '</' + e.name + '>')
  } else {
    out.push(open + ' />')
  }
}

/** Python `XMLElement.to_string()`: final required-children checks, then ET.tostring + "\n". */
export function xmlToString(root: XmlEl): string {
  if (root.name === 'score-partwise' && root.ofType('part').length === 0)
    throw pyError('XMLElementChildrenRequired', 'XMLScorePartwise requires at least following children: XMLPart')
  const out: string[] = []
  write(root, 0, out)
  return out.join('\n') + '\n'
}
