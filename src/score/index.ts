// Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
// Stage (d) of the homr TS port: decoder tokens -> MusicXML, i.e. what homr
// 0.6.2's main.process_image does after the staff transformer returns:
// staff_parsing.parse_staffs (symbol side) + music_xml_generator.generate_xml
// + XMLScorePartwise.write.

import { generateMusicXmlFile, SIDECAR_XML_ARGS, type XmlGeneratorArguments } from './musicXmlGenerator'
import { parseStaffs, type ScorePageInput } from './staffParsing'

export type { ScorePageInput, StaffPrediction } from './staffParsing'
export type { XmlGeneratorArguments } from './musicXmlGenerator'

export interface ScoreToMusicXmlOptions {
  /** homr's title OCR result ("" when none). */
  title?: string
  /** Defaults to the sidecar's XmlGeneratorArguments(None, None, None). */
  args?: XmlGeneratorArguments
  /** Line ending of the file. homr on Windows writes CRLF (text-mode file); default "\n". */
  eol?: '\n' | '\r\n'
  /** Not in homr: keep slur/tie marks as notations (see XmlGeneratorArguments). Default false. */
  keepSlursAndTies?: boolean
}

/** Per-staff token streams + page structure + title -> the MusicXML text homr writes. */
export function scoreToMusicXml(page: ScorePageInput, options: ScoreToMusicXmlOptions = {}): string {
  const voices = parseStaffs(page)
  const base = options.args ?? SIDECAR_XML_ARGS
  const args = options.keepSlursAndTies === undefined ? base : { ...base, keepSlursAndTies: options.keepSlursAndTies }
  return generateMusicXmlFile(args, voices, options.title ?? '', options.eol ?? '\n')
}
