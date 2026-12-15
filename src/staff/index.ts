/**
 * Stage (c) of the homr port: staff regions -> dewarped TrOMR input images ->
 * transformer token streams (the pixel side of homr's parse_staffs).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Python source: homr/staff_parsing.py (parse_staffs).
 */
import type { GrayImage } from '../pre/types'
import type { StaffPrediction } from '../score/staffParsing'
import { prepareStaffImage } from './prepare'
import { ensureSameNumberOfStaffs, StaffRegions } from './regions'
import type { StaffDiagnostics, StaffStageInput, StaffStageResult, TokenTuple } from './types'

export * from './types'
export * from './numpyMath'
export * from './staffModel'
export * from './regions'
export * from './imageUtils'
export * from './dewarp'
export * from './prepare'

export type StaffPredictor = (
  image: GrayImage,
  info: { index: number; voice: number; system: number },
) => Promise<{ tokens: TokenTuple[]; eos: boolean; steps: number; encoderMs: number; decoderMs: number }>

export interface StaffStageOptions {
  onProgress?: (p: { phase: 'prepare' | 'predict'; index: number; total: number }) => void
}

const now = (): number => (typeof performance !== 'undefined' ? performance.now() : Date.now())

/** homr parse_staffs, pixel side. Empty staffs are kept (stage d drops them). */
export async function parseStaffsToPage(
  input: StaffStageInput,
  predict: StaffPredictor,
  options?: StaffStageOptions,
): Promise<StaffStageResult> {
  const { image } = input
  const selected = input.selectedStaff ?? -1
  const staffs = ensureSameNumberOfStaffs(input.multiStaffs, image.height).multiStaffs
  if (staffs.length === 0) return { page: { voices: [] }, staffs: [] }
  const voices = staffs[0].staffs.length
  const regions = new StaffRegions(staffs)

  let total = 0
  for (let voice = 0; voice < voices; voice++) {
    for (let si = 0; si < staffs.length; si++) if (!(selected >= 0 && si !== selected)) total++
  }

  const page: StaffStageResult['page'] = { voices: [] }
  const diagnostics: StaffDiagnostics[] = []
  let i = 0
  let done = 0
  for (let voice = 0; voice < voices; voice++) {
    const out: StaffPrediction[] = []
    for (let si = 0; si < staffs.length; si++) {
      if (selected >= 0 && si !== selected) {
        i++
        continue
      }
      options?.onProgress?.({ phase: 'prepare', index: done, total })
      const t0 = now()
      const prep = prepareStaffImage(staffs[si].staffs[voice], image, regions)
      const prepareMs = now() - t0
      options?.onProgress?.({ phase: 'predict', index: done, total })
      const r = await predict(prep.image, { index: i, voice, system: si })
      out.push({ isGrandstaff: prep.staff.isGrandstaff, symbols: r.tokens })
      diagnostics.push({
        index: i,
        voice,
        system: si,
        staffImageWidth: prep.staffImageWidth,
        staffImageHeight: prep.staffImageHeight,
        inputWidth: prep.image.width,
        inputHeight: prep.image.height,
        dewarped: prep.dewarped,
        steps: r.steps,
        symbols: r.tokens.length,
        eos: r.eos,
        prepareMs,
        encoderMs: r.encoderMs,
        decoderMs: r.decoderMs,
      })
      i++
      done++
    }
    page.voices.push(out)
  }
  return { page, staffs: diagnostics }
}
