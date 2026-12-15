/**
 * Public entry of the homr TS port (image -> MusicXML).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 */
export { scanPage, HomrScanError, mapHomrError } from './pipeline'
export type {
  HomrScanErrorCode,
  HomrSessions,
  ScanDiagnostics,
  ScanOptions,
  ScanPhase,
  ScanProgress,
  ScanResult,
} from './pipeline'
export { multiStaffsToData, staffToData } from './adapter'
export type { BgrImage, DecodedImage } from './pre/types'
export type { StaffDiagnostics } from './staff/types'
