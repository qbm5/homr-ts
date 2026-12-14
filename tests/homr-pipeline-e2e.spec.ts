/**
 * homr TS port end to end (scanPage) on Sheets/test1.png with the real models
 * in onnxruntime-node, byte-compared with homr 0.6.2's MusicXML for that image
 * (tests/fixtures/homr-score/test1/expected.musicxml, LF line endings, title
 * OCR off). Gated: set HOMR_MODELS_DIR to the folder holding segnet.onnx,
 * encoder.onnx and decoder.onnx (e.g. public/models-homr). ~15 s on CPU.
 */
import * as fs from 'node:fs'
import * as path from 'node:path'
import { createRequire } from 'node:module'
import { describe, expect, it } from 'vitest'
import { scanPage, type ScanProgress } from '../src/index'

const modelsDir = process.env.HOMR_MODELS_DIR ?? ''
// Folder with the reference page images (test1.png, ...); not shipped with the repo.
const sheetsDir = process.env.HOMR_SHEETS_DIR ?? ''

describe.skipIf(!modelsDir || !sheetsDir)('homr scanPage end to end (onnxruntime-node)', () => {
  it('test1.png -> MusicXML byte-identical to homr', async () => {
    const ort = createRequire(import.meta.url)('onnxruntime-node')
    const load = (n: string) => ort.InferenceSession.create(path.join(modelsDir, `${n}.onnx`), { executionProviders: ['cpu'] })
    const [segnet, encoder, decoder] = await Promise.all([load('segnet'), load('encoder'), load('decoder')])
    const { PNG } = createRequire(import.meta.url)('pngjs') // untyped (no @types/pngjs)
    const png = PNG.sync.read(fs.readFileSync(path.join(sheetsDir, 'test1.png')))
    const progress: ScanProgress[] = []
    const { musicxml, diagnostics } = await scanPage(
      { data: png.data, width: png.width, height: png.height, channels: 4 },
      { ort, sessions: { segnet, encoder, decoder }, title: '', eol: '\n', onProgress: (p) => progress.push(p) },
    )
    const expected = fs.readFileSync(path.join(__dirname, 'fixtures', 'homr-score', 'test1', 'expected.musicxml'), 'utf8')
    expect(musicxml === expected).toBe(true)
    expect(diagnostics.staffCount).toBe(3)
    expect(diagnostics.decoderSteps).toBe(70)
    const fr = progress.map((p) => p.fraction)
    expect(fr.every((f, i) => i === 0 || f >= fr[i - 1])).toBe(true)
    expect(progress[progress.length - 1]).toMatchObject({ phase: 'done', fraction: 1 })
    expect(new Set(progress.map((p) => p.phase))).toEqual(
      new Set(['preprocess', 'segnet', 'postprocess', 'detect', 'staff-prepare', 'staff-encode', 'staff-decode', 'musicxml', 'done']),
    )
  }, 180_000)
})
