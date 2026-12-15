/**
 * Node CLI for the homr TS port end to end (src/core/omr/homr/pipeline.ts).
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0.
 *
 *   npx tsx scripts/homr-port/scan.ts <image> <out.musicxml> [--eol crlf|lf] [--json diag.json]
 *       [--models public/models-homr] [--title ""] [--decode auto|pngjs|cv2]
 *       [--rgba <file.rgba> --size WxH] [--slurs]
 *
 * --slurs keeps slur/tie marks (ScanOptions.keepSlursAndTies; not homr's output).
 *
 * Decoding (the pixels must equal cv2.imread's for parity):
 *   PNG  -> pngjs (RGBA; alpha dropped, not composited = cv2 IMREAD_COLOR).
 *   JPEG -> cv2.imread in the sidecar venv (C:\Dev\Music\sidecar\.venv), raw BGR
 *           piped to Node. No JPEG decoder is installed in node_modules; this is
 *           the same pixel source pre-check.ts uses for JPEGs (Python's decoded
 *           pixels). Edge's createImageBitmap/canvas decode of Sheets/gf.jpg was
 *           measured identical to cv2.imread (see E2E_RESULTS.md).
 *   --rgba feeds externally decoded raw RGBA (e.g. a browser decode) instead.
 * Default --eol is crlf (what homr writes on Windows).
 */
import * as ort from 'onnxruntime-node'
import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'
import { PNG } from 'pngjs'
import { scanPage, HomrScanError, type ScanProgress } from '../../src/index'
import type { BgrImage, DecodedImage } from '../../src/index'

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..', '..')
const VENV_PY = path.join(process.env.HOMR_VENV ?? path.join(REPO, '.venv'), 'Scripts', 'python.exe')

interface Args {
  image: string
  out: string
  eol: '\n' | '\r\n'
  json: string
  models: string
  title: string
  decode: 'auto' | 'pngjs' | 'cv2'
  rgba: string
  size: string
  slurs: boolean
}

function parseArgs(argv: string[]): Args {
  const a: Args = { image: '', out: '', eol: '\r\n', json: '', models: path.join(REPO, 'models'), title: '', decode: 'auto', rgba: '', size: '', slurs: false }
  const pos: string[] = []
  for (let i = 0; i < argv.length; i++) {
    const v = argv[i]
    if (v === '--eol') {
      const e = argv[++i]
      if (e !== 'crlf' && e !== 'lf') throw new Error('--eol crlf|lf')
      a.eol = e === 'crlf' ? '\r\n' : '\n'
    } else if (v === '--json') a.json = argv[++i]
    else if (v === '--models') a.models = argv[++i]
    else if (v === '--title') a.title = argv[++i] ?? ''
    else if (v === '--decode') a.decode = argv[++i] as Args['decode']
    else if (v === '--rgba') a.rgba = argv[++i]
    else if (v === '--size') a.size = argv[++i]
    else if (v === '--slurs') a.slurs = true
    else if (v.startsWith('--')) throw new Error(`unknown option ${v}`)
    else pos.push(v)
  }
  if (pos.length !== 2) throw new Error('usage: scan.ts <image> <out.musicxml> [--eol crlf|lf] [--json diag.json] [--models dir] [--title t] [--decode auto|pngjs|cv2] [--rgba f --size WxH]')
  ;[a.image, a.out] = pos
  if (!['auto', 'pngjs', 'cv2'].includes(a.decode)) throw new Error('--decode auto|pngjs|cv2')
  return a
}

/** cv2.imread(path) (IMREAD_COLOR) in the sidecar venv -> BGR. */
export function decodeWithCv2(image: string): BgrImage {
  const code =
    'import sys,cv2\n' +
    'im=cv2.imread(sys.argv[1])\n' +
    'assert im is not None and im.ndim==3 and im.dtype=="uint8"\n' +
    'sys.stdout.write("%d %d\\n"%(im.shape[1],im.shape[0])); sys.stdout.flush()\n' +
    'sys.stdout.buffer.write(im.tobytes())\n'
  const buf = execFileSync(VENV_PY, ['-I', '-c', code, path.resolve(image)], { maxBuffer: 1 << 30 })
  const nl = buf.indexOf(10)
  const [w, h] = buf.subarray(0, nl).toString('ascii').trim().split(' ').map(Number)
  const data = new Uint8Array(buf.subarray(nl + 1))
  if (data.length !== w * h * 3) throw new Error(`cv2 decode: ${data.length} bytes != ${w}x${h}x3`)
  return { data, width: w, height: h }
}

export function decodeImage(image: string, decode: Args['decode'] = 'auto'): { input: DecodedImage | { bgr: BgrImage }; decoder: string } {
  const isPng = path.extname(image).toLowerCase() === '.png'
  if (decode === 'cv2' || (decode === 'auto' && !isPng)) return { input: { bgr: decodeWithCv2(image) }, decoder: 'cv2.imread (sidecar venv)' }
  const png = PNG.sync.read(fs.readFileSync(image))
  return { input: { data: png.data, width: png.width, height: png.height, channels: 4 }, decoder: 'pngjs' }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const t0 = performance.now()
  let input: DecodedImage | { bgr: BgrImage }
  let decoder: string
  if (args.rgba) {
    const [w, h] = args.size.split('x').map(Number)
    const data = new Uint8Array(fs.readFileSync(args.rgba))
    if (!(w > 0 && h > 0) || data.length !== w * h * 4) throw new Error(`--rgba needs --size WxH matching the file (${data.length} bytes)`)
    input = { data, width: w, height: h, channels: 4 }
    decoder = `raw RGBA ${path.basename(args.rgba)}`
  } else ({ input, decoder } = decodeImage(args.image, args.decode))
  const decodeMs = performance.now() - t0

  const t1 = performance.now()
  const opts: ort.InferenceSession.SessionOptions = { executionProviders: ['cpu'] }
  const segnet = await ort.InferenceSession.create(path.join(args.models, 'segnet.onnx'), opts)
  const encoder = await ort.InferenceSession.create(path.join(args.models, 'encoder.onnx'), opts)
  const decoderS = await ort.InferenceSession.create(path.join(args.models, 'decoder.onnx'), opts)
  const sessionMs = performance.now() - t1
  const rssAfterSessions = process.memoryUsage().rss

  const progress: { phase: string; fraction: number }[] = []
  let lastPhase = ''
  let monotonic = true
  let prevF = -1
  const onProgress = (p: ScanProgress) => {
    if (p.fraction < prevF) monotonic = false
    prevF = p.fraction
    if (p.phase !== lastPhase) {
      progress.push({ phase: p.phase, fraction: +p.fraction.toFixed(4) })
      lastPhase = p.phase
    }
  }
  try {
    const r = await scanPage(input, {
      ort: ort as never,
      sessions: { segnet, encoder, decoder: decoderS },
      title: args.title,
      eol: args.eol,
      keepSlursAndTies: args.slurs,
      onProgress,
    })
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true })
    fs.writeFileSync(args.out, r.musicxml)
    const ru = process.resourceUsage()
    const d = r.diagnostics
    const summary = {
      ok: true,
      image: path.resolve(args.image),
      decoder,
      decodeMs,
      sessionMs,
      ...d,
      progressPhases: progress,
      progressMonotonic: monotonic,
      memory: { maxRssMB: +(ru.maxRSS / 1024).toFixed(1), rssAfterSessionsMB: +(rssAfterSessions / 2 ** 20).toFixed(1) },
    }
    if (args.json) fs.writeFileSync(args.json, JSON.stringify(summary, null, 1))
    const f = (n: number) => n.toFixed(0)
    console.log(
      `${path.basename(args.image)}: ${d.staffCount} staffs, ${d.decoderSteps} decoder steps, total ${f(d.ms.total)} ms ` +
        `(pre ${f(d.ms.preprocess)}, segnet ${f(d.ms.segnet)} [${d.segnetWindows} win], post ${f(d.ms.postprocess)}, detect ${f(d.ms.detect)}, ` +
        `prepare ${f(d.ms['staff-prepare'])}, encoder ${f(d.ms['staff-encode'])}, decoder ${f(d.ms['staff-decode'])}, xml ${f(d.ms.musicxml)}); ` +
        `decode ${f(decodeMs)} ms (${decoder}), sessions ${f(sessionMs)} ms, maxRSS ${summary.memory.maxRssMB} MB`,
    )
  } catch (e) {
    const err = e instanceof HomrScanError ? { code: e.code, message: e.message } : { code: 'error', message: String(e) }
    if (args.json) fs.writeFileSync(args.json, JSON.stringify({ ok: false, image: path.resolve(args.image), decoder, error: err }, null, 1))
    console.error(`${path.basename(args.image)}: FAILED ${err.code}: ${err.message}`)
    process.exit(1)
  }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]).toLowerCase().endsWith(path.join('port', 'scan.ts'))
if (isMain) {
  main().catch((e) => {
    console.error(e)
    process.exit(2)
  })
}
