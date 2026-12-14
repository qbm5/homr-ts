/**
 * Golden e2e parity of the homr stage-(b) TS port against the Python dumps
 * (sidecar/tools/dump_homr_detect.py). Gated: set HOMR_GOLDEN_DIR to a folder of per-image dumps
 * (or one dump). The isolated, per-step checks live in scripts/homr-port/detect-check.ts.
 */
import * as fs from 'node:fs'
import * as path from 'node:path'
import { describe, expect, it } from 'vitest'
import { detectStaffs } from '../src/detect/detect'
import {
  TraceRecorder,
  compareDetect,
  compareError,
  compareImages,
  inputPredictionsFrom,
  type DetectDump,
  type DumpMeta,
} from '../src/detect/serialize'

const root = process.env.HOMR_GOLDEN_DIR ?? ''

function dumpDirs(): string[] {
  if (!root) return []
  if (fs.existsSync(path.join(root, 'meta.json'))) return [root]
  return fs
    .readdirSync(root)
    .map((d) => path.join(root, d))
    .filter((d) => fs.existsSync(path.join(d, 'meta.json')))
}

describe.skipIf(!process.env.HOMR_GOLDEN_DIR)('homr detect golden (e2e)', () => {
  for (const dir of dumpDirs()) {
    it(path.basename(dir), () => {
      const meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8')) as DumpMeta
      const py = JSON.parse(fs.readFileSync(path.join(dir, 'detect.json'), 'utf8')) as DetectDump
      const load = (n: string) => {
        const b = fs.readFileSync(path.join(dir, meta.arrays[n].file))
        return new Uint8Array(b.buffer, b.byteOffset, b.byteLength)
      }
      const preds = inputPredictionsFrom(meta, load)
      const rec = new TraceRecorder()
      let thrown: unknown = null
      try {
        detectStaffs(preds, { trace: rec.trace })
      } catch (e) {
        thrown = e
      }
      if (meta.error) {
        expect(thrown, 'TS must fail like Python').not.toBeNull()
        const r = compareError(meta.error, thrown)
        expect(r.text).toMatch(/^same failure/)
      } else {
        expect(thrown).toBeNull()
      }
      const diffs: string[] = []
      for (const { name, cmp } of compareDetect(rec.result(), py)) {
        if (cmp.status !== 'identical' && cmp.status !== 'n/a') diffs.push(`${name}: ${cmp.text}`)
      }
      for (const n of ['bar_line_img', 'brace_dot_img']) {
        if (!meta.arrays[n] && !rec.images[n]) continue
        const c = compareImages(rec.images[n]?.data, meta.arrays[n] ? load(n) : undefined)
        if (c.status !== 'identical') diffs.push(`${n}: ${c.text}`)
      }
      expect(diffs).toEqual([])
    }, 600_000)
  }
})
