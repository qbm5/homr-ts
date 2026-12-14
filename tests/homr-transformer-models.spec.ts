import { describe, it, expect } from 'vitest'
import * as fs from 'node:fs'
import * as path from 'node:path'
import { createRequire } from 'node:module'
import { createStaff2Score } from '../src/transformer'

const modelsDir = process.env.HOMR_MODELS_DIR
const dumpDir = process.env.HOMR_SPIKE_DUMP
const run = modelsDir && dumpDir ? describe : describe.skip

run('homr transformer vs Python dump (onnxruntime-node)', () => {
  it(
    'tokens identical on all staffs, fetchSubset true and false',
    async () => {
      const ort: any = createRequire(import.meta.url)('onnxruntime-node')
      const encoder = await ort.InferenceSession.create(path.join(modelsDir!, 'encoder.onnx'))
      const decoder = await ort.InferenceSession.create(path.join(modelsDir!, 'decoder.onnx'))
      const lines: string[] = []
      const timing: Record<string, { ms: number; steps: number }> = {
        'subset=true': { ms: 0, steps: 0 },
        'subset=false': { ms: 0, steps: 0 },
      }
      let staffsChecked = 0
      for (const img of ['test1', 'test2']) {
        const dir = path.join(dumpDir!, img)
        const meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8'))
        for (const st of meta.staffs) {
          const [h, w] = st.shape
          const data = new Uint8Array(fs.readFileSync(path.join(dir, st.file)))
          const sym = JSON.parse(fs.readFileSync(path.join(dir, st.symbolsFile), 'utf8'))
          const py = sym.steps.map((s: any) => [s.rhythmIdx, s.pitchIdx, s.liftIdx, s.articulationIdx, s.positionIdx])
          for (const fetchSubset of [true, false]) {
            const s2s = createStaff2Score(ort, { encoder, decoder }, { fetchSubset })
            const r = await s2s.predict({ data, width: w, height: h })
            let first = ''
            const n = Math.min(py.length, r.tokens.length)
            for (let i = 0; i < n && !first; i++)
              for (let k = 0; k < 5; k++)
                if (py[i][k] !== r.tokens[i][k]) {
                  first = `step ${i} head ${k}: py ${py[i][k]} js ${r.tokens[i][k]}`
                  break
                }
            if (!first && py.length !== r.tokens.length) first = `length py ${py.length} js ${r.tokens.length}`
            lines.push(`${img} staff ${st.index} subset=${fetchSubset}: ${first || 'IDENTICAL'} eos py=${sym.eos} js=${r.eos} steps=${r.steps}`)
            expect(first, `${img} staff ${st.index} subset=${fetchSubset}`).toBe('')
            expect(r.eos).toBe(sym.eos)
            expect(r.steps).toBe(sym.numSteps)
            if (img === 'test2') {
              const t = timing[`subset=${fetchSubset}`]
              t.ms += r.decoderMs
              t.steps += r.steps
            }
          }
          staffsChecked++
        }
      }
      for (const [k, t] of Object.entries(timing)) lines.push(`test2 decoder ${k}: ${(t.ms / t.steps).toFixed(2)} ms/step over ${t.steps} steps`)
      console.log(lines.join('\n'))
      expect(staffsChecked).toBe(8)
    },
    900_000
  )
})
