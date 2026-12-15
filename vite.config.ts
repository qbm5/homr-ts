/// <reference types="vitest/config" />
/**
 * Builds the engine as ONE standalone Web Worker file:
 *   <outDir>/homr-ts.worker.js   (ES module worker)
 *   <outDir>/manifest.json        (name, version, licence, source, model pins)
 *   <outDir>/LICENSE, LICENSE_EXCEPTION.md, NOTICE.md, licenses/
 *
 * outDir is ./dist; override with ENGINE_OUT (e.g. a host app's public/engine).
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

const here = path.dirname(fileURLToPath(import.meta.url))
const outDir = process.env.ENGINE_OUT ? path.resolve(process.env.ENGINE_OUT) : path.join(here, 'dist')
const pkg = JSON.parse(fs.readFileSync(path.join(here, 'package.json'), 'utf8'))
const ortVersion = JSON.parse(fs.readFileSync(path.join(here, 'node_modules/onnxruntime-web/package.json'), 'utf8')).version
const SOURCE_URL = 'https://github.com/qbm5/homr-ts'
const BANNER = `/*! ${pkg.name} ${pkg.version} | AGPL-3.0-only with the homr app permission (LICENSE_EXCEPTION.md) | source: ${SOURCE_URL} | derived from homr (https://github.com/liebharc/homr) | third-party notices: NOTICE.md */`

export default defineConfig({
  root: here,
  publicDir: false,
  build: {
    outDir,
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: {
      input: path.join(here, 'src/worker/homrWorker.ts'),
      output: {
        format: 'es',
        entryFileNames: 'homr-ts.worker.js',
        inlineDynamicImports: true,
        banner: BANNER,
      },
    },
  },
  plugins: [
    {
      name: 'homr-ts-notices',
      closeBundle() {
        if (!fs.existsSync(outDir)) return
        // onnxruntime-web references its wasm through `new URL(..., import.meta.url)`,
        // so the bundler emits a copy. The host passes `wasmPaths` at init and serves
        // the runtime files itself; the copy is never requested.
        fs.rmSync(path.join(outDir, 'assets'), { recursive: true, force: true })
        // The minifier drops the output banner, so the notice is put back as the
        // worker's first line here (NOTICE.md and the README point at it).
        const workerFile = path.join(outDir, 'homr-ts.worker.js')
        const workerCode = fs.readFileSync(workerFile, 'utf8')
        if (!workerCode.startsWith(BANNER)) fs.writeFileSync(workerFile, BANNER + '\n' + workerCode)
        for (const f of ['LICENSE', 'LICENSE_EXCEPTION.md', 'NOTICE.md']) fs.copyFileSync(path.join(here, f), path.join(outDir, f))
        fs.cpSync(path.join(here, 'licenses'), path.join(outDir, 'licenses'), { recursive: true })
        const pins = JSON.parse(fs.readFileSync(path.join(here, 'src/worker/modelPins.json'), 'utf8'))
        fs.writeFileSync(
          path.join(outDir, 'manifest.json'),
          JSON.stringify(
            { name: pkg.name, version: pkg.version, license: pkg.license, licenseException: 'LICENSE_EXCEPTION.md', notices: 'NOTICE.md', modelsLicense: 'CC-BY-SA-4.0', source: SOURCE_URL, worker: 'homr-ts.worker.js', onnxruntimeWeb: ortVersion, models: pins },
            null,
            2,
          ) + '\n',
        )
      },
    },
  ],
  test: {
    environment: 'node',
    include: ['tests/**/*.spec.ts'],
  },
})
