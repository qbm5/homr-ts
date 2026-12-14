/// <reference types="vitest/config" />
/**
 * Builds the engine as ONE standalone Web Worker file:
 *   <outDir>/homr-web.worker.js   (ES module worker)
 *   <outDir>/manifest.json        (name, version, licence, source, model pins)
 *   <outDir>/LICENSE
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
const SOURCE_URL = 'https://github.com/qbm5/homr-web'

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
        entryFileNames: 'homr-web.worker.js',
        inlineDynamicImports: true,
        banner: `/*! ${pkg.name} ${pkg.version} | AGPL-3.0-only | source: ${SOURCE_URL} | derived from homr (https://github.com/liebharc/homr) */`,
      },
    },
  },
  plugins: [
    {
      name: 'homr-web-notices',
      closeBundle() {
        if (!fs.existsSync(outDir)) return
        // onnxruntime-web references its wasm through `new URL(..., import.meta.url)`,
        // so the bundler emits a copy. The host passes `wasmPaths` at init and serves
        // the runtime files itself; the copy is never requested.
        fs.rmSync(path.join(outDir, 'assets'), { recursive: true, force: true })
        fs.copyFileSync(path.join(here, 'LICENSE'), path.join(outDir, 'LICENSE'))
        const pins = JSON.parse(fs.readFileSync(path.join(here, 'src/worker/modelPins.json'), 'utf8'))
        fs.writeFileSync(
          path.join(outDir, 'manifest.json'),
          JSON.stringify(
            { name: pkg.name, version: pkg.version, license: pkg.license, source: SOURCE_URL, worker: 'homr-web.worker.js', onnxruntimeWeb: ortVersion, models: pins },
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
