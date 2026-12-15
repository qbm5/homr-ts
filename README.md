# homr-ts

Unofficial TypeScript / ONNX port of [homr](https://github.com/liebharc/homr)
(optical music recognition) that runs entirely in a browser Web Worker:
a photo or scan of sheet music in, MusicXML out. On the reference pages its
output is byte-identical to Python homr 0.6.2.

Not affiliated with or endorsed by the homr project.

## Licence

AGPL-3.0-only (see `LICENSE`), like homr itself. The homr ONNX models are
AGPL-3.0 too. If you host this engine for other people, you must offer them
this source, including your modifications.

## Install

```
npm install @qbm5/homr-ts
```

The package ships the built worker (`dist/homr-ts.worker.js`), `dist/manifest.json`,
the licence and the source. Copy `node_modules/@qbm5/homr-ts/dist/` to a folder your
site serves (for example `/engine/`); do not bundle the worker into your own code if
you want to keep the two programs separate. `npx homr-ts-models --dest <dir>` downloads
the models.

## Build

```
npm install
npm run build      # -> dist/homr-ts.worker.js, dist/manifest.json, dist/LICENSE
npm test
npm run typecheck
```

`npm run models` (or `npx homr-ts-models`) downloads homr's ONNX models from homr's GitHub release and
verifies them against the pinned sizes and hashes in `src/worker/modelPins.json`.

## Using it

The build is one ES-module worker file. A host page serves it together with the
model files and onnxruntime-web's wasm files, then talks to it with messages
(`src/worker/protocol.ts` is the reference):

```js
const worker = new Worker('/engine/homr-ts.worker.js', { type: 'module' })
worker.postMessage({
  type: 'init',
  modelBaseUrl: 'https://example.org/models-homr/', // segnet.onnx, encoder.onnx, decoder(_loop).onnx
  wasmPaths: 'https://example.org/ort/',           // onnxruntime-web wasm files
  numThreads: 4,
  forceWasm: false,
})
// replies: alive (heartbeat) | download | session | ready | init-error
worker.postMessage({ type: 'scan', id: 1, blob: imageFile, title: '' })
// replies: progress | result { musicxml, diagnostics } | scan-error
worker.postMessage({ type: 'cancel', id: 1 })
```

One page per `scan`, one at a time. Terminate the worker to free the models.
The wasm files under `wasmPaths` must come from the same onnxruntime-web version
the worker was built with (`onnxruntimeWeb` in `dist/manifest.json`).
Multithreaded WASM needs a cross-origin-isolated page (COOP/COEP headers).

A `scan` request may add `keepSlursAndTies: true` (since 0.2.0). homr removes
every slur and tie before it writes MusicXML; with this flag they stay, as
`<slur>` and `<tied>` notations. They are the model's raw marks: a start can
lack its stop, and most ties are reported as slurs, so clean them before use.
Without the flag the output is homr's.

## Layout

- `src/pre`, `src/detect`, `src/staff`, `src/transformer`, `src/score`: the port, stage by stage.
- `src/worker`: the Web Worker entry, model download/cache, sessions, message protocol.
- `tests`: unit and golden tests. A few need the models (`HOMR_MODELS_DIR`) or reference page images (`HOMR_SHEETS_DIR`) and skip without them.
- `scripts/port/scan.ts`: Node command-line scan (needs `onnxruntime-node` and the models).
- `tools`: Python scripts that dump reference data from Python homr (fixtures) and derive `decoder_loop.onnx`.
