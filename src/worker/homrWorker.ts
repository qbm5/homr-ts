/// <reference lib="webworker" />
/**
 * homr Web Worker: fetch/cache the models, create sessions, scan pages.
 * Protocol: ./protocol.ts. Client: ../../homrBrowserClient.ts.
 */
import * as ort from 'onnxruntime-web'
import { HomrScanError, scanPage } from '../index'
import type { HomrSessions, ScanOptions, ScanPhase } from '../index'
import { decodeImage } from './decode'
import { fetchDecoder, fetchModel, HomrModelError, HOMR_MODEL_NAMES, pruneOutdatedModelCaches } from './models'
import { HOMR_HEARTBEAT_MS } from './protocol'
import type {
  HomrDecoderModel,
  HomrInitRequest,
  HomrModelName,
  HomrProvider,
  HomrScanRequest,
  HomrWorkerReply,
  HomrWorkerRequest,
} from './protocol'
import { backendLabel, createSession, webgpuAvailable } from './sessions'

const post = (m: HomrWorkerReply): void => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m)

// Liveness heartbeat for the client's stall watchdog (see protocol.ts `alive`).
setInterval(() => post({ type: 'alive' }), HOMR_HEARTBEAT_MS)

let sessions: HomrSessions | null = null
let initStarted = false
let numThreads = 1
let running: { id: number; ac: AbortController } | null = null

async function init(req: HomrInitRequest): Promise<void> {
  if (initStarted) return
  initStarted = true
  try {
    ort.env.wasm.wasmPaths = req.wasmPaths
    // Threads need SharedArrayBuffer, i.e. a cross-origin-isolated context
    // (the host must send COOP/COEP). Without it onnxruntime would warn and
    // run single-threaded anyway; ask for 1 so the reported count is true.
    numThreads = self.crossOriginIsolated ? req.numThreads : 1
    ort.env.wasm.numThreads = numThreads

    await pruneOutdatedModelCaches() // never throws
    const t0 = performance.now()
    const bytes: Partial<Record<HomrModelName, Uint8Array>> = {}
    let decoderModel: HomrDecoderModel = 'step'
    for (const name of HOMR_MODEL_NAMES) {
      if (name === 'decoder') {
        const d = await fetchDecoder(req.modelBaseUrl, post)
        bytes[name] = d.bytes
        decoderModel = d.kind
      } else {
        bytes[name] = await fetchModel(name, req.modelBaseUrl, post)
      }
    }
    const fetchMs = performance.now() - t0

    const useGpu = !req.forceWasm && (await webgpuAvailable())
    const t1 = performance.now()
    const providers = {} as Record<HomrModelName, HomrProvider>
    const made = {} as Record<HomrModelName, ort.InferenceSession>
    for (const name of HOMR_MODEL_NAMES) {
      post({ type: 'session', model: name })
      const r = await createSession(name, bytes[name]!, useGpu)
      made[name] = r.session
      providers[name] = r.provider
      delete bytes[name] // drop the buffer reference
    }
    const sessionsMs = performance.now() - t1

    // ort-web's namespace/session types are structurally the onnxruntime-common ones.
    sessions = made as unknown as HomrSessions
    post({
      type: 'ready',
      backend: backendLabel(providers),
      providers,
      ms: { fetch: fetchMs, sessions: sessionsMs },
      numThreads,
      decoderModel,
    })
  } catch (e) {
    if (e instanceof HomrModelError) {
      post({ type: 'init-error', code: e.code, message: e.message })
    } else {
      post({ type: 'init-error', code: 'load-failed', message: (e as Error)?.message ?? String(e) })
    }
  }
}

async function scan(req: HomrScanRequest): Promise<void> {
  const { id } = req
  if (running || !sessions) {
    post({ type: 'scan-error', id, code: 'failed', message: running ? 'busy' : 'engine not ready' })
    return
  }
  const ac = new AbortController()
  running = { id, ac }
  try {
    const decoded = await decodeImage(req.blob)
    if (ac.signal.aborted) throw new DOMException('The scan was aborted', 'AbortError')
    let lastPhase: ScanPhase | null = null
    let lastPost = 0
    const res = await scanPage(decoded.image, {
      // narrow cast: ort-web's namespace is a superset of onnxruntime-common's
      ort: ort as unknown as ScanOptions['ort'],
      sessions,
      title: req.title,
      eol: '\n',
      keepSlursAndTies: req.keepSlursAndTies === true,
      signal: ac.signal,
      onProgress: (p) => {
        const t = performance.now()
        if (p.phase === lastPhase && t - lastPost < 125) return
        lastPhase = p.phase
        lastPost = t
        post({ type: 'progress', id, ...p })
      },
    })
    post({
      type: 'result',
      id,
      musicxml: res.musicxml,
      diagnostics: res.diagnostics,
      decodeMs: decoded.ms,
      width: decoded.width,
      height: decoded.height,
    })
  } catch (e) {
    if (e instanceof HomrScanError) {
      post({ type: 'scan-error', id, code: e.code, message: e.message })
    } else if (ac.signal.aborted || (e as Error)?.name === 'AbortError') {
      post({ type: 'scan-error', id, code: 'aborted', message: 'The scan was aborted' })
    } else {
      post({ type: 'scan-error', id, code: 'failed', message: (e as Error)?.message ?? String(e) })
    }
  } finally {
    running = null
  }
}

self.addEventListener('message', (ev: MessageEvent<HomrWorkerRequest>) => {
  const m = ev.data
  if (m.type === 'init') void init(m)
  else if (m.type === 'scan') void scan(m)
  else if (m.type === 'cancel') {
    if (running && running.id === m.id) running.ac.abort()
  }
})
