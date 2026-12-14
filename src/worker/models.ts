/**
 * Model fetching for the homr worker: Cache API backed, streamed download
 * progress, missing-model (SPA HTML fallback) detection, and verification of
 * every file against the pins in ./modelPins.json (the same file
 * scripts/fetch-homr-models.mjs reads).
 *
 * Cache versioning: the cache is named `beatscribe-homr-models-<version>`
 * where <version> = the first 8 hex digits of each pinned sha256, in the fixed
 * order segnet, encoder, decoder, decoder_loop, joined with "-". Re-deriving
 * any model changes its pin and therefore the cache name, so stale bytes are
 * never served; `pruneOutdatedModelCaches` then deletes the old caches.
 *
 * Verification: size is checked on network fetches and on cache hits (a hit
 * with the wrong size is deleted and refetched). SHA-256 is checked on network
 * fetches only, before caching (measured in headless Edge: crypto.subtle.digest
 * of a 57 MB buffer takes ~30-40 ms, so it is cheap); cache entries were
 * verified before being put and the cache name is version-keyed.
 */
import type { HomrDecoderModel, HomrInitErrorCode, HomrModelName, HomrWorkerReply } from './protocol'
import pinsJson from './modelPins.json'

export interface HomrModelPin {
  size: number
  sha256: string
}
export type HomrModelPins = Record<string, HomrModelPin>

export const HOMR_MODEL_PINS: HomrModelPins = pinsJson as HomrModelPins
export const HOMR_MODEL_CACHE_PREFIX = 'beatscribe-homr-models-'
const CACHE_VERSION_ORDER = ['segnet.onnx', 'encoder.onnx', 'decoder.onnx', 'decoder_loop.onnx']

/** Deterministic cache name for a set of pins (see the header comment). */
export function homrModelCacheName(pins: HomrModelPins = HOMR_MODEL_PINS): string {
  const version = CACHE_VERSION_ORDER.map((f) => (pins[f]?.sha256 ?? '').slice(0, 8).padEnd(8, '0')).join('-')
  return HOMR_MODEL_CACHE_PREFIX + version
}
export const HOMR_MODEL_CACHE = homrModelCacheName()
export const HOMR_MODEL_NAMES: readonly HomrModelName[] = ['segnet', 'encoder', 'decoder']

export class HomrModelError extends Error {
  readonly code: HomrInitErrorCode
  /** True when the bytes did not match the pinned size/sha256 (not "missing"). */
  readonly pinMismatch: boolean
  constructor(code: HomrInitErrorCode, message: string, pinMismatch = false) {
    super(message)
    this.name = 'HomrModelError'
    this.code = code
    this.pinMismatch = pinMismatch
  }
}

/**
 * Deletes every model cache that is not the current one. Call once per worker
 * init before the first fetch. Never throws (a failure here must not fail a scan).
 */
export async function pruneOutdatedModelCaches(pins: HomrModelPins = HOMR_MODEL_PINS): Promise<string[]> {
  const deleted: string[] = []
  try {
    const current = homrModelCacheName(pins)
    for (const name of await caches.keys()) {
      if (!name.startsWith(HOMR_MODEL_CACHE_PREFIX) || name === current) continue
      try {
        if (await caches.delete(name)) deleted.push(name)
      } catch {
        /* keep going */
      }
    }
    console.info(
      deleted.length
        ? `[homr-worker] deleted outdated model caches: ${deleted.join(', ')} (current ${current})`
        : `[homr-worker] no outdated model caches (current ${current})`
    )
  } catch {
    /* Cache API unavailable */
  }
  return deleted
}

async function sha256Hex(bytes: Uint8Array): Promise<string | null> {
  const subtle = (globalThis as { crypto?: Crypto }).crypto?.subtle
  if (!subtle) return null // insecure context: size-only verification
  const d = new Uint8Array(await subtle.digest('SHA-256', bytes as BufferSource))
  let hex = ''
  for (const b of d) hex += b.toString(16).padStart(2, '0')
  return hex
}

function pinError(file: string, detail: string): HomrModelError {
  return new HomrModelError(
    'load-failed',
    `homr model "${file}" does not match its pin (${detail}) — re-run "npm run models:homr"`,
    true
  )
}

type DownloadReply = Extract<HomrWorkerReply, { type: 'download' }>

function missing(file: string, url: string): HomrModelError {
  return new HomrModelError(
    'models-missing',
    `homr model "${file}" not found at ${url} — run "npm run models:homr"`
  )
}

function looksLikeHtml(bytes: Uint8Array): boolean {
  return bytes.length > 0 && bytes[0] === 0x3c // '<'
}

async function openCache(name: string): Promise<Cache | null> {
  try {
    return await caches.open(name)
  } catch {
    return null // Cache API unavailable — plain fetch
  }
}

async function readCached(cache: Cache | null, url: string, pin: HomrModelPin | undefined): Promise<Uint8Array | null> {
  if (!cache) return null
  try {
    const hit = await cache.match(url)
    if (!hit) return null
    const bytes = new Uint8Array(await hit.arrayBuffer())
    if (bytes.length === 0 || looksLikeHtml(bytes) || (pin && bytes.length !== pin.size)) {
      console.warn(`[homr-worker] cached ${url} is invalid (${bytes.length} bytes); discarding`)
      await cache.delete(url)
      return null
    }
    return bytes
  } catch {
    return null
  }
}

/**
 * Derived decoder (homr's decoder wrapped in an ONNX Loop, built by
 * `npm run models:homr` via sidecar/tools/optimize_homr_decoder.py). Same
 * tokens, far fewer KV-cache copies; see scripts/homr-port/P1B_RESULTS.md.
 */
export const HOMR_LOOP_DECODER_FILE = 'decoder_loop.onnx'

/** The decoder: `decoder_loop.onnx` when served, else the original `decoder.onnx`. */
export async function fetchDecoder(
  baseUrl: string,
  emit: (r: DownloadReply) => void,
  pins: HomrModelPins = HOMR_MODEL_PINS
): Promise<{ bytes: Uint8Array; kind: HomrDecoderModel }> {
  try {
    return { bytes: await fetchModel('decoder', baseUrl, emit, HOMR_LOOP_DECODER_FILE, pins), kind: 'loop' }
  } catch (e) {
    // decoder_loop.onnx is optional: absent OR not matching its pin (stale/corrupt
    // derived file) both fall back to the original decoder.onnx.
    if (!(e instanceof HomrModelError) || !(e.code === 'models-missing' || e.pinMismatch)) throw e
    console.warn(
      e.pinMismatch
        ? `[homr-worker] ${HOMR_LOOP_DECODER_FILE} failed verification (${e.message}); using decoder.onnx (slower decoder loop)`
        : `[homr-worker] ${HOMR_LOOP_DECODER_FILE} not served; using decoder.onnx (slower decoder loop)`
    )
    return { bytes: await fetchModel('decoder', baseUrl, emit, undefined, pins), kind: 'step' }
  }
}

/** Fetch one model (cache first), posting throttled download progress. */
export async function fetchModel(
  model: HomrModelName,
  baseUrl: string,
  emit: (r: DownloadReply) => void,
  file = `${model}.onnx`,
  pins: HomrModelPins = HOMR_MODEL_PINS
): Promise<Uint8Array> {
  const url = `${baseUrl}${file}`
  const pin = pins[file]
  const cacheName = homrModelCacheName(pins)
  const label = file.replace(/\.onnx$/, '')
  const cache = await openCache(cacheName)

  const cached = await readCached(cache, url, pin)
  if (cached) {
    console.info(`[homr-worker] model ${label}: cache hit (${cacheName})`)
    emit({ type: 'download', model, loaded: cached.length, total: cached.length, fromCache: true })
    return cached
  }

  let resp: Response
  try {
    resp = await fetch(url)
  } catch (e) {
    throw new HomrModelError('load-failed', `homr model "${file}" download failed: ${(e as Error)?.message ?? e}`)
  }
  if (!resp.ok) throw missing(file, url)
  if ((resp.headers.get('content-type') ?? '').toLowerCase().includes('text/html')) throw missing(file, url)

  // With Content-Encoding (gzip/br from a production host) Content-Length is the
  // compressed size, so it can't be compared with the decoded byte count.
  const lenHeader = resp.headers.get('content-encoding') ? null : resp.headers.get('content-length')
  const expected = lenHeader ? Number(lenHeader) : 0
  const total = Number.isFinite(expected) ? expected : 0

  const chunks: Uint8Array[] = []
  let loaded = 0
  let lastPost = 0
  if (resp.body) {
    const reader = resp.body.getReader()
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      chunks.push(value)
      loaded += value.length
      const t = performance.now()
      if (t - lastPost >= 100) {
        lastPost = t
        emit({ type: 'download', model, loaded, total, fromCache: false })
      }
    }
  } else {
    const b = new Uint8Array(await resp.arrayBuffer())
    chunks.push(b)
    loaded = b.length
  }

  const bytes = new Uint8Array(loaded)
  let off = 0
  for (const c of chunks) {
    bytes.set(c, off)
    off += c.length
  }
  chunks.length = 0

  if (loaded === 0 || looksLikeHtml(bytes)) throw missing(file, url)
  if (total > 0 && loaded !== total) {
    throw new HomrModelError('load-failed', `homr model "${file}" truncated: got ${loaded} of ${total} bytes`)
  }
  if (pin && loaded !== pin.size) throw pinError(file, `size ${loaded} != pinned ${pin.size}`)
  let verified = 'size ok'
  if (pin) {
    const sum = await sha256Hex(bytes)
    if (sum !== null) {
      if (sum !== pin.sha256) throw pinError(file, `sha256 ${sum.slice(0, 12)}… != pinned ${pin.sha256.slice(0, 12)}…`)
      verified = 'size + sha256 ok'
    }
  }
  emit({ type: 'download', model, loaded, total: total || loaded, fromCache: false })
  console.info(`[homr-worker] model ${label}: downloaded + verified (${verified}), caching in ${cacheName}`)

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(bytes.slice(), { headers: { 'content-type': 'application/octet-stream' } })
      )
    } catch (e) {
      console.warn(`[homr-worker] could not cache ${file}`, e)
    }
  }
  return bytes
}
