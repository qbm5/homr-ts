import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createHash } from 'node:crypto'
import {
  fetchDecoder,
  fetchModel,
  HOMR_MODEL_CACHE,
  HOMR_MODEL_PINS,
  HomrModelError,
  homrModelCacheName,
  pruneOutdatedModelCaches,
  type HomrModelPins,
} from '../src/worker/models'

const sha = (b: Uint8Array) => createHash('sha256').update(b).digest('hex')
const bytesOf = (n: number, fill: number) => new Uint8Array(n).fill(fill)

const SEG = bytesOf(100, 7)
const ENC = bytesOf(120, 8)
const DEC = bytesOf(140, 9)
const LOOP = bytesOf(130, 10)
const PINS: HomrModelPins = {
  'segnet.onnx': { size: SEG.length, sha256: sha(SEG) },
  'encoder.onnx': { size: ENC.length, sha256: sha(ENC) },
  'decoder.onnx': { size: DEC.length, sha256: sha(DEC) },
  'decoder_loop.onnx': { size: LOOP.length, sha256: sha(LOOP) },
}
const BASE = 'http://x/models/'

/** In-memory Cache API fake. */
function installFakeCaches() {
  const stores = new Map<string, Map<string, Uint8Array>>()
  const fake = {
    stores,
    async keys() {
      return [...stores.keys()]
    },
    async delete(name: string) {
      return stores.delete(name)
    },
    async open(name: string) {
      if (!stores.has(name)) stores.set(name, new Map())
      const m = stores.get(name)!
      return {
        async match(url: string) {
          const b = m.get(url)
          return b ? new Response(b.slice()) : undefined
        },
        async put(url: string, resp: Response) {
          m.set(url, new Uint8Array(await resp.arrayBuffer()))
        },
        async delete(url: string) {
          return m.delete(url)
        },
      }
    },
  }
  vi.stubGlobal('caches', fake)
  return fake
}

/** Fake fetch serving `files` (file name -> bytes); anything else is a 404. */
function installFakeFetch(files: Record<string, Uint8Array>) {
  const calls: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      calls.push(url)
      const b = files[url.slice(BASE.length)]
      if (!b) return new Response('nope', { status: 404 })
      return new Response(b.slice(), { headers: { 'content-type': 'application/octet-stream' } })
    })
  )
  return calls
}

const emit = () => {}
const NAME = homrModelCacheName(PINS)

beforeEach(() => {
  vi.spyOn(console, 'info').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('homrModelCacheName', () => {
  it('is stable and derived from the first 8 hex of each pinned sha256', () => {
    expect(homrModelCacheName(PINS)).toBe(homrModelCacheName({ ...PINS }))
    const hex = (f: string) => PINS[f].sha256.slice(0, 8)
    expect(NAME).toBe(
      `beatscribe-homr-models-${hex('segnet.onnx')}-${hex('encoder.onnx')}-${hex('decoder.onnx')}-${hex('decoder_loop.onnx')}`
    )
    expect(HOMR_MODEL_CACHE).toBe(homrModelCacheName(HOMR_MODEL_PINS))
  })
  it('changes when any pin changes', () => {
    for (const f of Object.keys(PINS)) {
      const changed = { ...PINS, [f]: { ...PINS[f], sha256: 'ffffffff' + PINS[f].sha256.slice(8) } }
      expect(homrModelCacheName(changed)).not.toBe(NAME)
    }
  })
})

describe('pruneOutdatedModelCaches', () => {
  it('deletes outdated model caches, keeps the current one and unrelated ones', async () => {
    const c = installFakeCaches()
    await c.open('beatscribe-homr-models-v1')
    await c.open('beatscribe-homr-models-deadbeef')
    await c.open(NAME)
    await c.open('something-else')
    const deleted = await pruneOutdatedModelCaches(PINS)
    expect(deleted.sort()).toEqual(['beatscribe-homr-models-deadbeef', 'beatscribe-homr-models-v1'])
    expect([...c.stores.keys()].sort()).toEqual([NAME, 'something-else'].sort())
  })
  it('never throws when the Cache API fails or is missing', async () => {
    vi.stubGlobal('caches', {
      keys: async () => {
        throw new Error('boom')
      },
    })
    await expect(pruneOutdatedModelCaches(PINS)).resolves.toEqual([])
    vi.stubGlobal('caches', undefined)
    await expect(pruneOutdatedModelCaches(PINS)).resolves.toEqual([])
  })
})

describe('fetchModel verification', () => {
  it('downloads, verifies, caches; the second call is a cache hit without fetch', async () => {
    const c = installFakeCaches()
    const calls = installFakeFetch({ 'segnet.onnx': SEG })
    expect(await fetchModel('segnet', BASE, emit, undefined, PINS)).toEqual(SEG)
    expect(calls).toHaveLength(1)
    expect(c.stores.get(NAME)!.has(BASE + 'segnet.onnx')).toBe(true)
    expect(await fetchModel('segnet', BASE, emit, undefined, PINS)).toEqual(SEG)
    expect(calls).toHaveLength(1)
    const lines = (console.info as any).mock.calls.map((a: unknown[]) => String(a[0]))
    expect(lines.some((l: string) => l.includes('model segnet: downloaded + verified'))).toBe(true)
    expect(lines.some((l: string) => l.includes(`model segnet: cache hit (${NAME})`))).toBe(true)
  })

  it('deletes a cache hit with the wrong size and refetches', async () => {
    const c = installFakeCaches()
    ;(await c.open(NAME)).put(BASE + 'segnet.onnx', new Response(bytesOf(5, 1)))
    const calls = installFakeFetch({ 'segnet.onnx': SEG })
    expect(await fetchModel('segnet', BASE, emit, undefined, PINS)).toEqual(SEG)
    expect(calls).toHaveLength(1)
    expect(c.stores.get(NAME)!.get(BASE + 'segnet.onnx')).toEqual(SEG)
  })

  it('rejects network bytes with the wrong size and does not cache them', async () => {
    const c = installFakeCaches()
    installFakeFetch({ 'segnet.onnx': bytesOf(SEG.length + 1, 7) })
    const err = await fetchModel('segnet', BASE, emit, undefined, PINS).catch((e) => e)
    expect(err).toBeInstanceOf(HomrModelError)
    expect(err.code).toBe('load-failed')
    expect(err.message).toContain('npm run models:homr')
    expect(c.stores.get(NAME)?.size ?? 0).toBe(0)
  })

  it('rejects a sha256 mismatch (right size) and does not cache it', async () => {
    const c = installFakeCaches()
    installFakeFetch({ 'segnet.onnx': bytesOf(SEG.length, 99) })
    const err = await fetchModel('segnet', BASE, emit, undefined, PINS).catch((e) => e)
    expect(err).toBeInstanceOf(HomrModelError)
    expect(err.code).toBe('load-failed')
    expect(err.message).toContain('sha256')
    expect(c.stores.get(NAME)?.size ?? 0).toBe(0)
  })

  it('keeps the missing-model handling', async () => {
    installFakeCaches()
    installFakeFetch({})
    const err = await fetchModel('segnet', BASE, emit, undefined, PINS).catch((e) => e)
    expect(err.code).toBe('models-missing')
  })
})

describe('fetchDecoder', () => {
  it('uses decoder_loop.onnx when it matches its pin', async () => {
    installFakeCaches()
    installFakeFetch({ 'decoder_loop.onnx': LOOP, 'decoder.onnx': DEC })
    const d = await fetchDecoder(BASE, emit, PINS)
    expect(d.kind).toBe('loop')
    expect(d.bytes).toEqual(LOOP)
  })
  it('falls back to decoder.onnx when the loop file is missing', async () => {
    installFakeCaches()
    installFakeFetch({ 'decoder.onnx': DEC })
    const d = await fetchDecoder(BASE, emit, PINS)
    expect(d.kind).toBe('step')
    expect(d.bytes).toEqual(DEC)
  })
  it('falls back to decoder.onnx (with a warning) when the loop file has the wrong size, and never caches it', async () => {
    const c = installFakeCaches()
    installFakeFetch({ 'decoder_loop.onnx': bytesOf(LOOP.length - 3, 10), 'decoder.onnx': DEC })
    const d = await fetchDecoder(BASE, emit, PINS)
    expect(d.kind).toBe('step')
    expect(c.stores.get(NAME)!.has(BASE + 'decoder_loop.onnx')).toBe(false)
    expect((console.warn as any).mock.calls.some((a: unknown[]) => String(a[0]).includes('failed verification'))).toBe(true)
  })
  it('does not swallow a pin mismatch of decoder.onnx itself', async () => {
    installFakeCaches()
    installFakeFetch({ 'decoder.onnx': bytesOf(DEC.length + 1, 9) })
    await expect(fetchDecoder(BASE, emit, PINS)).rejects.toMatchObject({ code: 'load-failed' })
  })
})
