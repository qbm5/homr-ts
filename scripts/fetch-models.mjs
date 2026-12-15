#!/usr/bin/env node
// Fetches homr's three ONNX models into models/ (gitignored), or --dest <dir>.
//
//   node scripts/fetch-models.mjs [--force] [--dest <dir>]
//        [--only segnet,encoder,decoder] [--no-venv] [--no-loop]
//   npm run models
//
// After decoder.onnx it also derives decoder_loop.onnx (the decoder wrapped in
// an ONNX Loop; tools/optimize_homr_decoder.py, stdlib-only Python,
// output pinned by size + sha256). Without a Python 3 this step is skipped
// with a warning and the app uses decoder.onnx. --no-loop skips it.
//
// For each model: (1) if dest already has the pinned size + sha256, do nothing;
// (2) else copy it from the sidecar venv's homr install if present and
// verified; (3) else download homr's GitHub release zip
// (https://github.com/liebharc/homr/releases/download/onnx_checkpoints/<stem>.zip,
// the same URL homr's own `download_weights` uses), extract `<stem>.onnx`,
// verify, and move it into place. Nothing unverified is ever left at dest.
//
// Licence: the homr model weights are CC BY-SA 4.0
// (https://github.com/liebharc/homr/blob/main/LICENSE_WEIGHTS.md). decoder_loop.onnx
// is adapted from them and is CC BY-SA 4.0 too. A MODELS-NOTICE.txt with the
// credit lines is written next to the models; keep it with them.
//
// About the 40-hex suffix in the stem names (e.g. segnet_308-3296ccd4...): it
// does not match the md5/sha1/sha256 prefix of the onnx or of the zip; it is a
// training-run / commit id. So this script pins size + sha256 instead.

import { spawnSync } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import zlib from 'node:zlib'

const ENGINE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const ROOT = ENGINE
const BASE_URL = 'https://github.com/liebharc/homr/releases/download/onnx_checkpoints/'

// Pins (size + sha256, stem, venvDir) live in ONE file shared with the browser
// worker, which verifies fetched bytes against the same sizes/hashes.
const PINS = JSON.parse(fs.readFileSync(path.join(ENGINE, 'src', 'worker', 'modelPins.json'), 'utf8'))
const MODELS = ['segnet', 'encoder', 'decoder'].map((key) => ({ key, ...PINS[key + '.onnx'] }))

// ---------- args ----------
function parseArgs(argv) {
  const o = { force: false, dest: path.join(ROOT, 'models'), only: null, venv: true, loop: true }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--force') o.force = true
    else if (a === '--no-loop') o.loop = false
    else if (a === '--no-venv') o.venv = false
    else if (a === '--dest') o.dest = path.resolve(argv[++i] ?? fail('--dest needs a value'))
    else if (a === '--only') {
      o.only = (argv[++i] ?? fail('--only needs a value')).split(',').map((s) => s.trim())
      for (const k of o.only) if (!MODELS.some((m) => m.key === k)) fail(`unknown model "${k}"`)
    } else fail(`unknown argument "${a}"`)
  }
  return o
}
function fail(msg) {
  throw new Error(msg)
}

// ---------- verification ----------
function sha256File(file) {
  return new Promise((resolve, reject) => {
    const h = createHash('sha256')
    fs.createReadStream(file)
      .on('data', (c) => h.update(c))
      .on('error', reject)
      .on('end', () => resolve(h.digest('hex')))
  })
}

/** Returns null when `file` matches the pin, else a reason string. */
async function verify(file, m) {
  let st
  try {
    st = fs.statSync(file)
  } catch {
    return 'missing'
  }
  if (st.size !== m.size) return `size ${st.size} != expected ${m.size}`
  const sum = await sha256File(file)
  if (sum !== m.sha256) return `sha256 ${sum} != expected ${m.sha256}`
  return null
}

// ---------- venv lookup ----------
function venvCandidates(m) {
  const base = process.env.HOMR_VENV ?? path.join(ROOT, '.venv')
  const out = [path.join(base, 'Lib', 'site-packages', 'homr', m.venvDir, m.stem + '.onnx')]
  const lib = path.join(base, 'lib')
  try {
    for (const d of fs.readdirSync(lib)) {
      if (/^python3\./.test(d)) {
        out.push(path.join(lib, d, 'site-packages', 'homr', m.venvDir, m.stem + '.onnx'))
      }
    }
  } catch {
    /* no POSIX venv */
  }
  return out.filter((p) => fs.existsSync(p))
}

// ---------- download ----------
async function download(url, file) {
  const res = await fetch(url, { redirect: 'follow' })
  if (!res.ok || !res.body) throw new Error(`download failed: HTTP ${res.status} ${res.statusText} (${url})`)
  const total = Number(res.headers.get('content-length')) || 0
  let got = 0
  let lastPrint = 0
  const body = Readable.fromWeb(res.body)
  body.on('data', (c) => {
    got += c.length
    const now = Date.now()
    if (now - lastPrint > 500) {
      lastPrint = now
      const pct = total ? ` ${((got / total) * 100).toFixed(0)}%` : ''
      process.stdout.write(`\r    ${(got / 1e6).toFixed(1)} MB${total ? ` / ${(total / 1e6).toFixed(1)} MB` : ''}${pct}   `)
    }
  })
  await pipeline(body, fs.createWriteStream(file))
  process.stdout.write(`\r    ${(got / 1e6).toFixed(1)} MB downloaded                    \n`)
}

// ---------- minimal zip reader ----------
/** Extracts entry `wantedName` (basename match) from `zipFile` into `outFile`. */
function extractZipEntry(zipFile, wantedName, outFile) {
  const fd = fs.openSync(zipFile, 'r')
  try {
    const fileSize = fs.fstatSync(fd).size
    const read = (pos, len) => {
      const b = Buffer.alloc(len)
      let n = 0
      while (n < len) {
        const r = fs.readSync(fd, b, n, len - n, pos + n)
        if (r === 0) break
        n += r
      }
      if (n !== len) fail('zip truncated')
      return b
    }
    // End Of Central Directory: last 22..65557 bytes.
    const tailLen = Math.min(fileSize, 22 + 65535)
    const tail = read(fileSize - tailLen, tailLen)
    let eocd = -1
    for (let i = tail.length - 22; i >= 0; i--) {
      if (tail.readUInt32LE(i) === 0x06054b50) {
        eocd = i
        break
      }
    }
    if (eocd < 0) fail('not a zip file (no end-of-central-directory record)')
    // zip64 locator sits right before EOCD.
    if (eocd >= 20 && tail.readUInt32LE(eocd - 20) === 0x07064b50) fail('zip64 archives are not supported')
    const entries = tail.readUInt16LE(eocd + 10)
    const cdSize = tail.readUInt32LE(eocd + 12)
    const cdOff = tail.readUInt32LE(eocd + 16)
    if (entries === 0xffff || cdSize === 0xffffffff || cdOff === 0xffffffff) fail('zip64 archives are not supported')
    const cd = read(cdOff, cdSize)
    let p = 0
    for (let e = 0; e < entries; e++) {
      if (cd.readUInt32LE(p) !== 0x02014b50) fail('corrupt zip central directory')
      const flags = cd.readUInt16LE(p + 8)
      const method = cd.readUInt16LE(p + 10)
      const csize = cd.readUInt32LE(p + 20)
      const usize = cd.readUInt32LE(p + 24)
      const nameLen = cd.readUInt16LE(p + 28)
      const extraLen = cd.readUInt16LE(p + 30)
      const commentLen = cd.readUInt16LE(p + 32)
      const localOff = cd.readUInt32LE(p + 42)
      const name = cd.toString('utf8', p + 46, p + 46 + nameLen)
      p += 46 + nameLen + extraLen + commentLen
      if (path.posix.basename(name) !== wantedName) continue
      if (flags & 1) fail(`zip entry "${name}" is encrypted (unsupported)`)
      if (csize === 0xffffffff || usize === 0xffffffff || localOff === 0xffffffff) fail('zip64 entries are not supported')
      if (method !== 0 && method !== 8) fail(`zip entry "${name}" uses unsupported compression method ${method}`)
      const lh = read(localOff, 30)
      if (lh.readUInt32LE(0) !== 0x04034b50) fail('corrupt zip local header')
      const dataOff = localOff + 30 + lh.readUInt16LE(26) + lh.readUInt16LE(28)
      const raw = read(dataOff, csize)
      const data = method === 0 ? raw : zlib.inflateRawSync(raw)
      if (data.length !== usize) fail(`zip entry "${name}" size mismatch (${data.length} != ${usize})`)
      fs.writeFileSync(outFile, data)
      return
    }
    fail(`entry "${wantedName}" not found in zip`)
  } finally {
    fs.closeSync(fd)
  }
}

// ---------- per-model ----------
async function installOne(m, opts) {
  const dest = path.join(opts.dest, m.key + '.onnx')
  if (!opts.force) {
    const bad = await verify(dest, m)
    if (bad === null) return 'ok (already present)'
    if (bad !== 'missing') console.log(`  ${m.key}: existing file invalid (${bad}); replacing`)
  }
  fs.mkdirSync(opts.dest, { recursive: true })
  const tmpDest = dest + '.part-' + randomBytes(4).toString('hex')

  try {
    if (opts.venv) {
      for (const src of venvCandidates(m)) {
        if ((await verify(src, m)) !== null) continue
        fs.copyFileSync(src, tmpDest)
        const bad = await verify(tmpDest, m)
        if (bad) {
          fs.rmSync(tmpDest, { force: true })
          throw new Error(`copy from venv failed verification: ${bad}`)
        }
        fs.renameSync(tmpDest, dest)
        return `ok (copied from venv: ${path.relative(ROOT, src)})`
      }
    }

    const work = fs.mkdtempSync(path.join(os.tmpdir(), 'homr-ts-'))
    try {
      const url = BASE_URL + m.stem + '.zip'
      console.log(`  ${m.key}: downloading ${url}`)
      const zipPath = path.join(work, m.stem + '.zip')
      await download(url, zipPath)
      extractZipEntry(zipPath, m.stem + '.onnx', tmpDest)
      const bad = await verify(tmpDest, m)
      if (bad) throw new Error(`downloaded model failed verification: ${bad}`)
      fs.renameSync(tmpDest, dest)
      return 'ok (downloaded)'
    } finally {
      fs.rmSync(work, { recursive: true, force: true })
    }
  } finally {
    fs.rmSync(tmpDest, { force: true })
  }
}

// ---------- derived decoder (decoder_loop.onnx) ----------
// homr's decoder wrapped in an ONNX Loop by tools/optimize_homr_decoder.py
// (stdlib-only Python, deterministic). Same tokens, far fewer KV-cache copies
// per step (scripts/homr-port/P1B_RESULTS.md). Optional: when it is absent the
// app falls back to decoder.onnx, so a missing Python is a warning, not an error.
const LOOP_DECODER = { key: 'decoder_loop', ...PINS['decoder_loop.onnx'] }
const OPTIMIZER = path.join(ROOT, 'tools', 'optimize_homr_decoder.py')

function pythonCandidates() {
  const venv = process.env.HOMR_VENV ?? path.join(ROOT, '.venv')
  const out = [
    [path.join(venv, 'Scripts', 'python.exe'), []],
    [path.join(venv, 'bin', 'python'), []],
  ].filter(([p]) => fs.existsSync(p))
  out.push(['python3', []], ['python', []], ['py', ['-3']])
  return out
}

async function installLoopDecoder(opts) {
  const dest = path.join(opts.dest, 'decoder_loop.onnx')
  if (!opts.force && (await verify(dest, LOOP_DECODER)) === null) return 'ok (already present)'
  const src = path.join(opts.dest, 'decoder.onnx')
  const srcPin = MODELS.find((m) => m.key === 'decoder')
  const badSrc = await verify(src, srcPin)
  if (badSrc) throw new Error(`needs a verified decoder.onnx first (${badSrc})`)
  const tmpDest = dest + '.part-' + randomBytes(4).toString('hex')
  try {
    let lastErr = 'no Python 3 found'
    for (const [py, pre] of pythonCandidates()) {
      const r = spawnSync(py, [...pre, OPTIMIZER, src, tmpDest], { encoding: 'utf8' })
      if (r.error) {
        lastErr = `${py}: ${r.error.message}`
        continue
      }
      if (r.status !== 0) {
        lastErr = `${py} exited ${r.status}: ${(r.stderr || r.stdout || '').trim().split('\n').slice(-3).join(' | ')}`
        continue
      }
      const bad = await verify(tmpDest, LOOP_DECODER)
      if (bad) throw new Error(`derived model failed verification: ${bad}`)
      fs.renameSync(tmpDest, dest)
      return `ok (derived with ${py})`
    }
    return `SKIPPED (${lastErr}); the app will use decoder.onnx (slower decoder)`
  } finally {
    fs.rmSync(tmpDest, { force: true })
  }
}

const MODELS_NOTICE = `segnet.onnx, encoder.onnx, decoder.onnx:
homr model weights by the homr contributors, https://github.com/liebharc/homr,
licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/legalcode).

decoder_loop.onnx:
homr model weights by the homr contributors, https://github.com/liebharc/homr,
modified by homr-ts (https://github.com/qbm5/homr-ts): the unchanged decoder graph
is wrapped in an ONNX Loop and initializers of an unused branch are dropped.
Licensed under CC BY-SA 4.0.
`

async function main() {
  const opts = parseArgs(process.argv.slice(2))
  const list = MODELS.filter((m) => !opts.only || opts.only.includes(m.key))
  console.log(`homr models -> ${opts.dest} (CC BY-SA 4.0, from liebharc/homr)`)
  const results = []
  let failed = 0
  for (const m of list) {
    try {
      const r = await installOne(m, opts)
      results.push([m.key, r])
    } catch (err) {
      failed++
      // Never leave an unverified file at dest on a failed fresh install.
      results.push([m.key, `FAILED: ${err.message}`])
    }
  }
  if (opts.loop && (!opts.only || opts.only.includes('decoder'))) {
    try {
      results.push([LOOP_DECODER.key, await installLoopDecoder(opts)])
    } catch (err) {
      failed++
      results.push([LOOP_DECODER.key, `FAILED: ${err.message}`])
    }
  }
  if (failed < list.length) fs.writeFileSync(path.join(opts.dest, 'MODELS-NOTICE.txt'), MODELS_NOTICE)
  console.log('\nSummary:')
  for (const [k, r] of results) console.log(`  ${k.padEnd(8)} ${r}`)
  if (failed) {
    console.error(`\n${failed} model(s) failed.`)
    process.exit(1)
  }
}

main().catch((err) => {
  console.error(err.message)
  process.exit(1)
})
