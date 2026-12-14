import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { loadFixture } from './homr-detect-fixture-util'
import { jacobiSVD, solveSvd } from '../src/detect/cv/ellipse'

/**
 * cv2.SVDecomp / SVBackSubst / solve(DECOMP_SVD) with m >= 25 rows run LAPACK dgesdd in the cv2 wheel
 * (HAL_SVD_SMALL_MATRIX_THRESH); src/core/omr/homr/detect/cv/lapack.ts ports that chain bit-exactly.
 * Inputs are rebuilt from the same LCG as fixturegen/lapack.py.
 */
function lcgMatrix(m: number, n: number, seed: number, scale: number, mode: string): Float64Array {
  let s = BigInt(seed)
  const a = new Float64Array(m * n)
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      s = (s * 1103515245n + 12345n) % 2147483648n
      a[i * n + j] = (Number(s) / 2147483648.0 - 0.5) * scale
    }
  if (mode === 'rank') {
    for (let i = 0; i < m; i++) {
      a[i * n + 3] = a[i * n] * 2
      a[i * n + 4] = 0
    }
  }
  if (mode === 'line') {
    for (let i = 0; i < m; i++) {
      const row = n === 5 ? [i * i, 0, 0, i, 0] : [i * i, 0, 0]
      for (let j = 0; j < n; j++) a[i * n + j] = row[j]
    }
  }
  return a
}

const eq = (a: ArrayLike<number>, b: ArrayLike<number>): boolean => {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false
  return true
}

describe('LAPACK dgesdd path (m >= 25) vs cv2', () => {
  const cases = loadFixture('lapack.json') as Array<Record<string, any>>
  it('SVDecomp + SVBackSubst (n = 5) are bit identical (w, vt, u hash, x)', () => {
    for (const c of cases.filter((k) => k.n === 5)) {
      const { m, n } = c
      const A = lcgMatrix(m, n, c.seed, c.scale, c.mode)
      const at = new Float64Array(n * m)
      for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) at[j * m + i] = A[i * n + j]
      const w = new Float64Array(n)
      const vt = new Float64Array(n * n)
      jacobiSVD(at, w, vt, m, n) // dispatches to the LAPACK port for m >= 25
      const u = new Float64Array(m * n)
      for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) u[i * n + j] = at[j * m + i]
      const label = `m=${m} ${c.mode}`
      expect(eq(w, c.w), `w ${label}`).toBe(true)
      expect(eq(vt, c.vt), `vt ${label}`).toBe(true)
      const hash = createHash('sha256').update(Buffer.from(u.buffer)).digest('hex')
      expect(hash, `u ${label}`).toBe(c.uSha)
    }
  })
  it('solve(DECOMP_SVD) with 3 unknowns is bit identical', () => {
    for (const c of cases.filter((k) => k.n === 3)) {
      const A = lcgMatrix(c.m, c.n, c.seed, c.scale, c.mode)
      const x = solveSvd(A, c.m, 3, new Float64Array(c.m).fill(1))
      expect(eq(x, c.x), `m=${c.m} ${c.mode}`).toBe(true)
    }
  })
})
