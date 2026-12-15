/**
 * Bit-exact port of the slice of OpenCV's bundled clapack that cv::SVD runs for double matrices
 * with at least 25 rows: dgesdd('O') on the transposed design matrix (hal_internal.cpp
 * lapack_SVD64f), i.e. Path 2 of dgesdd (M >> N, JOBZ = 'O').
 *
 * Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
 * Port of OpenCV 5.0.0 modules/core/src/hal_internal.cpp and 3rdparty/clapack (LAPACK 3.9.0 via
 * f2c: dgesdd.c, dgemm.c, dgemv.c, dlarf.c, dnrm2.c, dlapy2.c, dlartg.c, dorgqr.c, dormqr.c,
 * dlange.c, dlaset.c, dlacpy, dscal/dswap/drot, dlamch_custom.c, pow_di.c) (Apache-2.0 / LAPACK
 * license).
 * Python source: homr/bounding_boxes.py (cv2.fitEllipse -> SVDecomp / solve(DECOMP_SVD)).
 *
 * Parity-relevant behaviours reproduced:
 *  - the call chain dgeqr2 -> dorg2r -> dgebd2 -> dbdsdc (n <= 25: dlasdq -> dbdsqr) -> dorm2r /
 *    dorml2 -> dgemm exactly in reference-BLAS operation order (no FMA, no reassociation: the
 *    OpenCV 5.0.0 wheel compiles the C sources with MSVC /fp:precise, baseline SSE2);
 *  - the unblocked code paths (all block sizes of ilaenv are 32 and every dimension here is
 *    < 25), the dlamch constants of dlamch_custom.c, the d_sign / pow_di helpers;
 *  - the output convention of lapack_SVD: A is overwritten with U (column-major, so row i of the
 *    row-major OpenCV At matrix is left singular vector i) and VT is transposed in place.
 *
 * All arrays are column-major and indexed through 1-based (i, j) helpers like the Fortran source.
 * Not ported (not reachable from fitEllipse): blocked dlarfb/dlarft paths, the divide-and-conquer
 * dbdsdc branch for n > 25, the m < 1.833 n paths of dgesdd.
 */

const EPS = 2.220446049250313e-16 // dlamch("E")
const SAFMIN = 2.2250738585072014e-308 * (1 + 2.220446049250313e-16) // dlamch("S")

function dSign(a: number, b: number): number {
  const x = Math.abs(a)
  return b >= 0 ? x : -x
}

function powDi(x0: number, n0: number): number {
  let p = 1
  let x = x0
  let n = n0
  if (n !== 0) {
    if (n < 0) {
      n = -n
      x = 1 / x
    }
    let u = n >>> 0
    for (;;) {
      if ((u & 1) !== 0) p *= x
      u >>>= 1
      if (u === 0) break
      x *= x
    }
  }
  return p
}

/** dnrm2 (the pre-3.10 scaled-ssq reference version bundled by OpenCV). */
function dnrm2(n: number, x: Float64Array, ox: number, incx: number): number {
  if (n < 1 || incx < 1) return 0
  if (n === 1) return Math.abs(x[ox])
  let scale = 0
  let ssq = 1
  const last = (n - 1) * incx + 1
  for (let ix = 1; ix <= last; ix += incx) {
    const v = x[ox + ix - 1]
    if (v !== 0) {
      const absxi = Math.abs(v)
      if (scale < absxi) {
        const t = scale / absxi
        ssq = ssq * (t * t) + 1
        scale = absxi
      } else {
        const t = absxi / scale
        ssq += t * t
      }
    }
  }
  return scale * Math.sqrt(ssq)
}

function dlapy2(x: number, y: number): number {
  const xNan = Number.isNaN(x)
  const yNan = Number.isNaN(y)
  let ret = 0
  if (xNan) ret = x
  if (yNan) ret = y
  if (!(xNan || yNan)) {
    const xabs = Math.abs(x)
    const yabs = Math.abs(y)
    const w = Math.max(xabs, yabs)
    const z = Math.min(xabs, yabs)
    if (z === 0) ret = w
    else {
      const t = z / w
      ret = w * Math.sqrt(t * t + 1)
    }
  }
  return ret
}

function dscal(n: number, alpha: number, x: Float64Array, ox: number, incx: number): void {
  if (n <= 0 || incx <= 0) return
  for (let i = 0; i < n; i++) x[ox + i * incx] *= alpha
}

function dswap(n: number, x: Float64Array, ox: number, incx: number, y: Float64Array, oy: number, incy: number): void {
  for (let i = 0; i < n; i++) {
    const t = x[ox + i * incx]
    x[ox + i * incx] = y[oy + i * incy]
    y[oy + i * incy] = t
  }
}

function drot(n: number, x: Float64Array, ox: number, incx: number, y: Float64Array, oy: number, incy: number, c: number, s: number): void {
  for (let i = 0; i < n; i++) {
    const ix = ox + i * incx
    const iy = oy + i * incy
    const t = c * x[ix] + s * y[iy]
    y[iy] = c * y[iy] - s * x[ix]
    x[ix] = t
  }
}

/** dgemv for beta = 0, incy = 1 (the only use in dlarf). trans: 'T' or 'N'. */
function dgemvBeta0(
  trans: 'T' | 'N', m: number, n: number, alpha: number,
  a: Float64Array, oa: number, lda: number,
  x: Float64Array, ox: number, incx: number,
  y: Float64Array, oy: number,
): void {
  if (m === 0 || n === 0) return
  const leny = trans === 'N' ? m : n
  for (let i = 0; i < leny; i++) y[oy + i] = 0
  if (alpha === 0) return
  if (trans === 'N') {
    let jx = 0
    for (let j = 0; j < n; j++) {
      const temp = alpha * x[ox + jx]
      for (let i = 0; i < m; i++) y[oy + i] += temp * a[oa + i + j * lda]
      jx += incx
    }
  } else {
    let jy = 0
    for (let j = 0; j < n; j++) {
      let temp = 0
      for (let i = 0; i < m; i++) temp += a[oa + i + j * lda] * x[ox + i * incx]
      y[oy + jy] += alpha * temp
      jy += 1
    }
  }
}

function dger(
  m: number, n: number, alpha: number,
  x: Float64Array, ox: number, incx: number,
  y: Float64Array, oy: number, incy: number,
  a: Float64Array, oa: number, lda: number,
): void {
  if (m === 0 || n === 0 || alpha === 0) return
  let jy = 0
  for (let j = 0; j < n; j++) {
    if (y[oy + jy] !== 0) {
      const temp = alpha * y[oy + jy]
      for (let i = 0; i < m; i++) a[oa + i + j * lda] += x[ox + i * incx] * temp
    }
    jy += incy
  }
}

function iladlc(m: number, n: number, a: Float64Array, oa: number, lda: number): number {
  // last non-zero column of the m x n matrix
  if (n === 0) return n
  if (a[oa + (n - 1) * lda] !== 0 || a[oa + (m - 1) + (n - 1) * lda] !== 0) return n
  for (let c = n; c >= 1; c--) {
    for (let i = 1; i <= m; i++) if (a[oa + (i - 1) + (c - 1) * lda] !== 0) return c
  }
  return 0
}

function iladlr(m: number, n: number, a: Float64Array, oa: number, lda: number): number {
  // last non-zero row of the m x n matrix
  if (m === 0) return m
  if (a[oa + (m - 1)] !== 0 || a[oa + (m - 1) + (n - 1) * lda] !== 0) return m
  let ret = 0
  for (let j = 1; j <= n; j++) {
    let i = m
    while (a[oa + Math.max(i, 1) - 1 + (j - 1) * lda] === 0 && i >= 1) i--
    ret = Math.max(ret, i)
  }
  return ret
}

/** dlarfg: alpha = a[oalpha]; x = vector of n-1 entries; returns tau, overwrites alpha and x. */
function dlarfg(n: number, a: Float64Array, oalpha: number, ox: number, incx: number): number {
  if (n <= 1) return 0
  let xnorm = dnrm2(n - 1, a, ox, incx)
  if (xnorm === 0) return 0
  let alpha = a[oalpha]
  let beta = -dSign(dlapy2(alpha, xnorm), alpha)
  const safmin = SAFMIN / EPS
  let knt = 0
  if (Math.abs(beta) < safmin) {
    const rsafmn = 1 / safmin
    do {
      knt++
      dscal(n - 1, rsafmn, a, ox, incx)
      beta *= rsafmn
      alpha *= rsafmn
    } while (Math.abs(beta) < safmin && knt < 20)
    xnorm = dnrm2(n - 1, a, ox, incx)
    beta = -dSign(dlapy2(alpha, xnorm), alpha)
  }
  const tau = (beta - alpha) / beta
  dscal(n - 1, 1 / (alpha - beta), a, ox, incx)
  for (let j = 1; j <= knt; j++) beta *= safmin
  a[oalpha] = beta
  return tau
}

/** dlarf: apply H = I - tau v v' to the m x n matrix C from the left or right. */
function dlarf(
  side: 'L' | 'R', m: number, n: number,
  v: Float64Array, ov: number, incv: number, tau: number,
  c: Float64Array, oc: number, ldc: number, work: Float64Array,
): void {
  const applyleft = side === 'L'
  let lastv = 0
  let lastc = 0
  if (tau !== 0) {
    lastv = applyleft ? m : n
    let i = incv > 0 ? (lastv - 1) * incv : 0
    while (lastv > 0 && v[ov + i] === 0) {
      lastv--
      i -= incv
    }
    lastc = applyleft ? iladlc(lastv, n, c, oc, ldc) : iladlr(m, lastv, c, oc, ldc)
  }
  if (applyleft) {
    if (lastv > 0) {
      dgemvBeta0('T', lastv, lastc, 1, c, oc, ldc, v, ov, incv, work, 0)
      dger(lastv, lastc, -tau, v, ov, incv, work, 0, 1, c, oc, ldc)
    }
  } else if (lastv > 0) {
    dgemvBeta0('N', lastc, lastv, 1, c, oc, ldc, v, ov, incv, work, 0)
    dger(lastc, lastv, -tau, work, 0, 1, v, ov, incv, c, oc, ldc)
  }
}

/** dgeqr2 on the m x n matrix at a[oa] (lda). tau[otau..]. */
function dgeqr2(m: number, n: number, a: Float64Array, oa: number, lda: number, tau: Float64Array, otau: number, work: Float64Array): void {
  const k = Math.min(m, n)
  for (let i = 1; i <= k; i++) {
    const iA = oa + (i - 1) + (i - 1) * lda
    tau[otau + i - 1] = dlarfg(m - i + 1, a, iA, oa + (Math.min(i + 1, m) - 1) + (i - 1) * lda, 1)
    if (i < n) {
      const aii = a[iA]
      a[iA] = 1
      dlarf('L', m - i + 1, n - i, a, iA, 1, tau[otau + i - 1], a, oa + (i - 1) + i * lda, lda, work)
      a[iA] = aii
    }
  }
}

/** dorg2r: generate the m x n matrix Q with orthonormal columns from k reflectors. */
function dorg2r(m: number, n: number, k: number, a: Float64Array, oa: number, lda: number, tau: Float64Array, otau: number, work: Float64Array): void {
  if (n <= 0) return
  for (let j = k + 1; j <= n; j++) {
    for (let l = 1; l <= m; l++) a[oa + (l - 1) + (j - 1) * lda] = 0
    a[oa + (j - 1) + (j - 1) * lda] = 1
  }
  for (let i = k; i >= 1; i--) {
    const iA = oa + (i - 1) + (i - 1) * lda
    if (i < n) {
      a[iA] = 1
      dlarf('L', m - i + 1, n - i, a, iA, 1, tau[otau + i - 1], a, oa + (i - 1) + i * lda, lda, work)
    }
    if (i < m) dscal(m - i, -tau[otau + i - 1], a, iA + 1, 1)
    a[iA] = 1 - tau[otau + i - 1]
    for (let l = 1; l <= i - 1; l++) a[oa + (l - 1) + (i - 1) * lda] = 0
  }
}

/** dgebd2 for m >= n (the only case used). d, e, tauq, taup are 0-based vectors with offsets. */
function dgebd2(
  m: number, n: number, a: Float64Array, oa: number, lda: number,
  d: Float64Array, e: Float64Array, tauq: Float64Array, taup: Float64Array, work: Float64Array,
): void {
  if (m < n) throw new Error('dgebd2: m < n not ported')
  for (let i = 1; i <= n; i++) {
    const iA = oa + (i - 1) + (i - 1) * lda
    tauq[i - 1] = dlarfg(m - i + 1, a, iA, oa + (Math.min(i + 1, m) - 1) + (i - 1) * lda, 1)
    d[i - 1] = a[iA]
    a[iA] = 1
    if (i < n) dlarf('L', m - i + 1, n - i, a, iA, 1, tauq[i - 1], a, oa + (i - 1) + i * lda, lda, work)
    a[iA] = d[i - 1]
    if (i < n) {
      const iR = oa + (i - 1) + i * lda
      taup[i - 1] = dlarfg(n - i, a, iR, oa + (i - 1) + (Math.min(i + 2, n) - 1) * lda, lda)
      e[i - 1] = a[iR]
      a[iR] = 1
      dlarf('R', m - i, n - i, a, iR, lda, taup[i - 1], a, oa + i + i * lda, lda, work)
      a[iR] = e[i - 1]
    } else {
      taup[i - 1] = 0
    }
  }
}

/** dorm2r (Left, No transpose is what dgesdd needs; the general form is kept). */
function dorm2r(
  side: 'L' | 'R', trans: 'N' | 'T', m: number, n: number, k: number,
  a: Float64Array, oa: number, lda: number, tau: Float64Array, otau: number,
  c: Float64Array, oc: number, ldc: number, work: Float64Array,
): void {
  if (m === 0 || n === 0 || k === 0) return
  const left = side === 'L'
  const notran = trans === 'N'
  let i1: number, i2: number, i3: number
  if ((left && !notran) || (!left && notran)) {
    i1 = 1
    i2 = k
    i3 = 1
  } else {
    i1 = k
    i2 = 1
    i3 = -1
  }
  let mi = m
  let ni = n
  let ic = 1
  let jc = 1
  for (let i = i1; i3 < 0 ? i >= i2 : i <= i2; i += i3) {
    if (left) {
      mi = m - i + 1
      ic = i
    } else {
      ni = n - i + 1
      jc = i
    }
    const iA = oa + (i - 1) + (i - 1) * lda
    const aii = a[iA]
    a[iA] = 1
    dlarf(side, mi, ni, a, iA, 1, tau[otau + i - 1], c, oc + (ic - 1) + (jc - 1) * ldc, ldc, work)
    a[iA] = aii
  }
}

/** dorml2. */
function dorml2(
  side: 'L' | 'R', trans: 'N' | 'T', m: number, n: number, k: number,
  a: Float64Array, oa: number, lda: number, tau: Float64Array, otau: number,
  c: Float64Array, oc: number, ldc: number, work: Float64Array,
): void {
  if (m === 0 || n === 0 || k === 0) return
  const left = side === 'L'
  const notran = trans === 'N'
  let i1: number, i2: number, i3: number
  if ((left && notran) || (!left && !notran)) {
    i1 = 1
    i2 = k
    i3 = 1
  } else {
    i1 = k
    i2 = 1
    i3 = -1
  }
  let mi = m
  let ni = n
  let ic = 1
  let jc = 1
  for (let i = i1; i3 < 0 ? i >= i2 : i <= i2; i += i3) {
    if (left) {
      mi = m - i + 1
      ic = i
    } else {
      ni = n - i + 1
      jc = i
    }
    const iA = oa + (i - 1) + (i - 1) * lda
    const aii = a[iA]
    a[iA] = 1
    dlarf(side, mi, ni, a, iA, lda, tau[otau + i - 1], c, oc + (ic - 1) + (jc - 1) * ldc, ldc, work)
    a[iA] = aii
  }
}

/** dlartg: returns [cs, sn, r]. */
function dlartg(f: number, g: number): [number, number, number] {
  const safmin = SAFMIN
  const eps = EPS
  const safmn2 = powDi(2, Math.trunc(Math.log(safmin / eps) / Math.log(2) / 2))
  const safmx2 = 1 / safmn2
  if (g === 0) return [1, 0, f]
  if (f === 0) return [0, 1, g]
  let f1 = f
  let g1 = g
  let scale = Math.max(Math.abs(f1), Math.abs(g1))
  let cs: number
  let sn: number
  let r: number
  if (scale >= safmx2) {
    let count = 0
    do {
      count++
      f1 *= safmn2
      g1 *= safmn2
      scale = Math.max(Math.abs(f1), Math.abs(g1))
    } while (scale >= safmx2)
    r = Math.sqrt(f1 * f1 + g1 * g1)
    cs = f1 / r
    sn = g1 / r
    for (let i = 1; i <= count; i++) r *= safmx2
  } else if (scale <= safmn2) {
    let count = 0
    do {
      count++
      f1 *= safmx2
      g1 *= safmx2
      scale = Math.max(Math.abs(f1), Math.abs(g1))
    } while (scale <= safmn2)
    r = Math.sqrt(f1 * f1 + g1 * g1)
    cs = f1 / r
    sn = g1 / r
    for (let i = 1; i <= count; i++) r *= safmn2
  } else {
    r = Math.sqrt(f1 * f1 + g1 * g1)
    cs = f1 / r
    sn = g1 / r
  }
  if (Math.abs(f) > Math.abs(g) && cs < 0) {
    cs = -cs
    sn = -sn
    r = -r
  }
  return [cs, sn, r]
}

function dlas2(f: number, g: number, h: number): [number, number] {
  const fa = Math.abs(f)
  const ga = Math.abs(g)
  const ha = Math.abs(h)
  const fhmn = Math.min(fa, ha)
  const fhmx = Math.max(fa, ha)
  let ssmin: number
  let ssmax: number
  if (fhmn === 0) {
    ssmin = 0
    if (fhmx === 0) ssmax = ga
    else {
      const t = Math.min(fhmx, ga) / Math.max(fhmx, ga)
      ssmax = Math.max(fhmx, ga) * Math.sqrt(t * t + 1)
    }
  } else if (ga < fhmx) {
    const as = fhmn / fhmx + 1
    const at = (fhmx - fhmn) / fhmx
    const t = ga / fhmx
    const au = t * t
    const c = 2 / (Math.sqrt(as * as + au) + Math.sqrt(at * at + au))
    ssmin = fhmn * c
    ssmax = fhmx / c
  } else {
    const au = fhmx / ga
    if (au === 0) {
      ssmin = (fhmn * fhmx) / ga
      ssmax = ga
    } else {
      const as = fhmn / fhmx + 1
      const at = (fhmx - fhmn) / fhmx
      const t1 = as * au
      const t2 = at * au
      const c = 1 / (Math.sqrt(t1 * t1 + 1) + Math.sqrt(t2 * t2 + 1))
      ssmin = fhmn * c * au
      ssmin += ssmin
      ssmax = ga / (c + c)
    }
  }
  return [ssmin, ssmax]
}

/** dlasv2: returns [ssmin, ssmax, snr, csr, snl, csl]. */
function dlasv2(f: number, g: number, h: number): [number, number, number, number, number, number] {
  let ft = f
  let fa = Math.abs(ft)
  let ht = h
  let ha = Math.abs(h)
  let pmax = 1
  const swap = ha > fa
  if (swap) {
    pmax = 3
    let temp = ft
    ft = ht
    ht = temp
    temp = fa
    fa = ha
    ha = temp
  }
  const gt = g
  const ga = Math.abs(gt)
  let ssmin: number
  let ssmax: number
  let clt: number
  let crt: number
  let slt: number
  let srt: number
  if (ga === 0) {
    ssmin = ha
    ssmax = fa
    clt = 1
    crt = 1
    slt = 0
    srt = 0
  } else {
    let gasmal = true
    ssmin = 0
    ssmax = 0
    clt = 0
    crt = 0
    slt = 0
    srt = 0
    if (ga > fa) {
      pmax = 2
      if (fa / ga < EPS) {
        gasmal = false
        ssmax = ga
        if (ha > 1) ssmin = fa / (ga / ha)
        else ssmin = (fa / ga) * ha
        clt = 1
        slt = ht / gt
        srt = 1
        crt = ft / gt
      }
    }
    if (gasmal) {
      const d = fa - ha
      let l: number
      if (d === fa) l = 1
      else l = d / fa
      const m = gt / ft
      let t = 2 - l
      const mm = m * m
      const tt = t * t
      const s = Math.sqrt(tt + mm)
      let r: number
      if (l === 0) r = Math.abs(m)
      else r = Math.sqrt(l * l + mm)
      const a = (s + r) * 0.5
      ssmin = ha / a
      ssmax = fa * a
      if (mm === 0) {
        if (l === 0) t = dSign(2, ft) * dSign(1, gt)
        else t = gt / dSign(d, ft) + m / t
      } else {
        t = (m / (s + t) + m / (r + l)) * (a + 1)
      }
      l = Math.sqrt(t * t + 4)
      crt = 2 / l
      srt = t / l
      clt = (crt + srt * m) / a
      slt = ((ht / ft) * srt) / a
    }
  }
  let csl: number
  let snl: number
  let csr: number
  let snr: number
  if (swap) {
    csl = srt
    snl = crt
    csr = slt
    snr = clt
  } else {
    csl = clt
    snl = slt
    csr = crt
    snr = srt
  }
  let tsign = 1
  if (pmax === 1) tsign = dSign(1, csr) * dSign(1, csl) * dSign(1, f)
  if (pmax === 2) tsign = dSign(1, snr) * dSign(1, csl) * dSign(1, g)
  if (pmax === 3) tsign = dSign(1, snr) * dSign(1, snl) * dSign(1, h)
  ssmax = dSign(ssmax, tsign)
  ssmin = dSign(ssmin, tsign * dSign(1, f) * dSign(1, h))
  return [ssmin, ssmax, snr, csr, snl, csl]
}

/**
 * dlasr with pivot = 'V' (the only pivot used). a is m x n at a[oa] (lda); c and s are the
 * rotation vectors at work[oc..] / work[os..] (1-based element j is work[oc + j - 1]).
 */
function dlasrV(
  side: 'L' | 'R', direct: 'F' | 'B', m: number, n: number,
  w: Float64Array, oc: number, os: number, a: Float64Array, oa: number, lda: number,
): void {
  if (m === 0 || n === 0) return
  const A = (i: number, j: number): number => oa + (i - 1) + (j - 1) * lda
  if (side === 'L') {
    const body = (j: number): void => {
      const ctemp = w[oc + j - 1]
      const stemp = w[os + j - 1]
      if (ctemp !== 1 || stemp !== 0) {
        for (let i = 1; i <= n; i++) {
          const temp = a[A(j + 1, i)]
          a[A(j + 1, i)] = ctemp * temp - stemp * a[A(j, i)]
          a[A(j, i)] = stemp * temp + ctemp * a[A(j, i)]
        }
      }
    }
    if (direct === 'F') for (let j = 1; j <= m - 1; j++) body(j)
    else for (let j = m - 1; j >= 1; j--) body(j)
  } else {
    const body = (j: number): void => {
      const ctemp = w[oc + j - 1]
      const stemp = w[os + j - 1]
      if (ctemp !== 1 || stemp !== 0) {
        for (let i = 1; i <= m; i++) {
          const temp = a[A(i, j + 1)]
          a[A(i, j + 1)] = ctemp * temp - stemp * a[A(i, j)]
          a[A(i, j)] = stemp * temp + ctemp * a[A(i, j)]
        }
      }
    }
    if (direct === 'F') for (let j = 1; j <= n - 1; j++) body(j)
    else for (let j = n - 1; j >= 1; j--) body(j)
  }
}

const POW_EPS_M18 = 64 * Math.SQRT2 // pow(DBL_EPSILON, -0.125) = 2^6.5, correctly rounded

/**
 * dbdsqr('U', n, ncvt = n, nru = n, ncc = 0, ...): d (n), e (n-1), VT (n x n at vt, ldvt),
 * U (n x n at u, ldu). work has >= 4n entries. Returns info.
 */
function dbdsqr(
  n: number, d: Float64Array, e: Float64Array,
  vt: Float64Array, ovt: number, ldvt: number, ncvt: number,
  u: Float64Array, ou: number, ldu: number, nru: number,
  work: Float64Array,
): number {
  if (n === 0) return 0
  const VT = (i: number, j: number): number => ovt + (i - 1) + (j - 1) * ldvt
  const U = (i: number, j: number): number => ou + (i - 1) + (j - 1) * ldu
  // 1-based views onto d, e, work
  const D = (i: number): number => d[i - 1]
  const E = (i: number): number => e[i - 1]
  let info = 0

  const finish = (): void => {
    // L160: make singular values positive
    for (let i = 1; i <= n; i++) {
      if (d[i - 1] < 0) {
        d[i - 1] = -d[i - 1]
        if (ncvt > 0) dscal(ncvt, -1, vt, VT(i, 1), ldvt)
      }
    }
    // sort into decreasing order (insertion sort with one transposition per vector)
    for (let i = 1; i <= n - 1; i++) {
      let isub = 1
      let smin = d[0]
      for (let j = 2; j <= n + 1 - i; j++) {
        if (d[j - 1] <= smin) {
          isub = j
          smin = d[j - 1]
        }
      }
      if (isub !== n + 1 - i) {
        d[isub - 1] = d[n - i]
        d[n - i] = smin
        if (ncvt > 0) dswap(ncvt, vt, VT(isub, 1), ldvt, vt, VT(n + 1 - i, 1), ldvt)
        if (nru > 0) dswap(nru, u, U(1, isub), 1, u, U(1, n + 1 - i), 1)
      }
    }
  }

  if (n === 1) {
    finish()
    return 0
  }
  const nm1 = n - 1
  const nm12 = nm1 + nm1
  const nm13 = nm12 + nm1
  let idir = 0
  const eps = EPS
  const unfl = SAFMIN
  const tolmul = Math.max(10, Math.min(100, POW_EPS_M18))
  const tol = tolmul * eps
  let smax = 0
  for (let i = 1; i <= n; i++) smax = Math.max(smax, Math.abs(D(i)))
  for (let i = 1; i <= n - 1; i++) smax = Math.max(smax, Math.abs(E(i)))
  let sminl = 0
  let thresh: number
  {
    let sminoa = Math.abs(D(1))
    if (sminoa !== 0) {
      let mu = sminoa
      for (let i = 2; i <= n; i++) {
        mu = Math.abs(D(i)) * (mu / (mu + Math.abs(E(i - 1))))
        sminoa = Math.min(sminoa, mu)
        if (sminoa === 0) break
      }
    }
    sminoa /= Math.sqrt(n)
    thresh = Math.max(tol * sminoa, n * (n * unfl) * 6)
  }
  const maxitdivn = n * 6
  let iterdivn = 0
  let iter = -1
  let oldll = -1
  let oldm = -1
  let m = n

  // The "L60" main loop. Each continue below corresponds to "goto L60".
  main: for (;;) {
    if (m <= 1) break
    if (iter >= n) {
      iter -= n
      iterdivn++
      if (iterdivn >= maxitdivn) {
        // L200: failure to converge
        info = 0
        for (let i = 1; i <= n - 1; i++) if (e[i - 1] !== 0) info++
        return info
      }
    }
    let smaxl = Math.abs(D(m))
    let smin = smaxl
    let ll = 0
    let found = false
    for (let lll = 1; lll <= m - 1; lll++) {
      ll = m - lll
      const abss = Math.abs(D(ll))
      const abse = Math.abs(E(ll))
      if (abse <= thresh) {
        found = true
        break
      }
      smin = Math.min(smin, abss)
      smaxl = Math.max(Math.max(smaxl, abss), abse)
    }
    smax = smaxl
    if (found) {
      // L80
      e[ll - 1] = 0
      if (ll === m - 1) {
        m--
        continue main
      }
    } else {
      ll = 0
    }
    // L90
    ll++
    if (ll === m - 1) {
      const [sigmn, sigmx, sinr, cosr, sinl, cosl] = dlasv2(D(m - 1), E(m - 1), D(m))
      d[m - 2] = sigmx
      e[m - 2] = 0
      d[m - 1] = sigmn
      if (ncvt > 0) drot(ncvt, vt, VT(m - 1, 1), ldvt, vt, VT(m, 1), ldvt, cosr, sinr)
      if (nru > 0) drot(nru, u, U(1, m - 1), 1, u, U(1, m), 1, cosl, sinl)
      m -= 2
      continue main
    }
    if (ll > oldm || m < oldll) {
      if (Math.abs(D(ll)) >= Math.abs(D(m))) idir = 1
      else idir = 2
    }
    if (idir === 1) {
      if (Math.abs(E(m - 1)) <= Math.abs(tol) * Math.abs(D(m))) {
        e[m - 2] = 0
        continue main
      }
      let mu = Math.abs(D(ll))
      sminl = mu
      for (let lll = ll; lll <= m - 1; lll++) {
        if (Math.abs(E(lll)) <= tol * mu) {
          e[lll - 1] = 0
          continue main
        }
        mu = Math.abs(D(lll + 1)) * (mu / (mu + Math.abs(E(lll))))
        sminl = Math.min(sminl, mu)
      }
    } else {
      if (Math.abs(E(ll)) <= Math.abs(tol) * Math.abs(D(ll))) {
        e[ll - 1] = 0
        continue main
      }
      let mu = Math.abs(D(m))
      sminl = mu
      for (let lll = m - 1; lll >= ll; lll--) {
        if (Math.abs(E(lll)) <= tol * mu) {
          e[lll - 1] = 0
          continue main
        }
        mu = Math.abs(D(lll)) * (mu / (mu + Math.abs(E(lll))))
        sminl = Math.min(sminl, mu)
      }
    }
    oldll = ll
    oldm = m
    let shift: number
    if (n * tol * (sminl / smax) <= Math.max(eps, tol * 0.01)) {
      shift = 0
    } else {
      let sll: number
      if (idir === 1) {
        sll = Math.abs(D(ll))
        shift = dlas2(D(m - 1), E(m - 1), D(m))[0]
      } else {
        sll = Math.abs(D(m))
        shift = dlas2(D(ll), E(ll), D(ll + 1))[0]
      }
      if (sll > 0) {
        const t = shift / sll
        if (t * t < eps) shift = 0
      }
    }
    iter = iter + m - ll
    // work indices (1-based): work(k) -> work[k-1]; blocks at 1, nm1+1, nm12+1, nm13+1
    if (shift === 0) {
      if (idir === 1) {
        let cs = 1
        let oldcs = 1
        let sn = 0
        let oldsn = 0
        for (let i = ll; i <= m - 1; i++) {
          let r: number
          ;[cs, sn, r] = dlartg(D(i) * cs, E(i))
          if (i > ll) e[i - 2] = oldsn * r
          let di: number
          ;[oldcs, oldsn, di] = dlartg(oldcs * r, D(i + 1) * sn)
          d[i - 1] = di
          work[i - ll] = cs
          work[i - ll + nm1] = sn
          work[i - ll + nm12] = oldcs
          work[i - ll + nm13] = oldsn
        }
        const h = D(m) * cs
        d[m - 1] = h * oldcs
        e[m - 2] = h * oldsn
        if (ncvt > 0) dlasrV('L', 'F', m - ll + 1, ncvt, work, 0, n - 1, vt, VT(ll, 1), ldvt)
        if (nru > 0) dlasrV('R', 'F', nru, m - ll + 1, work, nm12, nm13, u, U(1, ll), ldu)
        if (Math.abs(E(m - 1)) <= thresh) e[m - 2] = 0
      } else {
        let cs = 1
        let oldcs = 1
        let sn = 0
        let oldsn = 0
        for (let i = m; i >= ll + 1; i--) {
          let r: number
          ;[cs, sn, r] = dlartg(D(i) * cs, E(i - 1))
          if (i < m) e[i - 1] = oldsn * r
          let di: number
          ;[oldcs, oldsn, di] = dlartg(oldcs * r, D(i - 1) * sn)
          d[i - 1] = di
          work[i - ll - 1] = cs
          work[i - ll - 1 + nm1] = -sn
          work[i - ll - 1 + nm12] = oldcs
          work[i - ll - 1 + nm13] = -oldsn
        }
        const h = D(ll) * cs
        d[ll - 1] = h * oldcs
        e[ll - 1] = h * oldsn
        if (ncvt > 0) dlasrV('L', 'B', m - ll + 1, ncvt, work, nm12, nm13, vt, VT(ll, 1), ldvt)
        if (nru > 0) dlasrV('R', 'B', nru, m - ll + 1, work, 0, n - 1, u, U(1, ll), ldu)
        if (Math.abs(E(ll)) <= thresh) e[ll - 1] = 0
      }
    } else if (idir === 1) {
      let f = (Math.abs(D(ll)) - shift) * (dSign(1, D(ll)) + shift / D(ll))
      let g = E(ll)
      let cosr = 0
      let sinr = 0
      let cosl = 0
      let sinl = 0
      for (let i = ll; i <= m - 1; i++) {
        let r: number
        ;[cosr, sinr, r] = dlartg(f, g)
        if (i > ll) e[i - 2] = r
        f = cosr * D(i) + sinr * E(i)
        e[i - 1] = cosr * E(i) - sinr * D(i)
        g = sinr * D(i + 1)
        d[i] = cosr * D(i + 1)
        ;[cosl, sinl, r] = dlartg(f, g)
        d[i - 1] = r
        f = cosl * E(i) + sinl * D(i + 1)
        d[i] = cosl * D(i + 1) - sinl * E(i)
        if (i < m - 1) {
          g = sinl * E(i + 1)
          e[i] = cosl * E(i + 1)
        }
        work[i - ll] = cosr
        work[i - ll + nm1] = sinr
        work[i - ll + nm12] = cosl
        work[i - ll + nm13] = sinl
      }
      e[m - 2] = f
      if (ncvt > 0) dlasrV('L', 'F', m - ll + 1, ncvt, work, 0, n - 1, vt, VT(ll, 1), ldvt)
      if (nru > 0) dlasrV('R', 'F', nru, m - ll + 1, work, nm12, nm13, u, U(1, ll), ldu)
      if (Math.abs(E(m - 1)) <= thresh) e[m - 2] = 0
    } else {
      let f = (Math.abs(D(m)) - shift) * (dSign(1, D(m)) + shift / D(m))
      let g = E(m - 1)
      let cosr = 0
      let sinr = 0
      let cosl = 0
      let sinl = 0
      for (let i = m; i >= ll + 1; i--) {
        let r: number
        ;[cosr, sinr, r] = dlartg(f, g)
        if (i < m) e[i - 1] = r
        f = cosr * D(i) + sinr * E(i - 1)
        e[i - 2] = cosr * E(i - 1) - sinr * D(i)
        g = sinr * D(i - 1)
        d[i - 2] = cosr * D(i - 1)
        ;[cosl, sinl, r] = dlartg(f, g)
        d[i - 1] = r
        f = cosl * E(i - 1) + sinl * D(i - 1)
        d[i - 2] = cosl * D(i - 1) - sinl * E(i - 1)
        if (i > ll + 1) {
          g = sinl * E(i - 2)
          e[i - 3] = cosl * E(i - 2)
        }
        work[i - ll - 1] = cosr
        work[i - ll - 1 + nm1] = -sinr
        work[i - ll - 1 + nm12] = cosl
        work[i - ll - 1 + nm13] = -sinl
      }
      e[ll - 1] = f
      if (Math.abs(E(ll)) <= thresh) e[ll - 1] = 0
      if (ncvt > 0) dlasrV('L', 'B', m - ll + 1, ncvt, work, nm12, nm13, vt, VT(ll, 1), ldvt)
      if (nru > 0) dlasrV('R', 'B', nru, m - ll + 1, work, 0, n - 1, u, U(1, ll), ldu)
    }
  }
  finish()
  return info
}

/** dlasdq('U', sqre = 0, n, ncvt = n, nru = n, ncc = 0, ...). */
function dlasdq(
  n: number, d: Float64Array, e: Float64Array,
  vt: Float64Array, ovt: number, ldvt: number,
  u: Float64Array, ou: number, ldu: number, work: Float64Array,
): number {
  if (n === 0) return 0
  const info = dbdsqr(n, d, e, vt, ovt, ldvt, n, u, ou, ldu, n, work)
  // sort the singular values (dlasdq's own loop, ascending-selection with one swap per step)
  for (let i = 1; i <= n; i++) {
    let isub = i
    let smin = d[i - 1]
    for (let j = i + 1; j <= n; j++) {
      if (d[j - 1] < smin) {
        isub = j
        smin = d[j - 1]
      }
    }
    if (isub !== i) {
      d[isub - 1] = d[i - 1]
      d[i - 1] = smin
      dswap(n, vt, ovt + (isub - 1), ldvt, vt, ovt + (i - 1), ldvt)
      dswap(n, u, ou + (isub - 1) * ldu, 1, u, ou + (i - 1) * ldu, 1)
    }
  }
  return info
}

function dlaset(m: number, n: number, alpha: number, beta: number, a: Float64Array, oa: number, lda: number, uplo: 'A' | 'L'): void {
  if (uplo === 'L') {
    for (let j = 1; j <= Math.min(m, n); j++) for (let i = j + 1; i <= m; i++) a[oa + (i - 1) + (j - 1) * lda] = alpha
  } else {
    for (let j = 1; j <= n; j++) for (let i = 1; i <= m; i++) a[oa + (i - 1) + (j - 1) * lda] = alpha
  }
  for (let i = 1; i <= Math.min(m, n); i++) a[oa + (i - 1) + (i - 1) * lda] = beta
}

/** dbdsdc('U', 'I', n <= 25): u (n x n, ldu), vt (n x n, ldvt) written. */
function dbdsdcUI(
  n: number, d: Float64Array, e: Float64Array,
  u: Float64Array, ou: number, ldu: number, vt: Float64Array, ovt: number, ldvt: number,
): number {
  if (n === 0) return 0
  if (n === 1) {
    u[ou] = dSign(1, d[0])
    vt[ovt] = 1
    d[0] = Math.abs(d[0])
    return 0
  }
  if (n > 25) throw new Error('dbdsdc: divide and conquer path (n > 25) not ported')
  dlaset(n, n, 0, 1, u, ou, ldu, 'A')
  dlaset(n, n, 0, 1, vt, ovt, ldvt, 'A')
  const work = new Float64Array(4 * n + 8)
  const info = dlasdq(n, d, e, vt, ovt, ldvt, u, ou, ldu, work)
  // L40: selection sort into decreasing order, swapping U columns and VT rows
  for (let ii = 2; ii <= n; ii++) {
    const i = ii - 1
    let kk = i
    let p = d[i - 1]
    for (let j = ii; j <= n; j++) {
      if (d[j - 1] > p) {
        kk = j
        p = d[j - 1]
      }
    }
    if (kk !== i) {
      d[kk - 1] = d[i - 1]
      d[i - 1] = p
      dswap(n, u, ou + (i - 1) * ldu, 1, u, ou + (kk - 1) * ldu, 1)
      dswap(n, vt, ovt + (i - 1), ldvt, vt, ovt + (kk - 1), ldvt)
    }
  }
  return info
}

/** dgemm('N','N', m, n, k, 1, a, lda, b, ldb, 0, c, ldc). */
function dgemmNN(
  m: number, n: number, k: number,
  a: Float64Array, oa: number, lda: number, b: Float64Array, ob: number, ldb: number,
  c: Float64Array, oc: number, ldc: number,
): void {
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < m; i++) c[oc + i + j * ldc] = 0
    for (let l = 0; l < k; l++) {
      const temp = 1 * b[ob + l + j * ldb]
      for (let i = 0; i < m; i++) c[oc + i + j * ldc] += temp * a[oa + i + l * lda]
    }
  }
}

function dlange(norm: 'M', m: number, n: number, a: Float64Array, oa: number, lda: number): number {
  void norm
  if (Math.min(m, n) === 0) return 0
  let value = 0
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < m; i++) {
      const temp = Math.abs(a[oa + i + j * lda])
      if (value < temp || Number.isNaN(temp)) value = temp
    }
  }
  return value
}

/** dlascl('G', 0, 0, cfrom, cto, m, n, a, lda). */
function dlasclG(cfrom: number, cto: number, m: number, n: number, a: Float64Array, oa: number, lda: number): void {
  if (n === 0 || m === 0) return
  const smlnum = SAFMIN
  const bignum = 1 / smlnum
  let cfromc = cfrom
  let ctoc = cto
  for (;;) {
    const cfrom1 = cfromc * smlnum
    let mul: number
    let done: boolean
    if (cfrom1 === cfromc) {
      mul = ctoc / cfromc
      done = true
    } else {
      const cto1 = ctoc / bignum
      if (cto1 === ctoc) {
        mul = ctoc
        done = true
        cfromc = 1
      } else if (Math.abs(cfrom1) > Math.abs(ctoc) && ctoc !== 0) {
        mul = smlnum
        done = false
        cfromc = cfrom1
      } else if (Math.abs(cto1) > Math.abs(cfromc)) {
        mul = bignum
        done = false
        ctoc = cto1
      } else {
        mul = ctoc / cfromc
        done = true
      }
    }
    for (let j = 0; j < n; j++) for (let i = 0; i < m; i++) a[oa + i + j * lda] *= mul
    if (done) break
  }
}

/**
 * cv::hal::SVD64f(At, astep, W, NULL, astep, Vt, vstep, m, n, n1 = n) for m >= 25 (lapack_SVD64f):
 * dgesdd('O', m, n, A = At as column-major m x n with lda = m, s, u = NULL, vt) followed by an
 * in-place transpose of vt. `At` holds n rows of length m (stride m); on return row i is the
 * i-th left singular vector. `W` gets n singular values, `Vt` (n x n row-major, stride n) the
 * right singular vectors as rows.
 */
export function lapackSvdOverwrite(At: Float64Array, W: Float64Array, Vt: Float64Array, m: number, n: number): void {
  const lda = m
  const ldvt = n
  const minmn = Math.min(m, n)
  const mnthr = Math.trunc((minmn * 11) / 6)
  if (m < n || m < mnthr || n > 25) throw new Error('lapackSvdOverwrite: only dgesdd path 2 (m >= 11n/6, n <= 25) is ported')
  const epsP = 4.440892098500626e-16 // dlamch("P") = eps * base
  const smlnum2 = Math.sqrt(SAFMIN) / epsP
  const bignum = 1 / smlnum2
  const anrm = dlange('M', m, n, At, 0, lda)
  let iscl = 0
  if (anrm > 0 && anrm < smlnum2) {
    iscl = 1
    dlasclG(anrm, smlnum2, m, n, At, 0, lda)
  } else if (anrm > bignum) {
    iscl = 1
    dlasclG(anrm, bignum, m, n, At, 0, lda)
  }

  // Path 2 (M >> N, JOBZ = 'O')
  const tau = new Float64Array(n)
  const work = new Float64Array(Math.max(m, n) * 4 + 64)
  const R = new Float64Array(n * n) // WORK(IR), ldwrkr = n
  dgeqr2(m, n, At, 0, lda, tau, 0, work)
  // copy R (upper triangle) to WORK(IR), zero below
  for (let j = 0; j < n; j++) for (let i = 0; i <= j; i++) R[i + j * n] = At[i + j * lda]
  dlaset(n - 1, n - 1, 0, 0, R, 1, n, 'L')
  dorg2r(m, n, n, At, 0, lda, tau, 0, work)
  const e = new Float64Array(n)
  const tauq = new Float64Array(n)
  const taup = new Float64Array(n)
  dgebd2(n, n, R, 0, n, W, e, tauq, taup, work)
  const Um = new Float64Array(n * n) // WORK(IU), n x n
  const VT = new Float64Array(n * n)
  const info = dbdsdcUI(n, W, e, Um, 0, n, VT, 0, ldvt)
  void info
  // U := Q_R * U ; VT := VT * P_R'
  dorm2r('L', 'N', n, n, n, R, 0, n, tauq, 0, Um, 0, n, work)
  // dormbr('P','R','T'): dormlq(side R, trans N, mi = n, ni = n - 1, k = n - 1, A(1,2), tau = taup, C(1,2))
  if (n > 1) dorml2('R', 'N', n, n - 1, n - 1, R, n, n, taup, 0, VT, ldvt, ldvt, work)
  // A := Q * U (dgemm into WORK(IR), copied back to A)
  const chunk = new Float64Array(m * n)
  dgemmNN(m, n, n, At, 0, lda, Um, 0, n, chunk, 0, m)
  At.set(chunk)

  if (iscl === 1) {
    if (anrm > bignum) dlasclG(bignum, anrm, minmn, 1, W, 0, minmn)
    if (anrm < smlnum2) dlasclG(smlnum2, anrm, minmn, 1, W, 0, minmn)
  }

  // transpose_square_inplace(vt, ldv, n): row-major Vt[i][j] = VT(i, j)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Vt[i * n + j] = VT[i + j * ldvt]
}
