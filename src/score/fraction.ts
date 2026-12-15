// Derived from homr (https://github.com/liebharc/homr), AGPL-3.0 with the homr app permission.
// Exact rational arithmetic standing in for Python's `fractions.Fraction`, as
// used by homr/transformer/vocabulary.py and homr/music_xml_generator.py.
// Numerators/denominators stay small (note durations), so plain JS integers
// are exact; every operation asserts it stays within the safe-integer range.

function gcd(a: number, b: number): number {
  a = Math.abs(a)
  b = Math.abs(b)
  while (b) {
    const t = a % b
    a = b
    b = t
  }
  return a
}

function checkInt(n: number): number {
  if (!Number.isSafeInteger(n)) throw new RangeError(`Fraction component not a safe integer: ${n}`)
  return n
}

/** Immutable, always-normalised fraction (denominator > 0, gcd 1), like Python's Fraction. */
export class Fraction {
  readonly num: number
  readonly den: number

  constructor(num: number, den = 1) {
    checkInt(num)
    checkInt(den)
    if (den === 0) throw new RangeError('Fraction(_, 0)')
    if (den < 0) {
      num = -num
      den = -den
    }
    const g = gcd(num, den) || 1
    this.num = num / g + 0 // +0 turns -0 into 0
    this.den = den / g
  }

  static readonly ZERO = new Fraction(0)

  static from(v: Fraction | number): Fraction {
    return v instanceof Fraction ? v : new Fraction(v)
  }

  add(o: Fraction | number): Fraction {
    const b = Fraction.from(o)
    return new Fraction(this.num * b.den + b.num * this.den, this.den * b.den)
  }

  sub(o: Fraction | number): Fraction {
    const b = Fraction.from(o)
    return new Fraction(this.num * b.den - b.num * this.den, this.den * b.den)
  }

  mul(o: Fraction | number): Fraction {
    const b = Fraction.from(o)
    return new Fraction(this.num * b.num, this.den * b.den)
  }

  div(o: Fraction | number): Fraction {
    const b = Fraction.from(o)
    return new Fraction(this.num * b.den, this.den * b.num)
  }

  /** -1 / 0 / 1 */
  cmp(o: Fraction | number): number {
    const b = Fraction.from(o)
    const l = this.num * b.den
    const r = b.num * this.den
    return l < r ? -1 : l > r ? 1 : 0
  }

  eq(o: Fraction | number): boolean {
    return this.cmp(o) === 0
  }

  lt(o: Fraction | number): boolean {
    return this.cmp(o) < 0
  }

  gt(o: Fraction | number): boolean {
    return this.cmp(o) > 0
  }

  isZero(): boolean {
    return this.num === 0
  }

  /** Python `int(Fraction)`: truncation toward zero. */
  trunc(): number {
    return Math.trunc(this.num / this.den)
  }

  /** Python `str(Fraction)`: "3/4" or "1". */
  toString(): string {
    return this.den === 1 ? String(this.num) : `${this.num}/${this.den}`
  }

  /** Hashable key (normalised), e.g. for Map keys. */
  key(): string {
    return `${this.num}/${this.den}`
  }
}
