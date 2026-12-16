"""Bounds on intercept differences from a period-two stripe."""

from fractions import Fraction
from math import ceil

from flint import arb, ctx

from .analytic_correlations import finite_correlation_sum
from .energy import _ball, _fraction


def profile(b):
    """Return the transverse (side, width), or None without perfect alternation."""
    if b.hx == 1 and b.torus.lx % 2 == 0:
        return b.torus.ly, b.hy
    if b.hy == 1 and b.torus.ly % 2 == 0:
        return b.torus.lx, b.hx
    return None


def _k(z, nu, check):
    if nu == Fraction(3, 2):
        return (arb.pi() / (2 * z)).sqrt() * (-z).exp() * (1 + 1 / z)
    if nu.denominator != 1:
        v = _ball(nu)
        return arb.pi() * (z.bessel_i(-v) - z.bessel_i(v)) / (2 * v.sin_pi())

    # K0 and K1 from the harmonic series and its derivative.
    y = z * z / 4
    term, harmonic = arb(1), arb(0)
    a, b = arb(0), arb(0)
    k = 0
    while True:
        k += 1
        if k % 32 == 0:
            check()
        term *= y / (k * k)
        harmonic += arb(1) / k
        a += harmonic * term
        b += k * harmonic * term
        bound = 2 * k * k * term
        if 2 * y < k * k and bound < arb(2)**(-ctx.prec // 2):
            break
    error = arb(0, bound.upper())
    log = (z / 2).log() + arb.const_euler()
    i0 = z.bessel_i(0)
    prev = a + error - log * i0
    curr = i0 / z + log * z.bessel_i(1) - 2 * (b + error) / z
    for j in range(1, int(nu)):
        check()
        prev, curr = curr, prev + 2 * j * curr / z
    return curr


def differences(p, profiles, bits, check):
    """Enclose A(1,h) - A(stripe 1) to absolute width 2**(-bits)."""
    if p < 3 or bits < 1:
        raise ValueError("require p >= 3 and positive precision")
    profiles = tuple(profiles)
    target = Fraction(1, 2**bits)
    p = Fraction(p)
    nu = (p - 1) / 2
    # For mn > size the omitted absolute sum is at most this times 20**(-size).
    tail = Fraction(16 * 32**ceil(nu))
    size = 0
    while tail > target / 4:
        check()
        size += 1
        tail /= 20

    precision = max(2 * bits + 10 * size + 64, p.denominator.bit_length() + 64)
    while True:
        check()
        with ctx.workprec(precision):
            pi = arb.pi()
            scale = 4 * pi.sqrt() / _ball(p / 2).gamma()
            weights = [arb(0) for _ in range(size + 1)]
            for ell in range(1, size + 1):
                check()
                factor = scale * _k(pi * ell, nu, check)
                for m in range(1, ell + 1, 2):
                    if ell % m == 0:
                        n = ell // m
                        weights[n] += factor * (pi * m / (2 * n))**_ball(nu)

            result = {}
            for side, h in profiles:
                check()
                if h == side:
                    result[side, h] = (Fraction(0), Fraction(0))
                    continue
                total = arb(0)
                for n in range(1, size + 1):
                    count = finite_correlation_sum(side, h, n) - side
                    total += count * weights[n]
                total /= side
                if not total.is_finite():
                    break
                lo = _fraction(total.lower()) - tail
                hi = _fraction(total.upper())
                if hi - lo > target:
                    break
                result[side, h] = (lo, hi)
            else:
                return result
        precision *= 2


def prepare(patterns, p, check):
    """Return stripe index, transverse profiles and relative intercepts."""
    axes = tuple(profile(b) for b in patterns)
    targets = {a for a in axes if a and a[0] != a[1]}
    if not targets:
        return None
    ref = next(i for i, a in enumerate(axes) if a and a[0] == a[1])
    # Heuristic starting resolution for the exponentially small phase spacings.
    bits = 64 + 5 * max(h for side, h in targets)
    targets.add(axes[ref])
    return ref, axes, differences(p, targets, bits, check)


def relative(plan, bounds, j, check):
    """Shift all energy intervals by the same stripe energy at J."""
    ref, axes, values = plan
    lower, upper = bounds[ref]
    result = []
    for axis, (a, b) in zip(axes, bounds, strict=True):
        check()
        lo, hi = a - upper, b - lower
        if axis:
            side, h = axis
            if h == side:
                lo, hi = Fraction(0), Fraction(0)
            else:
                x, y = values[axis]
                shift = j * (1 - Fraction(finite_correlation_sum(side, h, 1), side))
                lo, hi = max(lo, x + shift), min(hi, y + shift)
                if lo > hi:
                    raise ArithmeticError("inconsistent Ewald and Bessel bounds")
        result.append((lo, hi))
    return result
