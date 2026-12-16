"""Exact cyclic correlations for finite profiles with alternating spin blocks.

Each call to opposite_count uses at most four segments of one period.
A cyclic correlation needs at most two such counts, independently of L.
The cost of integer arithmetic still depends on the bit length of L.
"""

from fractions import Fraction


def infinite_correlation(h, r):
    """Return the correlation of the period-2h profile, or 1 for h=None."""
    if h is None:
        return Fraction(1)
    if not isinstance(h, int) or h < 1:
        raise ValueError("positive integer width required")
    a = r % (2 * h)
    return 1 - Fraction(2 * min(a, 2 * h - a), h)


def _prefix_interval(n, period, a, b):
    """Count x in [0, n) with x mod period in [a, b)."""
    q, remainder = divmod(n, period)
    return q * (b - a) + max(0, min(remainder, b) - a)


def opposite_count(h, start, length, shift):
    """Count opposite spin pairs over a finite interval of the period-2h profile."""
    period = 2 * h
    shift %= period
    cuts = sorted({0, h, (-shift) % period, (h - shift) % period, period})
    result = 0
    for a, b in zip(cuts, cuts[1:]):
        if (a // h) % 2 != (((a + shift) % period) // h) % 2:
            result += (
                _prefix_interval(start + length, period, a, b)
                - _prefix_interval(start, period, a, b)
            )
    return result


def finite_correlation(L, h, r):
    """Return the exact cyclic correlation divided by L."""
    return Fraction(finite_correlation_sum(L, h, r), L)


def finite_correlation_sum(L, h, r):
    """Return the unnormalized cyclic correlation using integer arithmetic."""
    if type(L) is not int or L < 3 or type(h) is not int or not 1 <= h <= L:
        raise ValueError("require integer L >= 3 and 1 <= h <= L")
    r %= L
    opposite = (
        opposite_count(h, 0, L - r, r)
        + opposite_count(h, L - r, r, r - L)
    )
    return L - 2 * opposite


def seam_correlation_bound(L, r):
    """Bound the finite and infinite correlation difference uniformly in h."""
    return min(Fraction(2), Fraction(6 * abs(r), L))
