"""Certified bounds on the difference of two minimum energies per site."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from heapq import merge

from ..ising.energy import AffineEnergy
from .stability import Interval, _Envelope, _Line


@dataclass(frozen=True)
class GapPoint:
    j: Fraction
    lower: Fraction
    upper: Fraction


@dataclass(frozen=True)
class GapCurve:
    """Interpolate each bound linearly between consecutive points."""

    points: tuple[GapPoint, ...]

    @property
    def witness(self) -> GapPoint:
        """First point attaining the smallest upper bound."""
        return min(self.points, key=lambda point: point.upper)

    @property
    def minimum_bounds(self) -> Interval:
        return min(point.lower for point in self.points), self.witness.upper


@dataclass(frozen=True)
class GapMinimum:
    """Bounds on the minimum and the first J attaining the upper bound."""

    minimum_bounds: Interval
    witness_j: Fraction


def _envelopes(lines: Sequence[AffineEnergy]) -> tuple[_Envelope, _Envelope]:
    intercepts = {}
    for line in lines:
        q = line.slope
        lo, hi = line.intercept_lower, line.intercept_upper
        previous = intercepts.get(q)
        if previous is not None:
            lo, hi = min(lo, previous[0]), min(hi, previous[1])
        intercepts[q] = lo, hi

    low, high = _Envelope(), _Envelope()
    for q in sorted(intercepts, reverse=True):
        lo, hi = intercepts[q]
        low.add(_Line(q, lo))
        high.add(_Line(q, hi))
    return low, high


def _prepare(family, reference, j_min, j_max):
    if not family or not reference:
        raise ValueError("both families must be nonempty")
    if not isinstance(j_min, Fraction) or not isinstance(j_max, Fraction):
        raise TypeError("J endpoints must be Fractions")
    if not 0 <= j_min <= j_max:
        raise ValueError("require 0 <= j_min <= j_max")
    return _envelopes(family), _envelopes(reference)


def _cuts(domain: Interval, *envelopes: _Envelope) -> Iterator[Fraction]:
    start, stop = domain
    yield start
    if start == stop:
        return
    last = start
    for j in merge(*(env.breaks for env in envelopes)):
        if j >= stop:
            break
        if j > last:
            yield j
            last = j
    yield stop


def _values(envelope: _Envelope, cuts: Sequence[Fraction]) -> Iterator[Fraction]:
    """Evaluate an envelope at sorted points in one forward pass."""
    i = 0
    for j in cuts:
        while i < len(envelope.breaks) and envelope.breaks[i] <= j:
            i += 1
        line = envelope.lines[i]
        yield line.intercept + line.slope * j


def gap_curve(
    family: Sequence[AffineEnergy],
    reference: Sequence[AffineEnergy],
    j_min: Fraction,
    j_max: Fraction,
) -> GapCurve:
    """Bound min(family) - min(reference) using a common energy origin."""
    (a, b), (c, d) = _prepare(family, reference, j_min, j_max)
    cuts = tuple(_cuts((j_min, j_max), a, b, c, d))
    values = (_values(env, cuts) for env in (a, b, c, d))
    return GapCurve(tuple(
        GapPoint(j, a_low - b_high, a_high - b_low)
        for j, a_low, a_high, b_low, b_high in zip(cuts, *values, strict=True)
    ))


def _minimum(family: _Envelope, reference: _Envelope, domain: Interval):
    # Between reference breakpoints the difference is concave.
    cuts = tuple(_cuts(domain, reference))
    pairs = zip(_values(family, cuts), _values(reference, cuts), cuts, strict=True)
    return min((a - b, j) for a, b, j in pairs)


def gap_minimum(
    family: Sequence[AffineEnergy],
    reference: Sequence[AffineEnergy],
    j_min: Fraction,
    j_max: Fraction,
) -> GapMinimum:
    """Bound the minimum signed gap without constructing the full curve."""
    (a_low, a_high), (b_low, b_high) = _prepare(family, reference, j_min, j_max)
    lower, _ = _minimum(a_low, b_high, (j_min, j_max))
    upper, witness_j = _minimum(a_high, b_low, (j_min, j_max))
    return GapMinimum((lower, upper), witness_j)
