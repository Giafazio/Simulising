"""Find stability intervals from lower envelopes of affine energy bounds."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby

from ..ising.energy import AffineEnergy


Interval = tuple[Fraction, Fraction]


@dataclass(frozen=True)
class StabilityRange:
    possible: Interval | None
    guaranteed: Interval | None


@dataclass(frozen=True)
class _Line:
    slope: Fraction
    intercept: Fraction


def _crossing(first: _Line, second: _Line) -> Fraction:
    return (second.intercept - first.intercept) / (first.slope - second.slope)


class _Envelope:
    """Lower envelope of lines inserted in strictly decreasing slope order."""

    def __init__(self):
        self.lines: list[_Line] = []
        self.breaks: list[Fraction] = []

    def add(self, line: _Line) -> None:
        while self.lines:
            crossing = _crossing(self.lines[-1], line)
            if not self.breaks or crossing > self.breaks[-1]:
                self.breaks.append(crossing)
                break
            self.lines.pop()
            self.breaks.pop()
        self.lines.append(line)

    def left_bound(self, line: _Line, start: Fraction) -> Fraction:
        """Find where a line of smaller slope first lies below or on the envelope."""
        if not self.lines:
            return start

        left, right = 0, len(self.breaks)
        while left < right:
            mid = (left + right) // 2
            if _crossing(self.lines[mid], line) <= self.breaks[mid]:
                right = mid
            else:
                left = mid + 1
        return max(start, _crossing(self.lines[left], line))


def _ranges(
    energies: Sequence[AffineEnergy],
    order: list[int],
    domain: Interval,
    guaranteed: bool,
    check: Callable[[], None] | None,
) -> list[Interval | None]:
    ranges: list[Interval | None] = [domain] * len(energies)

    for sign, indices in ((1, order), (-1, reversed(order))):
        envelope = _Envelope()
        for slope, group in groupby(indices, key=lambda i: energies[i].slope):
            parallel = None
            for i in group:
                if check is not None:
                    check()
                energy = energies[i]
                target = energy.intercept_lower
                competitor = energy.intercept_upper
                if guaranteed:
                    target, competitor = competitor, target

                interval = ranges[i]
                if parallel is not None and target > parallel:
                    ranges[i] = None
                elif interval is not None:
                    lo, hi = interval
                    line = _Line(sign * slope, target)
                    if sign == 1:
                        lo = envelope.left_bound(line, lo)
                    else:
                        hi = -envelope.left_bound(line, -hi)
                    ranges[i] = (lo, hi) if lo <= hi else None

                if parallel is None or competitor < parallel:
                    parallel = competitor
            envelope.add(_Line(sign * slope, parallel))
    return ranges


def stability_ranges(
    energies: Sequence[AffineEnergy],
    j_min: Fraction,
    j_max: Fraction,
    *,
    check: Callable[[], None] | None = None,
) -> tuple[StabilityRange, ...]:
    """Return possible and guaranteed minimum ranges in input order."""
    if not isinstance(j_min, Fraction) or not isinstance(j_max, Fraction):
        raise TypeError("J endpoints must be Fractions")
    if not 0 <= j_min <= j_max:
        raise ValueError("require 0 <= j_min <= j_max")
    if not energies:
        raise ValueError("at least one energy is required")

    order = sorted(range(len(energies)), key=lambda i: energies[i].slope, reverse=True)
    domain = (j_min, j_max)
    possible = _ranges(energies, order, domain, False, check)
    guaranteed = _ranges(energies, order, domain, True, check)
    return tuple(
        StabilityRange(p, g) for p, g in zip(possible, guaranteed, strict=True)
    )
