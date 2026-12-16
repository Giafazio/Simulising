"""Build a closed cover of the J domain from affine energy bounds."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

from ..ising.energy import AffineEnergy
from .stability import Interval, StabilityRange, stability_ranges
from .windows import Window, classify_window


@dataclass(frozen=True)
class Diagram:
    ranges: tuple[StabilityRange, ...]
    windows: tuple[Window, ...]


def _pieces(domain: Interval, ranges: Sequence[StabilityRange]) -> list[Interval]:
    cuts = set(domain)
    for limits in ranges:
        if limits.guaranteed is not None:
            cuts.update(limits.guaranteed)
    if len(cuts) == 1:
        return [domain]
    return list(pairwise(sorted(cuts)))


def build_diagram(
    energies: Sequence[AffineEnergy],
    j_min: Fraction,
    j_max: Fraction,
    *,
    check: Callable[[], None] | None = None,
) -> Diagram:
    """Classify closed pieces in increasing J, preserving input indices."""
    domain = (j_min, j_max)
    ranges = stability_ranges(energies, j_min, j_max, check=check)
    pieces = _pieces(domain, ranges)
    starts = [left for left, right in pieces]
    ends = [right for left, right in pieces]
    candidates = [[] for _ in pieces]

    for i, limits in enumerate(ranges):
        if limits.possible is None:
            continue
        lo, hi = limits.possible
        first = bisect_left(ends, lo)
        stop = bisect_right(starts, hi)
        for k in range(first, stop):
            if check is not None:
                check()
            candidates[k].append(i)

    result = []
    for interval, indices in zip(pieces, candidates, strict=True):
        if check is not None:
            check()
        local = classify_window(
            domain,
            interval,
            [energies[i] for i in indices],
            [ranges[i] for i in indices],
        )
        result.append(Window(
            interval,
            local.status,
            tuple(indices[i] for i in local.possible),
            tuple(indices[i] for i in local.guaranteed),
        ))
    return Diagram(ranges, tuple(result))
