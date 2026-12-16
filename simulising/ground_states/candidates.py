"""Candidate block patterns for the p >= 3 ground-state search."""

from collections.abc import Callable, Iterator
from enum import StrEnum

from ..ising.model import BlockPattern, RectangularTorus


_MAX_SMALL_WIDTH = 9


class Family(StrEnum):
    """Families defined by nominal widths, before symmetry reduction."""

    ALL = "all"
    UNIFORM = "uniform"
    STRIPES = "stripes"
    STRIPES_X = "stripes-x"
    STRIPES_Y = "stripes-y"
    CHECKERBOARDS = "checkerboards"
    THIN = "thin-checkerboards"
    LARGE = "large-checkerboards"


def _sector_widths(side: int) -> Iterator[int]:
    """Yield the retained nonuniform widths in increasing order."""
    last_site = side - 1
    width = 1
    previous_wall_count = 0

    while width <= last_site:
        quotient = last_site // width
        width = last_site // quotient + 1
        wall_count = quotient + quotient % 2

        if wall_count == previous_wall_count:
            continue
        previous_wall_count = wall_count

        lower = (side + wall_count) // (wall_count + 1)
        upper = last_site // (wall_count - 1)
        below, remainder = divmod(side, wall_count)

        if lower <= below <= upper:
            yield below
        if remainder and lower <= below + 1 <= upper:
            yield below + 1


def block_candidates(
    torus: RectangularTorus,
    *,
    family: Family = Family.ALL,
) -> Iterator[BlockPattern]:
    """Preserve all minima of the requested family for p >= 3 and J >= 0.

    Stripes-x vary along x, stripes-y along y. Only the unrestricted
    search can discard checkerboards with both widths above nine.
    """
    family = Family(family)
    lx, ly = torus.lx, torus.ly

    if family in (Family.ALL, Family.UNIFORM):
        yield BlockPattern(torus, lx, ly)

    if family in (Family.ALL, Family.STRIPES, Family.STRIPES_X):
        for hx in _sector_widths(lx):
            yield BlockPattern(torus, hx, ly)

    if family in (Family.ALL, Family.STRIPES, Family.STRIPES_Y):
        for hy in _sector_widths(ly):
            yield BlockPattern(torus, lx, hy)

    if family == Family.THIN:
        for hy in _sector_widths(ly):
            yield BlockPattern(torus, 1, hy)
        for hx in _sector_widths(lx):
            if hx != 1:
                yield BlockPattern(torus, hx, 1)
        return

    if family not in (Family.ALL, Family.CHECKERBOARDS, Family.LARGE):
        return

    for hx in _sector_widths(lx):
        if family == Family.LARGE and hx == 1:
            continue
        for hy in _sector_widths(ly):
            if family == Family.LARGE and hy == 1:
                continue
            if family == Family.ALL and min(hx, hy) > _MAX_SMALL_WIDTH:
                break
            yield BlockPattern(torus, hx, hy)


def _period_key(side: int, width: int) -> tuple[int, int]:
    if width == side:
        return (1, 1)
    if side % (2 * width) == 0:
        return (2 * width, width)
    return (side, width)


def energy_key(pattern: BlockPattern) -> tuple:
    """Equal keys prove equal energies, even across distinct torus classes."""
    x = _period_key(pattern.torus.lx, pattern.hx)
    y = _period_key(pattern.torus.ly, pattern.hy)
    return tuple(sorted((x, y)))


def candidate_groups(
    torus: RectangularTorus,
    check: Callable[[], None],
    *,
    family: Family = Family.ALL,
) -> tuple[tuple[BlockPattern, ...], ...]:
    """Group equal-energy representatives, retaining distinct symmetry classes."""
    seen = set()
    groups = {}
    for pattern in block_candidates(torus, family=family):
        check()
        symmetry = pattern.symmetry_key()
        if symmetry not in seen:
            seen.add(symmetry)
            groups.setdefault(energy_key(pattern), []).append(pattern)
    return tuple(tuple(group) for group in groups.values())
