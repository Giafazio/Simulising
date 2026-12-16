"""Classify a closed J interval using certified stability ranges."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from ..ising.energy import AffineEnergy
from .stability import Interval, StabilityRange


class Status(Enum):
    STABLE = "stable"
    TRANSITION = "transition"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class Window:
    interval: Interval
    status: Status
    possible: tuple[int, ...]
    guaranteed: tuple[int, ...]

    @property
    def transition_pair(self) -> tuple[int, int] | None:
        if self.status is Status.TRANSITION and len(self.possible) == 2:
            return self.possible[0], self.possible[1]
        return None


def _forced_transition(interval, energies, common):
    """Test whether every compatible choice forces a change of slope."""

    for j in interval:
        upper = min(e.at(j)[1] for e in energies)

        slopes = {
            e.slope
            for e in energies
            if e.at(j)[1] == upper
        }

        common = [
            i for i in common
            if energies[i].at(j)[0] < upper
            or slopes == {energies[i].slope}
        ]

        if not common:
            return True

    return False


def classify_window(
    domain: Interval,
    interval: Interval,
    energies: Sequence[AffineEnergy],
    ranges: Sequence[StabilityRange],
) -> Window:
    """Use ranges computed for the same energies on the entire domain."""

    left, right = interval

    if not domain[0] <= left <= right <= domain[1]:
        raise ValueError("window outside the analysis domain")

    if not energies or len(energies) != len(ranges):
        raise ValueError("one stability range per energy is required")

    possible = []
    guaranteed = []
    witnessed_slopes = set()
    common = []

    for i, limits in enumerate(ranges):
        if limits.possible is None:
            continue

        lo, hi = limits.possible

        if hi < left or lo > right:
            continue

        possible.append(i)

        if lo <= left and right <= hi:
            common.append(i)

        if limits.guaranteed is None:
            continue

        lo, hi = limits.guaranteed

        if lo <= right and left <= hi:
            witnessed_slopes.add(energies[i].slope)

        if lo <= left and right <= hi:
            guaranteed.append(i)

    if not possible:
        raise ArithmeticError("no possible minimizer in the window")

    if len(witnessed_slopes) >= 2 or not common:
        status = Status.TRANSITION

    elif guaranteed:
        status = Status.STABLE

    elif _forced_transition(interval, energies, common):
        status = Status.TRANSITION

    else:
        status = Status.UNRESOLVED

    if status is Status.TRANSITION and len(possible) == 2:
        possible.sort(
            key=lambda i: energies[i].slope,
            reverse=True,
        )

    return Window(
        interval,
        status,
        tuple(possible),
        tuple(guaranteed),
    )
