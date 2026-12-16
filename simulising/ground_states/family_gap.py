"""Signed energy gap per site between two block families."""

from dataclasses import dataclass, replace
from fractions import Fraction
from time import monotonic_ns

from ..ising.bessel import prepare, profile, relative
from ..ising.energy import AffineEnergy, build_ewald_evaluator
from ..ising.model import BlockPattern, RectangularTorus
from .candidates import Family, candidate_groups, energy_key
from .gap import GapCurve, GapMinimum, GapPoint, gap_curve, gap_minimum
from .stability import Interval


@dataclass(frozen=True)
class FamilyGap:
    torus: RectangularTorus
    p: Fraction
    family: Family
    reference: Family
    domain: Interval
    epsilon: Fraction
    minimum: GapMinimum | None = None
    curve: GapCurve | None = None
    bessel_used: bool = False
    timed_out: bool = False

    @property
    def epsilon_reached(self):
        if self.minimum is None:
            return False
        lo, hi = self.minimum.minimum_bounds
        return hi - lo <= self.epsilon and (
            self.curve is None or all(
                v.upper - v.lower <= self.epsilon
                for v in self.curve.points
            )
        )


def _plan(patterns, torus, p, check):
    for pattern in tuple(patterns.values()):
        check()
        axis = profile(pattern)
        if axis and axis[0] != axis[1]:
            if pattern.hx == 1 and torus.lx % 2 == 0:
                stripe = BlockPattern(torus, 1, torus.ly)
            else:
                stripe = BlockPattern(torus, torus.lx, 1)
            patterns.setdefault(energy_key(stripe), stripe)
            return prepare(tuple(patterns.values()), p, check)
    return None


def compare_families(
    torus: RectangularTorus,
    p: Fraction,
    family: Family,
    reference: Family,
    j_min: Fraction,
    j_max: Fraction,
    epsilon: Fraction,
    *,
    time_limit_ms: int,
    bessel: bool = False,
    curve: bool = False,
) -> FamilyGap:
    """Bound min(family) - min(reference) on a closed J interval."""
    if not all(
        isinstance(v, Fraction)
        for v in (p, j_min, j_max, epsilon)
    ):
        raise TypeError("parameters must be Fractions")

    if p < 3 or not 0 <= j_min <= j_max or epsilon < 0:
        raise ValueError(
            "require p >= 3, 0 <= j_min <= j_max, epsilon >= 0"
        )

    if type(time_limit_ms) is not int or time_limit_ms < 0:
        raise ValueError(
            "time_limit_ms must be a nonnegative integer"
        )

    deadline = monotonic_ns() + time_limit_ms * 1_000_000

    def check():
        if monotonic_ns() >= deadline:
            raise TimeoutError

    family, reference = Family(family), Family(reference)

    result = FamilyGap(
        torus, p, family, reference, (j_min, j_max), epsilon
    )

    patterns = {}

    def select(name):
        keys = []
        for group in candidate_groups(torus, check, family=name):
            check()
            key = energy_key(group[0])
            patterns.setdefault(key, group[0])
            keys.append(key)
        return keys

    try:
        check()

        left = select(family)
        right = left if family == reference else select(reference)

        zero = Fraction(0)

        if set(left) == set(right):
            points = tuple(
                GapPoint(j, zero, zero)
                for j in sorted({j_min, j_max})
            )
            return replace(
                result,
                minimum=GapMinimum((zero, zero), j_min),
                curve=GapCurve(points) if curve else None,
            )

        plan = _plan(patterns, torus, p, check) if bessel else None

        width = epsilon / 4 if epsilon else Fraction(1, 1024)

        while True:
            check()

            evaluator = build_ewald_evaluator(
                torus, p, width, check=check
            )

            lines = tuple(
                evaluator.coefficients(
                    patterns.values(), check=check
                )
            )

            if plan is not None:
                bounds = [
                    (e.intercept_lower, e.intercept_upper)
                    for e in lines
                ]

                shifted = relative(plan, bounds, zero, check)

                lines = tuple(
                    AffineEnergy(e.slope, lo, hi)
                    for e, (lo, hi) in zip(
                        lines, shifted, strict=True
                    )
                )

            by_key = dict(zip(patterns, lines, strict=True))
            a = tuple(by_key[k] for k in left)
            b = tuple(by_key[k] for k in right)

            check()

            if curve:
                data = gap_curve(a, b, j_min, j_max)
                minimum = GapMinimum(
                    data.minimum_bounds, data.witness.j
                )
            else:
                data = None
                minimum = gap_minimum(a, b, j_min, j_max)

            result = replace(
                result,
                minimum=minimum,
                curve=data,
                bessel_used=plan is not None,
            )

            check()

            if result.epsilon_reached:
                return result

            width /= 16

    except TimeoutError:
        return replace(result, timed_out=True)
