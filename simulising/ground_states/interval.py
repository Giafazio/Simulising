"""Certified block-pattern search on a closed interval of J, for p >= 3."""

from dataclasses import dataclass, replace
from fractions import Fraction
from time import monotonic_ns

from ..ising.bessel import prepare, relative
from ..ising.energy import AffineEnergy, build_ewald_evaluator
from ..ising.model import BlockPattern, RectangularTorus
from .candidates import candidate_groups
from .diagram import Diagram, build_diagram
from .stability import Interval
from .windows import Status


@dataclass(frozen=True)
class IntervalResult:
    torus: RectangularTorus
    p: Fraction
    domain: Interval
    epsilon: Fraction
    delta_j: Fraction
    groups: tuple[tuple[BlockPattern, ...], ...]
    energies: tuple[AffineEnergy, ...]
    diagram: Diagram | None
    transitions: tuple[Interval, ...]
    gap_bound: Fraction
    timed_out: bool
    family: str = "uniform, stripes in both directions and block checkerboards"

    comparison: tuple[AffineEnergy, ...] = ()

    @property
    def bessel_used(self) -> bool:
        return bool(self.comparison)

    @property
    def epsilon_reached(self) -> bool:
        return self.gap_bound <= self.epsilon

    @property
    def delta_j_reached(self) -> bool:
        if self.diagram is None:
            return False

        if any(
            w.status is Status.UNRESOLVED
            for w in self.diagram.windows
        ):
            return False

        if any(b - a > self.delta_j for a, b in self.transitions):
            return False

        # A guaranteed phase can still tie another slope
        # at a domain endpoint.
        for j in self.domain:
            if any(a <= j <= b for a, b in self.transitions):
                continue

            slopes = set()

            for energy, limits in zip(
                self.energies,
                self.diagram.ranges,
                strict=True,
            ):
                span = limits.possible

                if span is not None and span[0] <= j <= span[1]:
                    slopes.add(energy.slope)

                    if len(slopes) > 1:
                        return False

        return True

    def candidate_at(self, j: Fraction) -> tuple[BlockPattern, ...]:
        if not isinstance(j, Fraction) or not self.domain[0] <= j <= self.domain[1]:
            raise ValueError("j must be a Fraction in the requested interval")
        if self.diagram is not None:
            for i, limits in enumerate(self.diagram.ranges):
                span = limits.guaranteed
                if span is not None and span[0] <= j <= span[1]:
                    return self.groups[i]
        best = min(range(len(self.groups)), key=lambda i: self.energies[i].at(j)[1])
        return self.groups[best]


def _transition_intervals(diagram: Diagram, energies) -> tuple[Interval, ...]:
    slopes = {}
    for energy, limits in zip(energies, diagram.ranges, strict=True):
        if limits.guaranteed is not None:
            for endpoint in limits.guaranteed:
                slopes.setdefault(endpoint, set()).add(energy.slope)

    intervals = {(j, j) for j, values in slopes.items() if len(values) > 1}
    for window in diagram.windows:
        if window.status is Status.TRANSITION and not window.guaranteed:
            intervals.add(window.interval)
    return tuple(sorted(intervals))


def minimize_interval(
    torus: RectangularTorus,
    p: Fraction,
    j_min: Fraction,
    j_max: Fraction,
    epsilon: Fraction,
    delta_j: Fraction,
    *,
    time_limit_ms: int,
    bessel: bool = False,
) -> IntervalResult:
    if not all(isinstance(v, Fraction) for v in (p, j_min, j_max, epsilon, delta_j)):
        raise TypeError("parameters must be Fractions")
    if p < 3 or not 0 <= j_min <= j_max or epsilon < 0 or delta_j <= 0:
        raise ValueError("require p >= 3, 0 <= j_min <= j_max, epsilon >= 0, delta_j > 0")
    if type(time_limit_ms) is not int or time_limit_ms < 0:
        raise ValueError("time_limit_ms must be a nonnegative integer")

    deadline = monotonic_ns() + time_limit_ms * 1_000_000

    def check():
        if monotonic_ns() >= deadline:
            raise TimeoutError

    zero = Fraction(0)
    uniform = BlockPattern(torus, torus.lx, torus.ly)
    result = IntervalResult(
        torus, p, (j_min, j_max), epsilon, delta_j, ((uniform,),),
        (AffineEnergy(zero, zero, zero),), None, (), Fraction(16), False,
    )

    try:
        groups = candidate_groups(torus, check)
        energies = []
        for group in groups:
            check()
            pattern = group[0]
            slope = 2 - pattern.correlation(1, 0) - pattern.correlation(0, 1)
            energies.append(AffineEnergy(slope, Fraction(-16) if slope else zero, zero))

        width = Fraction(1, 1024)
        plan = None
        refine = False
        while True:
            check()
            comparison = ()
            if plan is not None:
                bounds = [(e.intercept_lower, e.intercept_upper) for e in energies]
                shifted = relative(plan, bounds, zero, check)
                comparison = tuple(
                    AffineEnergy(e.slope, lo, hi)
                    for e, (lo, hi) in zip(energies, shifted, strict=True)
                )
            diagram = build_diagram(comparison or energies, j_min, j_max, check=check)
            pending = []
            for i, limits in enumerate(diagram.ranges):
                check()
                if limits.possible is None:
                    continue
                energy = energies[i]
                if energy.intercept_lower < energy.intercept_upper:
                    pending.append(i)

            gap = max(
                (energies[i].intercept_upper - energies[i].intercept_lower
                 for i in pending),
                default=zero,
            )
            if all(w.guaranteed for w in diagram.windows):
                gap = zero

            result = replace(
                result,
                groups=groups,
                energies=tuple(energies),
                diagram=diagram,
                comparison=comparison,
                transitions=_transition_intervals(diagram, energies),
                gap_bound=gap,
            )
            if refine:
                refine = False
                plan = prepare([group[0] for group in groups], p, check)
                if plan is not None:
                    continue
            if not pending or (result.epsilon_reached and result.delta_j_reached):
                return result

            if plan is not None and plan[0] not in pending:
                pending.append(plan[0])
            evaluator = build_ewald_evaluator(torus, p, width, check=check)
            patterns = (groups[i][0] for i in pending)
            values = evaluator.coefficients(patterns, check=check)
            for i, value in zip(pending, values, strict=True):
                old = energies[i]
                lo = max(old.intercept_lower, value.intercept_lower)
                hi = min(old.intercept_upper, value.intercept_upper)
                if lo > hi:
                    raise ArithmeticError("inconsistent energy bounds")
                energies[i] = AffineEnergy(old.slope, lo, hi)
            refine = bessel and width == Fraction(1, 1024)
            width /= 16
    except TimeoutError:
        return replace(result, timed_out=True)
