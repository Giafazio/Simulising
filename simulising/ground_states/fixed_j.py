"""Minimize the per-site energy of block patterns at fixed J, for p >= 3."""

from dataclasses import dataclass
from fractions import Fraction
from time import monotonic_ns

from ..ising.bessel import prepare, relative
from ..ising.energy import build_ewald_evaluator
from ..ising.model import BlockPattern, RectangularTorus
from .candidates import block_candidates, energy_key


@dataclass(frozen=True)
class FixedJResult:
    torus: RectangularTorus
    p: Fraction
    j: Fraction
    epsilon: Fraction
    candidate: BlockPattern
    energy: tuple[Fraction, Fraction]
    gap_bound: Fraction
    tied: tuple[BlockPattern, ...]
    unresolved: tuple[BlockPattern, ...]
    enumeration_complete: bool
    timed_out: bool
    family: str = "uniform, stripes in both directions and block checkerboards"

    bessel_used: bool = False

    @property
    def exact(self) -> bool:
        return self.enumeration_complete and not self.unresolved

    @property
    def epsilon_reached(self) -> bool:
        return self.gap_bound <= self.epsilon


def minimize_fixed_j(
    torus: RectangularTorus,
    p: Fraction,
    j: Fraction,
    epsilon: Fraction,
    *,
    time_limit_ms: int,
    bessel: bool = False,
) -> FixedJResult:
    """Search until the minimum is proved or the time budget expires."""
    if not all(isinstance(v, Fraction) for v in (p, j, epsilon)):
        raise TypeError("p, j and epsilon must be Fractions")
    if p < 3 or j < 0 or epsilon < 0:
        raise ValueError("require p >= 3, j >= 0 and epsilon >= 0")
    if type(time_limit_ms) is not int or time_limit_ms < 0:
        raise ValueError("time_limit_ms must be a nonnegative integer")

    deadline = monotonic_ns() + time_limit_ms * 1_000_000

    def check():
        if monotonic_ns() >= deadline:
            raise TimeoutError

    uniform = BlockPattern(torus, torus.lx, torus.ly)
    zero = Fraction(0)
    floor = Fraction(-16)
    groups = {energy_key(uniform): [uniform]}
    bounds = {energy_key(uniform): (zero, zero)}
    seen = {uniform.symmetry_key()}
    used = False
    complete = False
    timed_out = False
    width = Fraction(1, 1024)

    try:
        for pattern in block_candidates(torus):
            check()
            symmetry = pattern.symmetry_key()
            if symmetry in seen:
                continue
            seen.add(symmetry)
            key = energy_key(pattern)
            groups.setdefault(key, []).append(pattern)
            slope = 2 - pattern.correlation(1, 0) - pattern.correlation(0, 1)
            bounds[key] = (floor + j * slope, j * slope)
        complete = True

        while True:
            check()
            best_upper = min(hi for lo, hi in bounds.values())
            active = [key for key, (lo, hi) in bounds.items() if lo <= best_upper]
            if len(active) == 1:
                break
            pending = [key for key in active if bounds[key][0] < bounds[key][1]]
            if not pending:
                break

            evaluator = build_ewald_evaluator(torus, p, width, check=check)
            patterns = (groups[key][0] for key in pending)
            energies = evaluator.coefficients(patterns, check=check)
            for key, energy in zip(pending, energies, strict=True):
                lo, hi = energy.at(j)
                old_lo, old_hi = bounds[key]
                lo, hi = max(old_lo, lo), min(old_hi, hi)
                if lo > hi:
                    raise ArithmeticError("inconsistent energy bounds")
                bounds[key] = (lo, hi)
            if bessel and width == Fraction(1, 1024):
                keys = list(bounds)
                plan = prepare([groups[k][0] for k in keys], p, check)
                if plan is not None:
                    shifted = relative(plan, list(bounds.values()), j, check)
                    limit = min(hi for lo, hi in shifted)
                    bounds = {
                        k: bounds[k] for k, (lo, hi) in zip(keys, shifted, strict=True)
                        if lo <= limit
                    }
                    used = True
            width /= 16
    except TimeoutError:
        timed_out = True

    best = min(bounds, key=lambda key: bounds[key][1])
    lower, upper = bounds[best]
    tied = list(groups[best][1:])
    unresolved = []
    minimum_lower = upper if complete else floor
    for key, (lo, hi) in bounds.items():
        if key == best or lo > upper:
            continue
        if lower == upper == lo == hi:
            tied.extend(groups[key])
        else:
            minimum_lower = min(minimum_lower, lo)
            unresolved.extend(groups[key])

    gap = upper - minimum_lower
    return FixedJResult(
        torus, p, j, epsilon, groups[best][0], (lower, upper), gap,
        tuple(tied), tuple(unresolved), complete, timed_out, bessel_used=used,
    )
