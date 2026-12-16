"""Certified per-site energies on a rectangular torus using Ewald sums."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction

from flint import arb, ctx, fmpq

from .analytic_correlations import finite_correlation
from .model import BlockPattern, RectangularTorus


class _WeightTooWide(ArithmeticError):
    pass


def _no_check() -> None:
    pass


def _ball(value: Fraction) -> arb:
    return arb(value.numerator) / value.denominator


def _fraction(value: arb) -> Fraction:
    mantissa, exponent = map(int, value.man_exp())
    return Fraction(mantissa) * Fraction(2) ** exponent


def _dot(left, right) -> arb:
    return sum((a * b for a, b in zip(left, right, strict=True)), arb(0))


def _gaussian_tail(rate: arb, first: arb) -> arb:
    return 2 * (-rate * first**2).exp() / (1 - (-rate * (2 * first + 1)).exp())


def _axis_cutoff(rate, other_rate, shift, prefactor, budget, check, power=0):
    """Bound the terms outside one axis cutoff, summing over the other axis."""
    other_sum = 1 + (arb.pi() / other_rate).sqrt()
    cutoff = 0
    while True:
        check()
        first = cutoff + shift
        if rate * first**2 > power:
            tail = prefactor * other_sum * _gaussian_tail(rate, first)
            if power > 0:
                tail /= rate * first**2 - power
            if tail < budget:
                return cutoff, tail
        cutoff += 1


def _split_plan(torus, s, normalizer, budget, check):
    lx, ly = torus.lx, torus.ly
    ax, ay = arb(lx) / ly, arb(ly) / lx
    pi = arb.pi()
    nx, ny = lx // 2 + 1, ly // 2 + 1
    half = arb(1) / 2
    best = None
    for split in (1, 4, 16):
        eta = arb(split)
        real_prefactor = normalizer * eta**s
        reciprocal_prefactor = normalizer * pi * eta**(s - 1) / (s - 1)
        mx, rx = _axis_cutoff(
            eta * ax, eta * ay, half, real_prefactor, budget, check, s - 1
        )
        my, ry = _axis_cutoff(
            eta * ay, eta * ax, half, real_prefactor, budget, check, s - 1
        )
        kx, fx = _axis_cutoff(
            pi**2 * ay / eta, pi**2 * ax / eta, 1, reciprocal_prefactor, budget, check
        )
        ky, fy = _axis_cutoff(
            pi**2 * ax / eta, pi**2 * ay / eta, 1, reciprocal_prefactor, budget, check
        )
        real_work = nx * ny * (2 * mx + 1) * (2 * my + 1)
        reciprocal_work = (ny + 1) * (kx + 1) * (ky + 1) + nx * ny * (kx + 1)
        plan = (real_work + reciprocal_work, split, mx, my, kx, ky, rx, ry, fx, fy)
        if best is None or plan[:2] < best[:2]:
            best = plan
    return best


def _cosines(side: int, cutoff: int, check) -> tuple:
    rows = []
    for r in range(side // 2 + 1):
        check()
        rows.append(tuple(
            arb.cos_pi_fmpq(fmpq(2 * r * k, side))
            for k in range(cutoff + 1)
        ))
    return tuple(rows)


def _kernel_columns(torus, p, weight_width, check):
    lx, ly = torus.lx, torus.ly
    area = lx * ly
    s = _ball(p) / 2
    pi = arb.pi()
    root_pi = pi.sqrt()
    normalizer = arb(area)**(-s) / s.gamma()
    _, split, mx, my, kx, ky, rx, ry, fx, fy = _split_plan(
        torus, s, normalizer, weight_width / 16, check
    )
    eta = arb(split)
    half_error = arb(0, (fx + fy).upper())
    real_tail = (rx + ry).upper()
    error = real_tail / 2 + arb(0, (real_tail / 2).upper()) + half_error

    reciprocal = []
    for i in range(kx + 1):
        row = []
        for j in range(ky + 1):
            check()
            if i == 0 and j == 0:
                row.append(pi * eta**(s - 1) / (s - 1))
                continue
            beta = pi**2 * (arb(i * i) * ly / lx + arb(j * j) * lx / ly)
            z = beta / eta
            if p == 3:
                root = z.sqrt()
                gamma = 2 * ((-z).exp() / root - root_pi * root.erfc())
            else:
                gamma = z.gamma_upper(1 - s)
            multiplicity = (2 if i else 1) * (2 if j else 1)
            row.append(multiplicity * pi * beta**(s - 1) * gamma)
        reciprocal.append(tuple(row))

    x_cosines = _cosines(lx, kx, check)
    y_projection = [
        tuple(_dot(row, cosines) for row in reciprocal)
        for cosines in _cosines(ly, ky, check)
    ]
    x_squares = [tuple((x + i * lx)**2 for i in range(-mx, mx + 1))
                 for x in range(lx // 2 + 1)]
    y_squares = [tuple((y + j * ly)**2 for j in range(-my, my + 1))
                 for y in range(ly // 2 + 1)]

    real_cache: dict[int, arb] = {}
    columns = []
    for y, ys in enumerate(y_squares):
        column = []
        for x, xs in enumerate(x_squares):
            check()
            if x == 0 and y == 0:
                column.append(arb(0))
                continue
            real = arb(0)
            for xx in xs:
                for yy in ys:
                    check()
                    squared = xx + yy
                    term = real_cache.get(squared)
                    if term is None:
                        q = arb(squared) / area
                        z = eta * q
                        if p == 3:
                            root = z.sqrt()
                            gamma = root_pi * root.erfc() / 2 + root * (-z).exp()
                        else:
                            gamma = z.gamma_upper(s)
                        term = gamma / q**s
                        real_cache[squared] = term
                    real += term
            weight = normalizer * (real + _dot(x_cosines[x], y_projection[y])) + error
            if not weight.is_finite() or not weight.upper() - weight.lower() <= weight_width:
                raise _WeightTooWide("Ewald weight enclosure is too wide")
            column.append(weight)
        columns.append(tuple(column))
    return tuple(columns)


def _weighted_correlations(side: int, width: int) -> tuple:
    return tuple(
        (1 if (2 * r) % side == 0 else 2) * _ball(finite_correlation(side, width, r))
        for r in range(side // 2 + 1)
    )


@dataclass(frozen=True)
class AffineEnergy:
    slope: Fraction
    intercept_lower: Fraction
    intercept_upper: Fraction

    def at(self, j: Fraction) -> tuple[Fraction, Fraction]:
        shift = self.slope * j
        return (self.intercept_lower + shift, self.intercept_upper + shift)


@dataclass(frozen=True)
class EwaldEvaluator:
    torus: RectangularTorus
    p: Fraction
    energy_width: Fraction
    _precision: int
    _columns: tuple[tuple[arb, ...], ...]

    def coefficients(
        self,
        patterns: Iterable[BlockPattern],
        *,
        check: Callable[[], None] = _no_check,
    ) -> Iterator[AffineEnergy]:
        """Yield coefficients in input order, reusing work across the batch."""
        lx, ly = self.torus.lx, self.torus.ly
        x_projection: dict[int, tuple] = {}
        y_correlations: dict[int, tuple] = {}

        def project(width):
            correlation = _weighted_correlations(lx, width)
            values = []
            for column in self._columns:
                check()
                values.append(_dot(correlation, column))
            return tuple(values)

        with ctx.workprec(self._precision):
            x_projection[lx] = project(lx)
            y_correlations[ly] = _weighted_correlations(ly, ly)
            uniform = _dot(x_projection[lx], y_correlations[ly])

        for pattern in patterns:
            check()
            if pattern.torus != self.torus:
                raise ValueError("pattern belongs to a different torus")
            slope = 2 - pattern.correlation(1, 0) - pattern.correlation(0, 1)
            if slope == 0:
                yield AffineEnergy(slope, Fraction(0), Fraction(0))
                continue

            with ctx.workprec(self._precision):
                if pattern.hx not in x_projection:
                    x_projection[pattern.hx] = project(pattern.hx)
                if pattern.hy not in y_correlations:
                    y_correlations[pattern.hy] = _weighted_correlations(ly, pattern.hy)
                value = (_dot(x_projection[pattern.hx], y_correlations[pattern.hy])
                         - uniform) / 2
                if not value.is_finite():
                    raise ArithmeticError("non-finite energy enclosure")
                lower, upper = _fraction(value.lower()), _fraction(value.upper())
            if upper - lower > self.energy_width:
                raise ArithmeticError("energy exceeds the requested enclosure width")
            yield AffineEnergy(slope, lower, upper)


def build_ewald_evaluator(
    torus: RectangularTorus,
    p: Fraction,
    energy_width: Fraction,
    *,
    check: Callable[[], None] = _no_check,
) -> EwaldEvaluator:
    """Prepare a shared kernel for p >= 3 and a target absolute energy width."""
    if not isinstance(p, Fraction) or p < 3:
        raise ValueError("p must be a Fraction greater than or equal to 3")
    if not isinstance(energy_width, Fraction) or energy_width <= 0:
        raise ValueError("energy_width must be a positive Fraction")

    weight_width = energy_width / (2 * torus.site_count)
    bits = max(80, 48 + weight_width.denominator.bit_length()
               - weight_width.numerator.bit_length())
    for precision in (bits, 2 * bits, 4 * bits):
        with ctx.workprec(precision):
            try:
                columns = _kernel_columns(torus, p, _ball(weight_width), check)
            except _WeightTooWide:
                if precision == 4 * bits:
                    raise
                continue
        return EwaldEvaluator(torus, p, energy_width, precision, columns)
