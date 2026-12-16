"""Independent reference energies for periodic block patterns."""

from fractions import Fraction
from unittest import TestCase

from flint import arb, ctx

from simulising.ising.energy import build_ewald_evaluator
from simulising.ising.model import BlockPattern, RectangularTorus


WIDTH = Fraction("1e-18")


def _ball(q):
    return arb(q.numerator) / q.denominator


def _direct_p16(b, radius):
    lx, ly = b.torus.lx, b.torus.ly
    area = lx * ly
    counts = {}

    for x in range(lx):
        for y in range(ly):
            counts[x, y] = sum(
                b.spin(i, j) != b.spin(i + x, j + y)
                for i in range(lx)
                for j in range(ly)
            )

    shells = {}

    for x in range(-radius, radius + 1):
        for y in range(-radius, radius + 1):
            n = x * x + y * y

            if n:
                shells[n] = (
                    shells.get(n, 0)
                    + counts[x % lx, y % ly]
                )

    partial = -sum(
        arb(c) / n**8
        for n, c in shells.items()
    ) / area

    tail = arb(8) / (14 * radius**14)

    slope = Fraction(
        2 * (counts[1, 0] + counts[0, 1]),
        area,
    )

    return slope, partial - tail, partial


class TestEnergy(TestCase):
    def check_line(self, line, slope, low, high):
        self.assertEqual(line.slope, slope)

        self.assertLessEqual(
            line.intercept_upper - line.intercept_lower,
            WIDTH,
        )

        self.assertTrue(
            _ball(line.intercept_lower) <= low
        )

        self.assertTrue(
            high <= _ball(line.intercept_upper)
        )

    def test_zeta_values(self):
        for lx, ly in [(4, 30), (30, 4)]:
            torus = RectangularTorus(lx, ly)

            patterns = [
                BlockPattern(torus, lx, ly),
                BlockPattern(torus, 1, 1),
                BlockPattern(torus, 1, ly),
                BlockPattern(torus, lx, 1),
            ]

            for p in (Fraction(3), Fraction(7, 2), Fraction(4)):
                with self.subTest(torus=torus, p=p), ctx.workprec(192):
                    evaluator = build_ewald_evaluator(
                        torus, p, WIDTH
                    )

                    uniform, board, sx, sy = (
                        evaluator.coefficients(patterns)
                    )

                    s = _ball(p) / 2

                    beta = (
                        s.zeta(arb(1) / 4)
                        - s.zeta(arb(3) / 4)
                    ) / arb(4)**s

                    t = arb(2)**(-s)

                    checker = (
                        -4 * (1 - t) * s.zeta() * beta
                    )

                    stripe = checker * (arb(1) / 2 + t)

                    self.check_line(
                        uniform, 0, arb(0), arb(0)
                    )

                    self.check_line(
                        board, 4, checker, checker
                    )

                    for line in (sx, sy):
                        self.check_line(
                            line, 2, stripe, stripe
                        )

    def test_direct_sum(self):
        torus = RectangularTorus(7, 10)

        patterns = [
            BlockPattern(torus, 3, 4),
            BlockPattern(torus, 2, 3),
        ]

        evaluator = build_ewald_evaluator(
            torus, Fraction(16), WIDTH
        )

        with ctx.workprec(192):
            for b, line in zip(
                patterns,
                evaluator.coefficients(patterns),
                strict=True,
            ):
                with self.subTest(pattern=b):
                    self.check_line(
                        line, *_direct_p16(b, 100)
                    )
