"""Compare stability ranges with exact pairwise inequalities."""

from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from simulising.ising.energy import AffineEnergy
from simulising.ground_states.stability import stability_ranges


def _line(q, low, high=None):
    return AffineEnergy(
        F(q),
        F(low),
        F(low if high is None else high),
    )


def _pairwise(lines, i, domain, guaranteed):
    left, right = domain
    target = lines[i]

    a = (
        target.intercept_upper
        if guaranteed
        else target.intercept_lower
    )

    for k, other in enumerate(lines):
        if k == i:
            continue

        b = (
            other.intercept_lower
            if guaranteed
            else other.intercept_upper
        )

        q = target.slope - other.slope

        if q > 0:
            right = min(right, (b - a) / q)

        elif q < 0:
            left = max(left, (b - a) / q)

        elif a > b:
            return None

    return (left, right) if left <= right else None


class TestStability(TestCase):
    def test_uncertain_crossing(self):
        lines = [
            _line(2, -3, -2),
            _line(0, 0),
        ]

        a, b = stability_ranges(lines, F(0), F(2))

        self.assertEqual(
            a.guaranteed, (F(0), F(1))
        )

        self.assertEqual(
            a.possible, (F(0), F(3, 2))
        )

        self.assertEqual(
            b.guaranteed, (F(3, 2), F(2))
        )

        self.assertEqual(
            b.possible, (F(1), F(2))
        )

    def test_narrow_and_singleton_phases(self):
        for width in (F(0), F("1e-30")):
            lines = [
                _line(1, -1 - width),
                _line(0, 0),
                _line(2, -2 - width),
            ]

            for domain in [
                (F(0), F(2)),
                (F(1), F(1)),
            ]:
                middle = stability_ranges(
                    lines, *domain
                )[0]

                expected = (
                    F(1),
                    min(domain[1], 1 + width),
                )

                self.assertEqual(
                    middle.possible, expected
                )

                self.assertEqual(
                    middle.guaranteed, expected
                )

    def check_ranges(self, lines, domain):
        ranges = stability_ranges(lines, *domain)

        self.assertEqual(len(ranges), len(lines))

        for i, result in enumerate(ranges):
            self.assertEqual(
                result.possible,
                _pairwise(lines, i, domain, False),
                (lines, i),
            )

            self.assertEqual(
                result.guaranteed,
                _pairwise(lines, i, domain, True),
                (lines, i),
            )

    def test_long_envelope(self):
        lines = [
            _line(
                F(k, 4),
                F(k * k - 32 * k, 32),
            )
            for k in range(1, 17)
        ]

        lines.append(_line(0, -2))

        self.check_ranges(lines, (F(0), F(5)))

    def test_pairwise_comparison(self):
        pool = [
            _line(q, a, b)
            for q in range(3)
            for a, b in [
                (-2, -2),
                (-2, -1),
                (-1, -1),
                (0, 0),
            ]
        ]

        domain = (F(1, 3), F(5, 2))

        for lines in product(pool, repeat=3):
            self.check_ranges(lines, domain)
