"""Regression tests for signed gaps and family selection."""

from fractions import Fraction as F
from unittest import TestCase

from simulising.ground_states.candidates import Family, block_candidates
from simulising.ground_states.family_gap import compare_families
from simulising.ground_states.gap import gap_curve, gap_minimum
from simulising.ising.energy import AffineEnergy
from simulising.ising.model import BlockPattern, RectangularTorus


class GapTests(TestCase):
    def test_interior_minimum(self):
        a = [
            AffineEnergy(F(1), F(-2), F(-2)),
        ]

        b = [
            AffineEnergy(F(2), F(-2), F(-2)),
            AffineEnergy(F(0), F(0), F(0)),
        ]

        for fn in (gap_minimum, gap_curve):
            result = fn(a, b, F(0), F(2))
            self.assertEqual(
                result.minimum_bounds,
                (F(-1), F(-1)),
            )

        self.assertEqual(
            gap_minimum(a, b, F(0), F(2)).witness_j,
            F(1),
        )

    def test_crossed_bounds(self):
        a = [AffineEnergy(F(0), F(-5), F(-3))]
        b = [AffineEnergy(F(0), F(-4), F(-1))]

        result = gap_minimum(a, b, F(0), F(0))

        self.assertEqual(
            result.minimum_bounds,
            (F(-4), F(1)),
        )

    def test_square(self):
        result = compare_families(
            RectangularTorus(8, 8),
            F(3),
            Family.STRIPES_X,
            Family.STRIPES_Y,
            F(0),
            F(4),
            F(0),
            time_limit_ms=10000,
        )

        self.assertEqual(
            result.minimum.minimum_bounds,
            (F(0), F(0)),
        )

    def test_restricted_search(self):
        t = RectangularTorus(30, 30)
        b = BlockPattern(t, 15, 15)

        self.assertNotIn(b, block_candidates(t))

        for name in (Family.CHECKERBOARDS, Family.LARGE):
            self.assertIn(
                b,
                block_candidates(t, family=name),
            )

    def test_bessel_reference(self):
        args = (
            RectangularTorus(6, 10),
            F(3),
            Family.LARGE,
            Family.THIN,
            F(4),
            F(4),
            F("1e-8"),
        )

        plain = compare_families(
            *args,
            time_limit_ms=10000,
        )

        refined = compare_families(
            *args,
            time_limit_ms=10000,
            bessel=True,
        )

        self.assertTrue(refined.bessel_used)

        a, b = plain.minimum.minimum_bounds
        c, d = refined.minimum.minimum_bounds

        self.assertLessEqual(max(a, c), min(b, d))
