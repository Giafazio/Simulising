"""Cross-check Bessel differences, reference energies and interruption."""

from fractions import Fraction as F
from unittest import TestCase
from unittest.mock import patch

from simulising.ground_states import interval
from simulising.ground_states.fixed_j import minimize_fixed_j
from simulising.ising.bessel import differences, profile
from simulising.ising.energy import build_ewald_evaluator
from simulising.ising.model import BlockPattern, RectangularTorus


class TestBessel(TestCase):
    def test_difference_against_ewald(self):
        for x, y, hx, hy in [(4, 10, 1, 3), (9, 6, 4, 1), (6, 8, 1, 1)]:
            t = RectangularTorus(x, y)
            board = BlockPattern(t, hx, hy)
            stripe = BlockPattern(t, 1, y) if hx == 1 else BlockPattern(t, x, 1)
            axis = profile(board)
            for p in (F(3), F(7, 2), F(4), F(5)):
                with self.subTest(board=board, p=p):
                    ev = build_ewald_evaluator(t, p, F("1e-18"))
                    a, b = ev.coefficients([board, stripe])
                    lo, hi = differences(p, [axis], 96, lambda: None)[axis]
                    self.assertLessEqual(hi - lo, F(1, 2**96))
                    self.assertLessEqual(a.intercept_lower - b.intercept_upper, lo)
                    self.assertLessEqual(hi, a.intercept_upper - b.intercept_lower)

    def test_odd_square(self):
        args = (RectangularTorus(7, 7), F(3), F(0), F(4), F("1e-6"), F("1e-5"))
        plain = interval.minimize_interval(*args, time_limit_ms=10000)
        refined = interval.minimize_interval(*args, time_limit_ms=10000, bessel=True)
        self.assertFalse(refined.bessel_used)
        self.assertEqual(plain, refined)

    def test_fixed_energy_origin(self):
        t = RectangularTorus(4, 8)
        r = minimize_fixed_j(t, F(3), F(0), F(0), time_limit_ms=10000, bessel=True)
        self.assertTrue(r.bessel_used)
        self.assertTrue(r.exact)
        self.assertEqual(r.candidate, BlockPattern(t, 1, 1))
        ev = build_ewald_evaluator(t, F(3), F("1e-20"))
        e = next(ev.coefficients([r.candidate]))
        self.assertLessEqual(r.energy[0], e.intercept_lower)
        self.assertGreaterEqual(r.energy[1], e.intercept_upper)

    def test_narrow_phase(self):
        t = RectangularTorus(60, 60)
        r = interval.minimize_interval(
            t, F(3), F(0), F(1), F("1e-6"), F("1e-5"),
            time_limit_ms=30000, bessel=True,
        )
        self.assertTrue(r.bessel_used)
        self.assertFalse(r.timed_out)
        i = next(i for i, g in enumerate(r.groups) if BlockPattern(t, 1, 30) in g)
        a, b = r.diagram.ranges[i].guaranteed
        self.assertTrue(0 < b - a < F("1e-15"))
        self.assertEqual(r.candidate_at((a + b) / 2), r.groups[i])

    def test_interruption(self):
        t = RectangularTorus(4, 8)
        with patch("simulising.ising.bessel.differences", side_effect=TimeoutError):
            r = interval.minimize_interval(
                t, F(3), F(0), F(4), F("1e-6"), F("1e-5"),
                time_limit_ms=10000, bessel=True,
            )
        self.assertTrue(r.timed_out)
        self.assertFalse(r.bessel_used)
        self.assertIsNotNone(r.diagram)
        self.assertEqual(r.comparison, ())
        self.assertLess(r.gap_bound, F(1, 1024))
