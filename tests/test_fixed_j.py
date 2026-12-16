"""Check fixed-J certificates against exhaustive enumeration."""

from fractions import Fraction as F
from unittest import TestCase
from unittest.mock import patch

from simulising.ground_states import fixed_j
from simulising.ising.energy import build_ewald_evaluator
from simulising.ising.model import BlockPattern, RectangularTorus


def _all_energies(torus, p, j):
    patterns = [
        BlockPattern(torus, x, y)
        for x in range(1, torus.lx + 1)
        for y in range(1, torus.ly + 1)
    ]

    evaluator = build_ewald_evaluator(
        torus, p, F("1e-18")
    )

    return {
        b: line.at(j)
        for b, line in zip(
            patterns,
            evaluator.coefficients(patterns),
            strict=True,
        )
    }


class TestFixedJ(TestCase):
    def test_exact_minima(self):
        cases = [
            (5, 7, F(3), F(1, 2), {(1, 1)}),
            (4, 8, F(4), F(3, 2), {(2, 8), (4, 2)}),
        ]

        for lx, ly, p, j, expected in cases:
            with self.subTest(lx=lx, ly=ly, p=p, j=j):
                torus = RectangularTorus(lx, ly)
                energies = _all_energies(torus, p, j)

                upper = max(
                    energies[BlockPattern(torus, x, y)][1]
                    for x, y in expected
                )

                for b, (lo, hi) in energies.items():
                    if (b.hx, b.hy) not in expected:
                        self.assertGreater(lo, upper)

                result = fixed_j.minimize_fixed_j(
                    torus, p, j, F(0),
                    time_limit_ms=10000,
                )

                self.assertTrue(result.exact)
                self.assertEqual(result.gap_bound, 0)

                found = (result.candidate,) + result.tied

                self.assertCountEqual(
                    [(b.hx, b.hy) for b in found],
                    expected,
                )

    def test_zero_time(self):
        torus = RectangularTorus(4, 8)

        result = fixed_j.minimize_fixed_j(
            torus, F(3), F(0), F(0),
            time_limit_ms=0,
        )

        self.assertTrue(result.timed_out)
        self.assertFalse(result.enumeration_complete)
        self.assertFalse(result.exact)
        self.assertFalse(result.epsilon_reached)

        self.assertEqual(
            result.candidate,
            BlockPattern(torus, 4, 8),
        )

        self.assertEqual(result.energy, (0, 0))
        self.assertEqual(result.gap_bound, 16)

    def test_interrupted_refinement(self):
        torus = RectangularTorus(4, 8)
        p, j = F(3), F("0.440312")

        energies = _all_energies(torus, p, j)

        first = build_ewald_evaluator(
            torus, p, F(1, 1024)
        )

        for epsilon, reached in [
            (F(0), False),
            (F("1e-4"), True),
        ]:
            with self.subTest(epsilon=epsilon):
                with patch.object(
                    fixed_j,
                    "build_ewald_evaluator",
                    side_effect=[first, TimeoutError],
                ):
                    result = fixed_j.minimize_fixed_j(
                        torus, p, j, epsilon,
                        time_limit_ms=10000,
                    )

                self.assertTrue(result.timed_out)
                self.assertTrue(result.enumeration_complete)
                self.assertFalse(result.exact)

                self.assertEqual(
                    result.epsilon_reached,
                    reached,
                )

                self.assertTrue(result.unresolved)

                possible = (
                    (result.candidate,)
                    + result.tied
                    + result.unresolved
                )

                self.assertIn(
                    BlockPattern(torus, 1, 8),
                    possible,
                )

                self.assertIn(
                    BlockPattern(torus, 4, 1),
                    possible,
                )

                lo, hi = energies[result.candidate]

                self.assertLessEqual(result.energy[0], lo)
                self.assertGreaterEqual(result.energy[1], hi)

                self.assertLessEqual(
                    hi - min(a for a, b in energies.values()),
                    result.gap_bound,
                )

                self.assertLessEqual(
                    result.gap_bound,
                    F("1e-4"),
                )
