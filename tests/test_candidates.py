"""Check candidate selection against explicit profiles and pairwise energies."""

from fractions import Fraction
from unittest import TestCase

from simulising.ground_states.candidates import (
    _sector_widths,
    block_candidates,
    candidate_groups,
)
from simulising.ising.energy import build_ewald_evaluator
from simulising.ising.model import BlockPattern, RectangularTorus


def _can_win(line, retained):
    """Can the lower bound beat or tie every retained upper bound at some J >= 0?"""

    left, right = Fraction(0), None

    for other in retained:
        slope = line.slope - other.slope
        gap = other.intercept_upper - line.intercept_lower

        if slope > 0:
            limit = gap / slope
            right = limit if right is None else min(right, limit)

        elif slope < 0:
            left = max(left, gap / slope)

        elif gap < 0:
            return False

        if right is not None and left > right:
            return False

    return True


class TestCandidates(TestCase):
    def test_wall_sectors(self):
        for length in range(3, 101):
            expected = []

            for h in range(1, length):
                spins = (([1] * h + [-1] * h) * length)[:length]

                walls = sum(
                    spins[i] != spins[i - 1]
                    for i in range(length)
                )

                if abs(walls * h - length) < walls:
                    expected.append(h)

            self.assertEqual(
                list(_sector_widths(length)),
                expected,
                length,
            )

    def test_discarded_patterns(self):
        cases = [
            (4, 8, 4),
            (7, 7, 3),
            (20, 22, 3),
            (20, 22, "3.5"),
        ]

        for lx, ly, p in cases:
            torus = RectangularTorus(lx, ly)

            patterns = [
                BlockPattern(torus, x, y)
                for x in range(1, lx + 1)
                for y in range(1, ly + 1)
            ]

            evaluator = build_ewald_evaluator(
                torus,
                Fraction(p),
                Fraction("1e-35"),
            )

            lines = dict(
                zip(
                    patterns,
                    evaluator.coefficients(patterns),
                    strict=True,
                )
            )

            kept = set(block_candidates(torus))
            retained = [lines[b] for b in kept]

            for b in patterns:
                if b not in kept:
                    self.assertFalse(
                        _can_win(lines[b], retained),
                        (p, b),
                    )

    def test_equal_energy_orientations(self):
        for ly, count in [(4, 1), (8, 2)]:
            torus = RectangularTorus(4, ly)

            groups = candidate_groups(torus, lambda: None)

            a = BlockPattern(torus, 2, ly)
            b = BlockPattern(torus, 4, 2)

            matches = [
                group
                for group in groups
                if a in group or b in group
            ]

            self.assertEqual(len(matches), 1)
            self.assertEqual(len(matches[0]), count)

            if count == 2:
                self.assertEqual(set(matches[0]), {a, b})
