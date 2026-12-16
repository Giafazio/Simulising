"""Check closed-window certificates against exact affine energies."""

from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from simulising.ground_states.stability import stability_ranges
from simulising.ground_states.windows import Status, classify_window
from simulising.ising.energy import AffineEnergy


def _line(q, low, high=None):
    return AffineEnergy(
        F(q),
        F(low),
        F(low if high is None else high),
    )


def _classify(lines, interval):
    domain = (F(0), F(2))
    ranges = stability_ranges(lines, *domain)

    return classify_window(
        domain,
        interval,
        lines,
        ranges,
    )


def _changes_slope(lines, intercepts, interval):
    slopes = set()

    for j in interval:
        values = [
            e.slope * j + a
            for e, a in zip(lines, intercepts, strict=True)
        ]

        minimum = min(values)

        slopes.update(
            e.slope
            for e, v in zip(lines, values, strict=True)
            if v == minimum
        )

    return len(slopes) > 1


class TestWindows(TestCase):
    def test_uncertain_crossing(self):
        lines = [
            _line(0, 0),
            _line(2, -3, -2),
        ]

        stable = _classify(lines, (F(0), F(1)))

        self.assertIs(stable.status, Status.STABLE)
        self.assertEqual(stable.guaranteed, (1,))

        partial = _classify(lines, (F(1), F(5, 4)))

        self.assertIs(partial.status, Status.UNRESOLVED)
        self.assertIsNone(partial.transition_pair)

        full = _classify(lines, (F(1), F(3, 2)))

        self.assertIs(full.status, Status.TRANSITION)
        self.assertEqual(full.transition_pair, (1, 0))

    def test_forced_transition_with_unknown_successor(self):
        lines = [
            _line(3, -2),
            _line(1, -2, -1),
            _line(F(3, 2), -2, -1),
        ]

        window = _classify(lines, (F(0), F(1)))

        self.assertIs(window.status, Status.TRANSITION)

        self.assertCountEqual(
            window.possible,
            (0, 1, 2),
        )

        self.assertEqual(window.guaranteed, ())
        self.assertIsNone(window.transition_pair)

    def test_triple_point(self):
        lines = [
            _line(2, -2),
            _line(1, -1),
            _line(0, 0),
        ]

        window = _classify(lines, (F(1), F(1)))

        self.assertIs(window.status, Status.TRANSITION)

        self.assertCountEqual(
            window.guaranteed,
            (0, 1, 2),
        )

        self.assertIsNone(window.transition_pair)

    def test_parallel_ties(self):
        lines = [
            _line(1, -2),
            _line(1, -2),
        ]

        window = _classify(lines, (F(0), F(2)))

        self.assertIs(window.status, Status.STABLE)
        self.assertEqual(window.guaranteed, (0, 1))
        self.assertIsNone(window.transition_pair)

    def test_extreme_intercepts(self):
        pool = [
            _line(q, a, b)
            for q in (1, 2, 3)
            for a, b in [
                (-2, -2),
                (-2, -1),
                (-1, -1),
                (0, 0),
            ]
        ]

        interval = (F(0), F(1))

        for lines in product(pool, repeat=3):
            choices = [
                {e.intercept_lower, e.intercept_upper}
                for e in lines
            ]

            forced = all(
                _changes_slope(lines, values, interval)
                for values in product(*choices)
            )

            window = _classify(lines, interval)

            self.assertEqual(
                window.status is Status.TRANSITION,
                forced,
                lines,
            )
