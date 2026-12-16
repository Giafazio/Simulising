"""Check closed-window coverage and the original indices of each phase."""

from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from simulising.ground_states.diagram import build_diagram
from simulising.ground_states.windows import Status, classify_window
from simulising.ising.energy import AffineEnergy


def _line(q, low, high=None):
    return AffineEnergy(
        F(q),
        F(low),
        F(low if high is None else high),
    )


class TestDiagram(TestCase):
    def test_triple_point(self):
        lines = [
            _line(1, -1),
            _line(0, 0),
            _line(2, -2),
        ]

        diagram = build_diagram(lines, F(0), F(2))
        point = (F(1), F(1))

        self.assertEqual(
            diagram.ranges[0].guaranteed,
            point,
        )

        left, right = diagram.windows

        self.assertEqual(left.interval, (F(0), F(1)))
        self.assertEqual(right.interval, (F(1), F(2)))

        self.assertEqual(left.guaranteed, (2,))
        self.assertEqual(right.guaranteed, (1,))

        for window in diagram.windows:
            self.assertCountEqual(
                window.possible,
                (0, 1, 2),
            )

            self.assertIs(
                window.status,
                Status.TRANSITION,
            )

            self.assertIsNone(window.transition_pair)

        single = build_diagram(lines, *point)

        self.assertEqual(len(single.windows), 1)
        self.assertEqual(single.windows[0].interval, point)

        self.assertEqual(
            single.windows[0].guaranteed,
            (0, 1, 2),
        )

    def test_narrow_phase(self):
        w = F("1e-30")

        lines = [
            _line(1, -1 - w),
            _line(0, 0),
            _line(2, -2 - w),
        ]

        diagram = build_diagram(lines, F(0), F(2))

        left, middle, right = diagram.windows

        self.assertEqual(
            middle.interval,
            (F(1), 1 + w),
        )

        self.assertEqual(middle.guaranteed, (0,))
        self.assertEqual(left.transition_pair, (2, 0))
        self.assertEqual(right.transition_pair, (0, 1))

    def test_original_indices(self):
        lines = [
            _line(2, -1),
            _line(0, 0),
            _line(2, -3, -2),
        ]

        diagram = build_diagram(lines, F(0), F(2))

        self.assertIsNone(diagram.ranges[0].possible)

        left, middle, right = diagram.windows

        self.assertEqual(left.guaranteed, (2,))

        self.assertEqual(
            middle.interval,
            (F(1), F(3, 2)),
        )

        self.assertEqual(middle.transition_pair, (2, 1))
        self.assertEqual(right.guaranteed, (1,))

    def test_full_classification(self):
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

        domain = (F(0), F(2))

        for lines in product(pool, repeat=3):
            diagram = build_diagram(lines, *domain)

            cuts = set(domain)

            for limits in diagram.ranges:
                if limits.guaranteed is not None:
                    cuts.update(limits.guaranteed)

            self.assertEqual(
                len(diagram.windows),
                len(cuts) - 1,
                lines,
            )

            cursor = domain[0]

            for window in diagram.windows:
                left, right = window.interval

                self.assertEqual(left, cursor, lines)
                self.assertLess(left, right, lines)
                self.assertIn(right, cuts, lines)

                expected = classify_window(
                    domain,
                    window.interval,
                    lines,
                    diagram.ranges,
                )

                self.assertEqual(window, expected, lines)

                cursor = right

            self.assertEqual(cursor, domain[1], lines)
