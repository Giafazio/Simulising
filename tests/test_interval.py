"""Check interval certificates, endpoint ties and interrupted refinement."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, pairwise
from unittest import TestCase
from unittest.mock import patch

from simulising.ground_states import interval
from simulising.ground_states.diagram import build_diagram
from simulising.ising.energy import AffineEnergy, build_ewald_evaluator
from simulising.ising.model import BlockPattern, RectangularTorus


def _search(torus, ms=10000):
    return interval.minimize_interval(
        torus,
        F(3),
        F(0),
        F(4),
        F("1e-6"),
        F("1e-5"),
        time_limit_ms=ms,
    )


def _synthetic(lines, domain):
    torus = RectangularTorus(4, 4)
    diagram = build_diagram(lines, *domain)

    return replace(
        _search(torus, 0),
        domain=domain,
        energies=lines,
        diagram=diagram,
        transitions=interval._transition_intervals(
            diagram, lines
        ),
        timed_out=False,
    )


class TestInterval(TestCase):
    def test_possible_endpoint_tie(self):
        lines = (
            AffineEnergy(F(0), F(0), F(0)),
            AffineEnergy(F(1), F(-2), F(-1)),
        )

        for domain in [
            (F(0), F(1)),
            (F(2), F(3)),
            (F(2), F(2)),
        ]:
            with self.subTest(domain=domain):
                result = _synthetic(lines, domain)

                self.assertEqual(result.transitions, ())
                self.assertFalse(result.delta_j_reached)

    def test_exact_triple_point(self):
        lines = tuple(
            AffineEnergy(F(q), F(-q), F(-q))
            for q in range(3)
        )

        for domain in [
            (F(0), F(2)),
            (F(1), F(2)),
            (F(1), F(1)),
        ]:
            result = _synthetic(lines, domain)

            self.assertEqual(
                result.transitions,
                ((F(1), F(1)),),
            )

            self.assertTrue(result.delta_j_reached)

    def test_zero_time(self):
        torus = RectangularTorus(4, 8)
        result = _search(torus, 0)

        self.assertTrue(result.timed_out)
        self.assertIsNone(result.diagram)
        self.assertFalse(result.delta_j_reached)
        self.assertFalse(result.epsilon_reached)
        self.assertEqual(result.gap_bound, 16)

        self.assertEqual(
            result.candidate_at(F(2)),
            (BlockPattern(torus, 4, 8),),
        )

    def test_interrupted_refinement(self):
        torus = RectangularTorus(4, 8)

        first = build_ewald_evaluator(
            torus, F(3), F(1, 1024)
        )

        with patch.object(
            interval,
            "build_ewald_evaluator",
            side_effect=[first, TimeoutError],
        ):
            result = _search(torus)

        self.assertTrue(result.timed_out)
        self.assertIsNotNone(result.diagram)

        self.assertEqual(
            result.diagram,
            build_diagram(result.energies, *result.domain),
        )

        self.assertTrue(result.delta_j_reached)
        self.assertFalse(result.epsilon_reached)

        self.assertTrue(
            replace(
                result,
                epsilon=F("1e-3"),
            ).epsilon_reached
        )

        self.assertFalse(
            replace(
                result,
                delta_j=F("1e-8"),
            ).delta_j_reached
        )

        self.check_gap(result)

    def test_complete_search(self):
        result = _search(RectangularTorus(4, 8))

        self.assertFalse(result.timed_out)
        self.assertTrue(result.epsilon_reached)
        self.assertTrue(result.delta_j_reached)
        self.assertEqual(len(result.transitions), 5)

        for a, b in result.transitions:
            self.assertLessEqual(
                b - a,
                result.delta_j,
            )

        self.check_gap(result)

    def check_gap(self, result):
        torus = result.torus

        patterns = [
            BlockPattern(torus, x, y)
            for x in range(1, torus.lx + 1)
            for y in range(1, torus.ly + 1)
        ]

        evaluator = build_ewald_evaluator(
            torus, result.p, F("1e-18")
        )

        ref = dict(
            zip(
                patterns,
                evaluator.coefficients(patterns),
                strict=True,
            )
        )

        cuts = set(result.domain)

        for span in result.diagram.ranges:
            if span.guaranteed is not None:
                cuts.update(span.guaranteed)

        for a, b in combinations(result.energies, 2):
            if a.slope != b.slope:
                j = (
                    (b.intercept_upper - a.intercept_upper)
                    / (a.slope - b.slope)
                )

                if result.domain[0] < j < result.domain[1]:
                    cuts.add(j)

        def check(group, j):
            lower = min(
                line.at(j)[0]
                for line in ref.values()
            )

            for pattern in group:
                self.assertLessEqual(
                    ref[pattern].at(j)[1] - lower,
                    result.gap_bound,
                )

        for j in cuts:
            check(result.candidate_at(j), j)

        for a, b in pairwise(sorted(cuts)):
            group = result.candidate_at((a + b) / 2)

            check(group, a)
            check(group, b)
