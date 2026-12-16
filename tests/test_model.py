"""Direct checks of finite block patterns on small tori."""

from fractions import Fraction
from itertools import product
from unittest import TestCase

from simulising.ising.model import BlockPattern, RectangularTorus


def _patterns():
    for lx, ly in product(range(3, 8), repeat=2):
        torus = RectangularTorus(lx, ly)

        for hx, hy in product(range(1, lx + 1), range(1, ly + 1)):
            yield BlockPattern(torus, hx, hy)


def _grid(b):
    def profile(length, width):
        period = [1] * width + [-1] * width
        return (period * length)[:length]

    xs = profile(b.torus.lx, b.hx)
    ys = profile(b.torus.ly, b.hy)

    return tuple(tuple(x * y for x in xs) for y in ys)


def _images(grid):
    ly, lx = len(grid), len(grid[0])

    for dx, dy in product(range(lx), range(ly)):
        for sx, sy in product((-1, 1), repeat=2):
            sign = grid[dy][dx]

            yield tuple(
                tuple(
                    sign * grid[(dy + sy * y) % ly][(dx + sx * x) % lx]
                    for x in range(lx)
                )
                for y in range(ly)
            )


class TestModel(TestCase):
    def test_spins_and_correlations(self):
        for b in _patterns():
            with self.subTest(pattern=b):
                grid = _grid(b)
                lx, ly = b.torus.lx, b.torus.ly

                for dx, dy in product(range(lx), range(ly)):
                    self.assertEqual(
                        b.spin(dx - lx, dy + ly),
                        grid[dy][dx],
                    )

                    total = sum(
                        grid[y][x] * grid[(y + dy) % ly][(x + dx) % lx]
                        for y in range(ly)
                        for x in range(lx)
                    )

                    expected = Fraction(total, lx * ly)

                    self.assertEqual(
                        b.correlation(dx - lx, dy + ly),
                        expected,
                    )

    def test_symmetry_classes(self):
        by_key = {}
        by_image = {}

        for b in _patterns():
            with self.subTest(pattern=b):
                grid = _grid(b)
                image = min(_images(grid))

                if b.torus.lx == b.torus.ly:
                    image = min(
                        image,
                        min(_images(tuple(zip(*grid)))),
                    )

                key = b.symmetry_key()

                self.assertEqual(
                    by_key.setdefault((b.torus, key), image),
                    image,
                )

                self.assertEqual(
                    by_image.setdefault((b.torus, image), key),
                    key,
                )
