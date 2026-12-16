"""Rectangular tori and finite Ising block patterns."""

from dataclasses import dataclass
from fractions import Fraction

from .analytic_correlations import finite_correlation_sum


def _axis_symmetry_key(side: int, width: int) -> tuple[int, int, int]:
    """Describe a cyclic profile up to translation, reflection and sign."""
    full_blocks, last_length = divmod(side - 1, width)
    last_length += 1

    if full_blocks == 0:
        return (0, 0, 0)

    if full_blocks % 2:
        run_count = full_blocks + 1
    else:
        run_count = full_blocks
        last_length += width

    if run_count == 2:
        return (2, min(width, last_length), max(width, last_length))

    return (run_count, width, last_length)


@dataclass(frozen=True)
class RectangularTorus:
    """An ordered pair of side lengths, each at least three."""

    lx: int
    ly: int

    def __post_init__(self) -> None:
        for side in (self.lx, self.ly):
            if type(side) is not int or side < 3:
                raise ValueError("torus sides must be integers >= 3")

    @property
    def site_count(self) -> int:
        return self.lx * self.ly


@dataclass(frozen=True)
class BlockPattern:
    """The product of two finite alternating block profiles."""

    torus: RectangularTorus
    hx: int
    hy: int

    def __post_init__(self) -> None:
        for width, side in ((self.hx, self.torus.lx), (self.hy, self.torus.ly)):
            if type(width) is not int or not 1 <= width <= side:
                raise ValueError("block widths must be integers in [1, side]")

    def spin(self, x: int, y: int) -> int:
        x_block = (x % self.torus.lx) // self.hx
        y_block = (y % self.torus.ly) // self.hy
        return (-1) ** ((x_block + y_block) % 2)

    def correlation(self, dx: int, dy: int) -> Fraction:
        x_sum = finite_correlation_sum(self.torus.lx, self.hx, dx)
        y_sum = finite_correlation_sum(self.torus.ly, self.hy, dy)
        return Fraction(x_sum * y_sum, self.torus.site_count)

    def symmetry_key(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        x_key = _axis_symmetry_key(self.torus.lx, self.hx)
        y_key = _axis_symmetry_key(self.torus.ly, self.hy)
        if self.torus.lx == self.torus.ly and y_key < x_key:
            return (y_key, x_key)
        return (x_key, y_key)
