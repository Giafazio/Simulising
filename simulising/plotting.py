"""Figures for the finite block-pattern search."""

from fractions import Fraction
from math import ceil, floor

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle


INK = "#152f44"
PAPER = "#fcfbf8"

COLORS = (
    "#286675", "#af4a37", "#d89439", "#655489",
    "#338881", "#476dab", "#a35b76", "#607832",
)

SPINS = ListedColormap(["#f9e5bb", INK])


def _text(ax, x, y, label, size=14, font="Segoe UI", **kwargs):
    ax.text(
        x, y, label,
        ha=kwargs.pop("ha", "center"),
        va="center",
        fontsize=size,
        family=[font, "DejaVu Sans"],
        color=INK,
        **kwargs,
    )


def _page(result, width, height):
    fig = plt.figure(
        figsize=(width / 100, height / 100),
        dpi=100,
        facecolor=PAPER,
    )

    ax = fig.add_axes(
        [0, 0, 1, 1],
        xlim=(0, width),
        ylim=(height, 0),
    )
    ax.set_axis_off()

    t = result.torus

    title = (
        f"Periodic square lattice    ·    "
        f"{t.lx} × {t.ly} sites    ·    p = {result.p}"
    )

    _text(ax, width / 2, 31, title, 22, "Cambria")

    _text(
        ax, width - 40, 28,
        "Simulising 0.1",
        17, "Georgia",
        ha="right",
        weight="bold",
    )

    _text(
        ax, width / 2, 75,
        "Ising model with ferromagnetic nearest-neighbor coupling J "
        "and long-range antiferromagnetic interactions decaying as 1/rᵖ",
        15,
    )

    return fig, ax


def _box(ax, x, y, width, height, color):
    ax.add_patch(
        Rectangle(
            (x, y), width, height,
            color=color,
            linewidth=0,
        )
    )


def _patterns(ax, group, center, top, space, height):
    t = group[0].torus

    step = min(
        height / t.ly,
        ((space + 10) / len(group) - 10) / t.lx,
    )

    width = t.lx * step
    h = t.ly * step

    x = center - (len(group) * (width + 10) - 10) / 2
    y = top + (height - h) / 2

    for b in group:
        xs = [*range(0, t.lx, b.hx), t.lx]
        ys = [*range(0, t.ly, b.hy), t.ly]

        spins = [
            [b.spin(i, j) for i in xs[:-1]]
            for j in ys[:-1]
        ]

        ax.pcolormesh(
            [x + i * step for i in xs],
            [y + j * step for j in ys],
            spins,
            cmap=SPINS,
            vmin=-1,
            vmax=1,
            shading="flat",
        )

        ax.add_patch(
            Rectangle(
                (x, y), width, h,
                fill=False,
                ec=INK,
                lw=0.7,
            )
        )

        x += width + 10

    names = "  &  ".join(
        f"({b.hx}, {b.hy})" for b in group
    )

    _text(
        ax, center, top + height + 28,
        names,
        weight="bold",
    )


def _bounds(span, *, inside):
    a, b = span

    if a == b:
        return str(a), str(b)

    for digits in range(8, 25):
        unit = 10 ** digits

        lo = (ceil if inside else floor)(a * unit)
        hi = (floor if inside else ceil)(b * unit)

        if lo < hi:
            return tuple(
                f"{Fraction(n, unit):.{digits}f}"
                for n in (lo, hi)
            )

    return str(a), str(b)


def plot_minimum(result):
    """Show the best candidate and all proven ties at fixed J."""

    group = (result.candidate,) + result.tied

    width = max(1440, 260 * len(group) + 80)

    fig, ax = _page(result, width, 540)

    label = (
        "Minimum among block patterns"
        if result.exact
        else "Best candidate so far"
    )

    _text(
        ax, width / 2, 128,
        f"J = {result.j}    ·    {label}",
        17, "Cambria",
    )

    _patterns(
        ax, group, width / 2,
        164, 250 * len(group), 214,
    )

    lo, hi = _bounds(result.energy, inside=False)

    note = f"Energy per site ∈ [{lo}, {hi}]"

    gap = _bounds(
        (0, result.gap_bound),
        inside=False,
    )[1]

    _text(ax, width / 2, 454, note)

    target = "met" if result.epsilon_reached else "not met"

    info = (
        f"ε = {result.epsilon:.4g} ({target})"
        f"    ·    Excess energy per site ≤ {gap}"
    )

    if result.timed_out:
        info += "    ·    Time limit reached"

    _text(ax, width / 2, 494, info)

    return fig


def plot_diagram(result):
    """Plot guaranteed stability intervals in order of increasing J."""

    diagram = result.diagram
    phases = []

    if diagram is not None:
        for i, limits in enumerate(diagram.ranges):
            if limits.guaranteed is not None:
                phases.append(
                    (limits.guaranteed, result.groups[i])
                )

    phases.sort(key=lambda item: item[0])

    sizes = []

    for span, group in phases:
        digits = max(map(len, _bounds(span, inside=True)))

        sizes.append(
            max(226, 110 * len(group), 12 * (digits + 4))
        )

    width = max(1440, sum(sizes) + 80)

    fig, ax = _page(result, width, 478)

    mid = width / 2
    a, b = result.domain

    if not phases:
        _text(ax, mid, 232, f"J ∈ [{a}, {b}]", 19)

        message = (
            "No completed diagram"
            if diagram is None
            else "No certified phase"
        )

        _text(ax, mid, 277, message)

        return fig

    def position(j):
        return 40 + (width - 80) * float((j - a) / (b - a))

    if a < b:
        _text(
            ax, width - 42, 102,
            "J", 12,
            weight="bold",
            ha="right",
        )

        ticks = [
            a + (b - a) * i / 8
            for i in range(9)
        ]

        labels = [f"{j:.6g}" for j in ticks]

        if len(set(labels)) < 9:
            labels = [f"{i}/8" for i in range(9)]

            _text(
                ax, mid, 174,
                f"Fraction of the interval [{a}, {b}]",
                11,
            )

        for i, j in enumerate(ticks):
            x = position(j)

            _box(ax, x, 139, 1, 5, INK)
            _text(ax, x, 156, labels[i], 12)

    else:
        _text(ax, mid, 139, f"J = {a}", 17)

    x = 40

    for i, ((span, group), size) in enumerate(zip(phases, sizes)):
        color = COLORS[i % len(COLORS)]

        left, right = span

        if left < right:
            _box(
                ax,
                position(left),
                118,
                position(right) - position(left),
                19,
                color,
            )

        cell = size * (width - 80) / sum(sizes)
        center = x + cell / 2

        _box(ax, x + 6, 188, cell - 12, 5, color)

        _patterns(
            ax, group, center,
            212, cell - 24, 146,
        )

        lo, hi = _bounds(span, inside=True)

        _text(
            ax, center, 428,
            f"[{lo},\n {hi}]",
            14, "Consolas",
        )

        x += cell

    notes = []

    if not result.delta_j_reached:
        notes.append(
            f"Target δJ = {result.delta_j:.4g} not met"
        )

    for window in diagram.windows:
        if window.guaranteed:
            continue

        unresolved = window.status.value == "unresolved"

        left, right = window.interval

        if left < right:
            color = "#7d8792" if unresolved else "#d7dce0"

            _box(
                ax,
                position(left),
                118,
                position(right) - position(left),
                19,
                color,
            )

        if unresolved:
            if a < b:
                _text(
                    ax,
                    position((left + right) / 2),
                    127,
                    "?",
                    12,
                    weight="bold",
                )

            if "? = unresolved" not in notes:
                notes.append("? = unresolved")

    if result.timed_out:
        notes.append("Time limit reached")

    if notes:
        _text(ax, mid, 103, "    ·    ".join(notes), 11)

    return fig
