"""Plot the signed energy gap between two block families."""

from matplotlib.transforms import Bbox

from .ground_states.candidates import Family
from .plotting import COLORS, INK, PAPER, _page


_NAMES = {
    Family.ALL: "all block patterns",
    Family.UNIFORM: "uniform state",
    Family.STRIPES: "stripes",
    Family.STRIPES_X: "vertical stripes",
    Family.STRIPES_Y: "horizontal stripes",
    Family.CHECKERBOARDS: "checkerboards",
    Family.THIN: "checkerboards with a unit block width",
    Family.LARGE: "checkerboards with both block widths above 1",
}


def _position(ax, point, width, height):
    """Choose a label box in display coordinates, clear of the curves."""
    area = ax.bbox
    x, y = ax.transData.transform(point)
    pad = ax.figure.dpi / 10
    paths = [line.get_transform().transform_path(line.get_path())
             for line in ax.lines]
    for collection in ax.collections:
        paths.extend(collection.get_transform().transform_path(path)
                     for path in collection.get_paths())
    best = None
    directions = ((0, 1), (-1, 0), (1, 0), (0, -1),
                  (-1, 1), (1, 1), (-1, -1), (1, -1))
    for distance in (7, 11, 16, 23, 32, 45, 60):
        for dx, dy in directions:
            cx = x + dx * (width / 2 + distance * pad)
            cy = y + dy * (height / 2 + distance * pad)
            cx = min(max(cx, area.x0 + width / 2 + pad), area.x1 - width / 2 - pad)
            cy = min(max(cy, area.y0 + height / 2 + pad), area.y1 - height / 2 - pad)
            box = Bbox.from_bounds(cx - width / 2, cy - height / 2,
                                   width, height).padded(pad)
            if box.padded(2 * pad).contains(x, y):
                continue
            hits = sum(path.intersects_bbox(box, filled=i >= len(ax.lines))
                       for i, path in enumerate(paths))
            score = (hits, distance)
            if best is None or score < best[0]:
                best = score, (cx, cy)
            if not hits:
                return ax.transAxes.inverted().transform((cx, cy))
    return ax.transAxes.inverted().transform(best[1]) if best else (0.5, 0.85)


def _number(value):
    if 0 < abs(value) < 1e-5 or abs(value) >= 1e6:
        return f"{value:.5e}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _mark_minimum(ax, result):
    witness = result.curve.witness
    x, y = float(witness.j), float(witness.upper)
    lo, hi = result.minimum.minimum_bounds
    if lo == hi == 0:
        label = "Minimum gap = 0"
    elif hi - lo > 1e-6 or lo <= 0 <= hi:
        label = f"Minimum gap interval (approx.)\n[{float(lo):.4g}, {float(hi):.4g}]"
    else:
        label = f"Minimum gap ≈ {_number(y)}"
    label += f"\n$J$ ≈ {_number(x)}"
    style = dict(ha="center", va="center", color=COLORS[1], fontsize=14,
                 fontfamily=["Segoe UI", "DejaVu Sans"], fontweight="semibold",
                 linespacing=1.4)
    probe = ax.text(0.5, 0.5, label, transform=ax.transAxes, **style)
    ax.figure.draw_without_rendering()
    bounds = probe.get_window_extent()
    probe.remove()
    position = _position(ax, (x, y), bounds.width, bounds.height)
    ax.scatter(x, y, s=125, facecolor=COLORS[1], edgecolor=PAPER,
               linewidth=1.8, zorder=6, clip_on=False)
    ax.annotate(
        label, (x, y), xytext=position, textcoords="axes fraction",
        bbox=dict(facecolor=PAPER, edgecolor="none", pad=2),
        arrowprops=dict(arrowstyle="-", color=COLORS[1], lw=1.1,
                        shrinkB=7, shrinkA=6),
        **style,
    )


def plot_gap(result):
    if result.curve is None:
        raise ValueError("A completed gap curve is required.")

    fig, _ = _page(result, 1500, 680)

    ax = fig.add_axes(
        [0.11, 0.13, 0.84, 0.62],
        facecolor=PAPER,
    )

    points = result.curve.points
    x = [float(v.j) for v in points]
    lo = [float(v.lower) for v in points]
    hi = [float(v.upper) for v in points]

    ax.axhline(
        0,
        color=INK,
        linewidth=0.9,
        linestyle="--",
    )

    if len(x) == 1:
        ax.plot(
            x * 2,
            lo + hi,
            "o-",
            color=COLORS[0],
        )
    else:
        ax.fill_between(
            x, lo, hi,
            color=COLORS[0],
            alpha=0.2,
        )

        ax.plot(
            x, lo,
            x, hi,
            color=COLORS[0],
            linewidth=1.5,
        )

        ax.set_xlim(x[0], x[-1])

    title = f"{_NAMES[result.family].capitalize()} vs. {_NAMES[result.reference]}"
    ax.set_title(title, fontsize=18, fontfamily=["Segoe UI", "DejaVu Sans"],
                 fontweight="semibold", pad=14, color=INK)
    ax.set_xlabel("$J$", fontsize=16, color=INK, labelpad=7)
    ax.set_ylabel("Energy difference per site", fontsize=16, color=INK,
                  labelpad=12, fontfamily=["Segoe UI", "DejaVu Sans"])
    ax.tick_params(labelsize=13, colors=INK, pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK)
    ax.margins(y=0.075)
    _mark_minimum(ax, result)
    return fig
