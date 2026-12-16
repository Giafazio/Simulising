"""Simulising 0.1 command-line interface."""

from argparse import ArgumentParser, ArgumentTypeError
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from pathlib import Path

from .ground_states.candidates import Family
from .ground_states.family_gap import compare_families
from .ground_states.fixed_j import minimize_fixed_j
from .ground_states.interval import minimize_interval
from .ground_states.windows import Status
from .ising.model import RectangularTorus


def _number(text):
    try:
        return Fraction(text.replace(",", "."))
    except (ValueError, ZeroDivisionError) as error:
        raise ArgumentTypeError(f"Invalid number: {text}") from error


def _decimal(value, rounding):
    with localcontext() as context:
        context.prec = 10
        context.rounding = rounding
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def _bounds(span, *, inside=False):
    left, right = span
    if left == right:
        return f"[{left}, {right}]"
    lo = _decimal(left, ROUND_CEILING if inside else ROUND_FLOOR)
    hi = _decimal(right, ROUND_FLOOR if inside else ROUND_CEILING)
    if inside and Decimal(lo) >= Decimal(hi):
        return f"[{left}, {right}]"
    return f"[{lo}, {hi}]"


def _names(patterns):
    return " & ".join(f"({b.hx}, {b.hy})" for b in patterns)


def _yes(flag):
    return "Yes" if flag else "No"


def _show_minimum(result):
    print("J =", result.j)
    label = "Ground states" if result.exact else "Best candidate and proven ties"
    print(label, _names((result.candidate,) + result.tied))
    print("Energy per site:", _bounds(result.energy))
    if result.unresolved:
        print("Unresolved competitors:", _names(result.unresolved))
    if not result.enumeration_complete:
        print("Candidate enumeration incomplete.")
    print("All minimizing classes identified:", _yes(result.exact))


def _show_diagram(result):
    print("J range:", "[%s, %s]" % result.domain, "  Target width:", result.delta_j)
    if result.diagram is None:
        print("No completed diagram. Uniform candidate throughout the range.")
    else:
        rows = []
        for i, limits in enumerate(result.diagram.ranges):
            if limits.guaranteed is not None:
                rows.append((limits.guaranteed, "Stable", _names(result.groups[i])))
        for window in result.diagram.windows:
            if window.guaranteed:
                continue
            names = [_names(result.groups[i]) for i in window.possible]
            if window.status is Status.UNRESOLVED:
                label = "Unresolved"
            elif window.transition_pair is not None:
                label = "Transition"
            else:
                label = "At least one transition"
            separator = " -> " if window.transition_pair is not None else " | "
            rows.append((window.interval, label, separator.join(names)))
        for left, right in result.transitions:
            if left == right:
                rows.append(((left, right), "Exact transition", ""))
        for span, label, names in sorted(rows):
            print(_bounds(span, inside=label == "Stable"), label, names)
    print("Transition tolerance reached:", _yes(result.delta_j_reached))


def _show_gap(result):
    print("Signed gap:", result.family, "-", result.reference)
    print("J range:", "[%s, %s]" % result.domain)
    if result.minimum is None:
        print("No certified gap available.")
        return
    lo, hi = result.minimum.minimum_bounds
    print("Minimum gap per site:", _bounds((lo, hi)))
    print("Enclosure width <=", _decimal(hi - lo, ROUND_CEILING))
    j = result.minimum.witness_j
    print("J for the certified upper bound:", j)
    if hi < 0:
        print("The first family wins for at least one J.")
    elif lo > 0:
        print("The reference wins throughout the interval.")
    elif lo == hi == 0:
        print("The minimum gap is exactly zero.")
    elif lo >= 0:
        print("The first family never beats the reference.")
    else:
        print("The sign of the minimum is unresolved.")


def _figure(args, result, parser):
    try:
        import matplotlib.pyplot as plt
        from .plotting import plot_diagram, plot_minimum
        from .plot_gap import plot_gap
    except ImportError as error:
        parser.error(f"Cannot load plotting dependencies: {error}")

    plot = {"minimum": plot_minimum, "diagram": plot_diagram, "gap": plot_gap}[args.command]
    fig = plot(result)
    try:
        if args.save:
            fig.savefig(args.save)
            print("Figure saved to:", args.save)
        if args.show:
            plt.show()
    except OSError as error:
        parser.error(f"Figure output failed: {error}")
    finally:
        plt.close(fig)


def main(argv=None):
    parser = ArgumentParser(prog="python -m simulising")
    commands = parser.add_subparsers(dest="command", required=True)
    fixed = commands.add_parser("minimum", help="Find ground states at fixed J.")
    diagram = commands.add_parser("diagram", help="Analyze a continuous J interval.")

    gap = commands.add_parser("gap", help="Compare two minimum energies per site.")
    for command in (fixed, diagram, gap):
        command.add_argument(
            "--bessel", action="store_true",
            help="Refine Ewald comparisons using a perfectly alternating axis."
        )
        command.add_argument("--show", action="store_true", help="Display the figure.")
        command.add_argument(
            "--save", type=Path, metavar="FILE",
            help="Save the figure as PNG or PDF before displaying it."
        )
        command.add_argument("lx", type=int, help="Lattice size along x")
        command.add_argument("ly", type=int, help="Lattice size along y")
        command.add_argument(
            "--p", type=_number, default=Fraction(3),
            help="Interaction exponent (default: 3)"
        )
        command.add_argument(
            "--epsilon", type=_number, default=Fraction("1e-6"),
            help="Energy tolerance per site (default: 1e-6)"
        )
        command.add_argument(
            "--time-ms", type=int, default=10000,
            help="Time limit in milliseconds (default: 10000)"
        )

    gap.add_argument("family", choices=list(Family))
    gap.add_argument("reference", choices=list(Family))

    fixed.add_argument("--j", required=True, type=_number)
    for command in (diagram, gap):
        command.add_argument(
            "--j", nargs=2, type=_number, metavar=("MIN", "MAX"),
            default=(Fraction(0), Fraction(4)),
            help="J range (default: 0 4)"
        )
    diagram.add_argument(
        "--delta-j", type=_number, default=Fraction("1e-5"),
        help="Target transition width (default: 1e-5)"
    )
    args = parser.parse_args(argv)
    if args.save and args.save.suffix.lower() not in {".png", ".pdf"}:
        parser.error("--save requires a .png or .pdf file.")

    if min(args.lx, args.ly) < 3 or args.p < 3:
        parser.error("Both sides and p must be at least 3.")
    if args.epsilon < 0 or args.time_ms < 0:
        parser.error("Epsilon and the time limit must be nonnegative.")

    torus = RectangularTorus(args.lx, args.ly)

    if args.command == "minimum":
        if args.j < 0:
            parser.error("J must be nonnegative.")
        result = minimize_fixed_j(
            torus, args.p, args.j, args.epsilon, time_limit_ms=args.time_ms, bessel=args.bessel
        )
    elif args.command == "gap":
        left, right = args.j
        if not 0 <= left <= right:
            parser.error("Require 0 <= J_min <= J_max.")
        result = compare_families(
            torus, args.p, args.family, args.reference, left, right, args.epsilon,
            time_limit_ms=args.time_ms, bessel=args.bessel,
            curve=bool(args.show or args.save),
        )
    else:
        left, right = args.j
        if not 0 <= left <= right or args.delta_j <= 0:
            parser.error("Require 0 <= J_min <= J_max and delta J > 0.")
        result = minimize_interval(
            torus, args.p, left, right, args.epsilon, args.delta_j,
            time_limit_ms=args.time_ms, bessel=args.bessel,
        )

    print(f"Simulising 0.1   |   {args.lx} x {args.ly} torus   |   p = {args.p}")
    if args.bessel:
        print("Bessel refinement:", "Used" if result.bessel_used else "Not applied")
    if args.command == "gap":
        _show_gap(result)
        print(f"Time limit: {args.time_ms} ms   |   Gap tolerance: {args.epsilon}")
        print("Gap tolerance reached:", _yes(result.epsilon_reached))
        print("Time limit reached:", _yes(result.timed_out))
        if result.curve is not None:
            _figure(args, result, parser)
        return
    print("Search family:", result.family)
    print("Block widths (hx, hy). Equal-energy classes are joined by &.")
    print(f"Time limit: {args.time_ms} ms   |   Energy tolerance: {args.epsilon}")

    if args.command == "minimum":
        _show_minimum(result)
    else:
        _show_diagram(result)

    print("Optimality gap per site <=", _decimal(result.gap_bound, ROUND_CEILING))
    print("Energy tolerance reached:", _yes(result.epsilon_reached))
    print("Time limit reached:", _yes(result.timed_out))

    if args.show or args.save:
        _figure(args, result, parser)


if __name__ == "__main__":
    main()
