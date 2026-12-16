# Simulising

**Exploring pattern formation in Ising models with competing interactions.**

Simulising investigates the formation of spatially modulated ground states in two-dimensional Ising models with short-range ferromagnetic and long-range antiferromagnetic interactions.

It provides tools for computing phase diagrams, identifying energy-minimizing configurations and comparing the energies of competing families of spin patterns, with rigorous numerical error bounds.

![Phase diagram](docs/figures/phase-diagram.png)

*Phase diagram on an* $8\times 8$ *square torus for* $p=3$*.*

## The model

We consider an Ising model on a finite rectangular torus, with periodic boundary conditions and Hamiltonian

```math
\mathcal H(\sigma) =
-J\sum_{\langle x,y\rangle}\sigma_x\sigma_y
+ \frac12\sum_x\sum_{y\in\mathbb Z^2\setminus\{x\}}
\frac{\sigma_x\sigma_y}{|x-y|^p},
```

where the spin configuration is periodically extended to the infinite lattice.

The competition between the two interactions gives rise to a variety of minimizing configurations, including checkerboards and stripes of different widths.

Simulising 0.1 supports $J\geq0$ and $p\geq3$.

## Features

- Energy minimization at fixed interaction strength.
- Phase diagrams over continuous intervals of $J$.
- Energy gap comparisons between families of configurations.
- Square and rectangular tori, including block widths incompatible with the lattice periods.
- Rigorous numerical bounds using arbitrary-precision ball arithmetic.
- Ewald summation and optional Ewald–Bessel refinement.
- Graphical representation of phase diagrams and minimizing configurations.

## Scope

Version 0.1 minimizes the energy within a family of configurations obtained as products of periodic block profiles.

The family includes uniform configurations, stripes in both orientations and rectangular checkerboards.

The numerical certificates refer to this variational family. The unrestricted ground-state problem remains open.

## Installation

Simulising is developed and tested using Python 3.12.

Clone the repository and install the dependencies from its root directory.

```bash
python -m pip install -r requirements.txt
```

The numerical engine uses [python-flint](https://python-flint.readthedocs.io/) for arbitrary-precision arithmetic and [Matplotlib](https://matplotlib.org/) for graphical output.

## Getting started

### Find the minimizing configurations

```bash
python -m simulising minimum 8 8 --p 3 --j 0.44 --show
```

For these parameters, the minimizing configuration is a checkerboard of block widths $1\times4$, up to symmetry.

### Compute a phase diagram

```bash
python -m simulising diagram 8 8 --p 3 --j 0 6 --show
```

The resulting sequence of minimizing configurations is

```math
(1,1)\to(1,2)\to(1,4)\to(1,8)
\to(2,8)\to(4,8)\to(8,8).
```

To resolve particularly narrow stability intervals, enable the optional Bessel refinement.

```bash
python -m simulising diagram 8 8 --p 3 --j 0.39 0.49 --bessel --show
```

### Compare families of configurations

```bash
python -m simulising gap 6 10 large-checkerboards all --p 3 --j 0 40 --epsilon 1e-10 --show
```

This command compares the minimum energy of checkerboards with both nominal widths greater than one against the minimum energy of the entire variational family.

![Energy gap](docs/figures/energy-gap.png)

For this example, the minimum energy gap per site satisfies

```math
0.02251339638
\leq D
\leq0.02251339639.
```

Its strict positivity excludes all such checkerboards from the minimizing configurations throughout the specified interval.

### Save a figure

```bash
python -m simulising diagram 8 8 --p 3 --j 0 6 --save diagram.pdf
```

Both PNG and PDF formats are supported.

## Command-line reference

| Command | Description |
|---|---|
| `minimum` | Find minimizing configurations at a fixed value of $J$. |
| `diagram` | Compute the phase diagram over an interval of $J$. |
| `gap` | Compare the minimum energies of two families. |

### Options

| Option | Description | Default |
|---|---|---|
| `--p` | Decay exponent | `3` |
| `--j` | Interaction strength or interval | `0 4` for intervals |
| `--epsilon` | Energy tolerance per site | `1e-6` |
| `--delta-j` | Transition point tolerance | `1e-5` |
| `--time-ms` | Time limit in milliseconds | `10000` |
| `--bessel` | Enable Ewald–Bessel refinement | Disabled |
| `--show` | Display the figure | Disabled |
| `--save` | Save the figure | — |

The Bessel refinement applies to configurations with a perfectly alternating profile along at least one coordinate axis.

If the requested accuracy cannot be attained within the time limit, the program reports the available bounds and any unresolved comparisons.

For further information, run

```bash
python -m simulising --help
```

## Mathematical background

The accompanying technical report describes the mathematical model, the analytical reductions underlying the numerical engine, the certification methods and the results of several numerical experiments.

It also investigates the accumulation of checkerboard phases and the behaviour of the model as $p$ approaches two.

**[Checkerboards and stripes in a competing Ising model](docs/Simulising-0.1.pdf)**<br>
Fabrizio Caragiulo con ChatGPT<br>
Research draft, December 2026.

## Tests

Run the test suite from the repository root.

```bash
python -m unittest discover -s tests
```

## Development

Simulising is an ongoing research project.

Future developments include the extension of the numerical engine to $2<p<3$ and the investigation of more general families of spin configurations.

## License

The [MIT License](LICENSE) applies to the source code in `simulising/` and `tests/` only.
The [research manuscript](docs/Simulising-0.1.pdf) is excluded from this license.
