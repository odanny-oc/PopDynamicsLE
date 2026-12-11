# Lattice Population Dynamics

This project studies population-like fields on a lattice using stochastic
dynamics derived from Keldysh field theory. The numerical work uses Langevin
equations and the Fokker–Planck equation to explore hopping, energy landscapes,
noise, dissipation, and lattice-mode frequencies.

## Set up the Python environment

You need Python 3.14 or newer, `make`, and an internet connection for the first
package installation. From the repository root, run:

```sh
make setup
```

The Makefile creates `.venv`, installs the packages listed in
[`requirements.txt`](requirements.txt), and installs the local `kftpopdynamics`
package in editable mode. To select a different Python executable, for example:

```sh
make setup PYTHON=python3.14
```

To run a notebook, select its directory:

```sh
make notebook DIR=code/simulations
```

For notebooks in the tests directory:

```sh
make notebook DIR=code/tests
```

Jupyter opens in the selected directory. This is important: several notebooks
save figures using paths relative to their directory, including
`../../report/images/`.

The standalone animation script writes MP4 output and therefore also needs
FFmpeg installed on your system. FFmpeg is not a Python package and is not
installed by `make setup`.

## Project map

- [`code/`](code/README.md) — the `kftpopdynamics` package, plotting style,
  simulations, and exploratory tests.
- [`report/`](report/README.md) — the LaTeX research report and its figures.
- [`presentation/`](presentation/README.md) — the Beamer presentation.
- `src/` — not documented here, as requested.

## Selected numerical results

The figures below are outputs used in the report. The README files in the
individual directories explain their context and the related notebooks.

| Energy-regime parameter sweep | Response to an energy defect |
|---|---|
| <img src="report/images/parameter_sweep.svg" alt="Average lattice-field magnitude across hopping strengths and energy offsets" width="600"> | <img src="report/images/defect_average_sites.svg" alt="Average field magnitude for control and defect simulations" width="600"> |

| Van Loan covariance check | Frequency spectra for Gaussian initial conditions |
|---|---|
| <img src="report/images/van_loan_covariance.svg" alt="Measured and exact one-step noise covariance" width="600"> | <img src="report/images/spectra_vs_sigma.png" alt="Power spectra for several Gaussian widths" width="600"> |

For a complete image catalogue and descriptions, see
[`report/images/README.md`](report/images/README.md).
