# Code

This directory contains the Python project metadata and plot styling, the
`kftpopdynamics` package, simulation notebooks/scripts, and exploratory
numerical tests.

## The `kftpopdynamics` package

The installable package is named `kftpopdynamics` and is configured in
[`pyproject.toml`](pyproject.toml). The project requires Python 3.14 or newer
and uses a `src`-based package layout.

The package provides the lattice model used throughout the notebooks. Its
`Lattice_site` class constructs square-lattice hopping and energy matrices,
evolves position and velocity fields with deterministic or noisy Langevin
methods, and provides lattice/energy plots and animations. Its exact
stochastic propagator uses the Van Loan matrix-exponential method to compute
the one-step transition and noise covariance.

`Test_Lattice` extends the model with experimental evolution, animations, and
diagnostic helpers. The `test_functions` module provides Gaussian initial
fields, peak-tracking and site-average calculations, and lattice-profile
utilities. These APIs are used by both the simulation notebooks and the
exploratory tests; the package source itself is intentionally not documented
file-by-file here.

## Files and subdirectories

- [`plot_style.mplstyle`](plot_style.mplstyle) — shared Matplotlib styling for
  project plots.
- [`pyproject.toml`](pyproject.toml) — package name/version, Python minimum,
  build backend, and package discovery configuration.
- [`simulations/`](simulations/README.md) — notebooks and script demonstrating
  lattice evolution, scattering, and Fokker–Planck dynamics.
- [`tests/`](tests/README.md) — exploratory notebooks and scripts testing
  numerical methods and lattice behaviour.

For environment setup and notebook launch commands, see the
[repository README](../README.md).
